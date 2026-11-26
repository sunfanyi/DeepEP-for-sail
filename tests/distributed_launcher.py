"""Keep the test Store alive until workers on every node have exited."""
from datetime import timedelta
import os

import torch.distributed as dist
import torch.multiprocessing as mp


def worker_store():
    """Return the launcher-owned Store, or None for existing launch paths."""
    port = os.getenv('_DEEPEP_TEST_STORE_PORT')
    if port is None:
        return None
    store = dist.TCPStore(os.getenv('MASTER_ADDR', '127.0.0.1'), int(port),
                          world_size=None, is_master=False,
                          timeout=timedelta(seconds=300), wait_for_workers=False)
    return dist.PrefixStore('workers', store)


def spawn_with_store(fn, args=(), nprocs=1):
    """Spawn local workers and retain the server through cross-node teardown.

    WORLD_SIZE/RANK describe nodes, as in the legacy test entry points.
    Completion is published only after all local worker processes have exited.
    """
    num_nodes = int(os.getenv('WORLD_SIZE', '1'))
    node_rank = int(os.getenv('RANK', '0'))
    port = int(os.getenv('DEEPEP_TEST_STORE_PORT',
                         str(int(os.getenv('MASTER_PORT', '8361')) + 1)))
    timeout_seconds = float(os.getenv('DEEPEP_TEST_EXIT_TIMEOUT', '300'))
    if not 0 <= node_rank < num_nodes or not 1 <= port <= 65535 or timeout_seconds <= 0:
        raise ValueError('Invalid node rank, test Store port, or exit timeout')
    timeout = timedelta(seconds=timeout_seconds)
    # A separate port also works when torchrun owns MASTER_PORT.
    store = dist.TCPStore(os.getenv('MASTER_ADDR', '127.0.0.1'), port,
                          world_size=None, is_master=node_rank == 0,
                          timeout=timeout, wait_for_workers=False)
    control = dist.PrefixStore('parents', store)
    old_port = os.environ.get('_DEEPEP_TEST_STORE_PORT')
    os.environ['_DEEPEP_TEST_STORE_PORT'] = str(port)
    context = None
    worker_error = None
    try:
        try:
            context = mp.spawn(fn, args=args, nprocs=nprocs, join=False)
            while not context.join():
                pass
        except BaseException as error:
            worker_error = error
            # Also cover an interrupted parent. Only touch our own children.
            if context is not None:
                for process in context.processes:
                    if process.is_alive():
                        process.terminate()
                for process in context.processes:
                    process.join(timeout=5)
                    if process.is_alive():
                        process.kill()
                        process.join()

        try:
            control.set(f'done/{node_rank}', 'failed' if worker_error else 'ok')
            control.wait([f'done/{rank}' for rank in range(num_nodes)], timeout)
            failed_nodes = [rank for rank in range(num_nodes)
                            if control.get(f'done/{rank}') != b'ok']
            # Clients acknowledge their last read before the server can close.
            control.set(f'ack/{node_rank}', '1')
            if node_rank == 0:
                control.wait([f'ack/{rank}' for rank in range(num_nodes)], timeout)
        except Exception as error:
            if worker_error is not None:
                raise worker_error from error
            raise RuntimeError('Timed out or lost the Store while waiting for all '
                               'nodes to finish test teardown') from error
        if worker_error is not None:
            raise worker_error
        if failed_nodes:
            raise RuntimeError(f'Test workers failed on nodes {failed_nodes}')
    finally:
        if old_port is None:
            os.environ.pop('_DEEPEP_TEST_STORE_PORT', None)
        else:
            os.environ['_DEEPEP_TEST_STORE_PORT'] = old_port
        # On success, every worker is gone and every parent has read the result.
        del control
        del store
