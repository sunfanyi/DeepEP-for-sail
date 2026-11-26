"""Launcher regression tests; no DeepEP import or device required.

Run with python tests/test_distributed_launcher.py. Set
DEEPEP_LAUNCHER_TEST_BACKEND=nccl to exercise lazy NCCL heartbeat monitoring.
"""
from datetime import timedelta
import os
import signal
import socket
import subprocess
import sys
import time
import unittest

import torch.distributed as dist

from distributed_launcher import spawn_with_store, worker_store


def worker(local_rank, delay, fail, no_group):
    rank = int(os.environ['RANK'])
    if no_group:
        return
    store = worker_store()
    dist.init_process_group(backend=os.getenv('DEEPEP_LAUNCHER_TEST_BACKEND', 'gloo'),
                            store=store, rank=rank, world_size=2,
                            timeout=timedelta(seconds=20))
    group = dist.new_group([0, 1])
    store.set(f'ready/{rank}', '1')
    store.wait(['ready/0', 'ready/1'])
    if rank == 1:
        time.sleep(delay)
        if fail:
            raise RuntimeError('injected worker failure')
    dist.destroy_process_group()
    del group
    print(f'worker {rank} exited normally', flush=True)


class LauncherTest(unittest.TestCase):
    def run_nodes(self, delay=0, fail=False, missing_node=False):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        processes = []
        results = []
        try:
            for rank in range(1 if missing_node else 2):
                env = dict(os.environ, MASTER_ADDR='127.0.0.1', WORLD_SIZE='2',
                           RANK=str(rank), DEEPEP_TEST_STORE_PORT=str(port),
                           DEEPEP_TEST_EXIT_TIMEOUT='2' if missing_node else '30',
                           TORCH_NCCL_DUMP_ON_TIMEOUT='1',
                           TORCH_NCCL_TRACE_BUFFER_SIZE='1024',
                           TORCH_NCCL_COORD_CHECK_MILSEC='100')
                command = [sys.executable, __file__, '--node', str(delay),
                           str(int(fail)), str(int(missing_node))]
                processes.append(subprocess.Popen(command, env=env, stdout=subprocess.PIPE,
                                                  stderr=subprocess.STDOUT, text=True,
                                                  start_new_session=True))
            for process in processes:
                output, _ = process.communicate(timeout=60)
                results.append((process.returncode, output))
        finally:
            # Kill only subprocess sessions created by this test, including workers.
            for process in processes:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.communicate()
        for rank, (code, output) in enumerate(results):
            print(f'node {rank}: exitcode={code}\n{output}', flush=True)
        return results

    def test_normal_exit(self):
        for code, output in self.run_nodes():
            self.assertEqual(code, 0, output)
            self.assertNotIn('Failed to check the "should dump" flag', output)

    def test_delayed_remote_worker(self):
        for code, output in self.run_nodes(delay=3):
            self.assertEqual(code, 0, output)
            self.assertNotIn('Failed to check the "should dump" flag', output)

    def test_remote_worker_failure(self):
        results = self.run_nodes(delay=1, fail=True)
        self.assertTrue(all(code != 0 for code, _ in results), results)
        self.assertIn('Test workers failed on nodes [1]', results[0][1])
        self.assertIn('injected worker failure', results[1][1])

    def test_missing_node_times_out(self):
        results = self.run_nodes(missing_node=True)
        self.assertNotEqual(results[0][0], 0)
        self.assertIn('waiting for all nodes to finish test teardown', results[0][1])


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--node':
        spawn_with_store(worker, args=(float(sys.argv[2]), bool(int(sys.argv[3])),
                                       bool(int(sys.argv[4]))), nprocs=1)
    else:
        unittest.main()
