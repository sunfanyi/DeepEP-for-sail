"""Single-node BF16 ICN regression for token-balanced low-latency combine."""
import argparse
import os

import torch
import torch.distributed as dist

import deep_ep
from utils import init_dist, spawn_with_store


def run(local_rank, ranks):
    rank, world, group = init_dist(local_rank, ranks)
    hidden, local_experts, topk, capacity = 2560, 32, 4, 128
    experts = world * local_experts
    buf = deep_ep.Buffer(group, num_rdma_bytes=deep_ep.Buffer.get_low_latency_rdma_size_hint(
        capacity, hidden, world, experts), low_latency_mode=True, num_qps_per_rank=local_experts,
        allow_nvlink_for_low_latency_mode=True, explicitly_destroy=True)
    torch.manual_seed(1907 + rank)
    for limit in (32, capacity):
        buf.clean_low_latency_buffer(limit, hidden, experts)
        # Same collective capacity, different local receive grids. Route only
        # to a few experts, leaving most groups empty on every iteration.
        tokens = max(1, limit - 7 * rank)
        x = torch.randint(-16, 17, (tokens, hidden)).bfloat16()
        routes = torch.rand(tokens, world * topk).topk(topk).indices
        routes = routes // topk * local_experts + routes % topk
        routes[::3, -1] = -1
        routes[0] = -1
        weights = torch.randint(1, 5, routes.shape).float()
        # Integer arithmetic stays exact until the final BF16 conversion.
        factors = (routes % local_experts + 1) * (routes >= 0)
        expected = (x.float() * (factors * weights).sum(1, keepdim=True)).bfloat16()
        for zero_copy, split in ((False, False), (True, False), (True, True)):
            packed, _, handle, _, _ = buf.low_latency_dispatch(x, routes, limit, experts)
            packed = (packed * torch.arange(1, local_experts + 1).view(-1, 1, 1)).bfloat16()
            if zero_copy:
                buf.get_next_low_latency_combine_buffer(handle).copy_(packed)
            wait_stats = torch.zeros(world, dtype=torch.int64) if split else None
            result, _, hook = buf.low_latency_combine(packed, routes, weights, handle,
                                                     zero_copy=zero_copy, return_recv_hook=split,
                                                     combine_wait_recv_cost_stats=wait_stats)
            if split:
                hook()
                assert (wait_stats > 0).all().item(), wait_stats
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
    dist.barrier()
    buf.destroy()
    dist.destroy_process_group()
    if rank == 0:
        print(f'PASS token-balanced BF16 combine on {world} ranks')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-n', type=int, default=8)
    args = parser.parse_args()
    os.environ['DEEPEP_COMBINE_TOKEN_BALANCED'] = '1'
    spawn_with_store(run, args=(args.n,), nprocs=args.n)
