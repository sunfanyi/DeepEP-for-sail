import os
import re
import random
import torch
import torch.distributed as dist
from functools import partial

import deep_ep
from utils import spawn_with_store, init_dist, bench, bench_kineto_low_latency, calc_diff, hash_tensor, per_token_cast_back, get_params, get_device_capabilities, ceil_div, per_token_cast_to_fp4, dequant_mxfp4, fp4quant_dequant

class TestDataType:
    BF16 = 0
    FP8  = 1
    INT8 = 2
    MXFP4 = 3

data_type_str  = ["BF16", "FP8", "INT8", "MXFP4"]

def get_next_profiler_filename(rank, dispatch_type_str, combine_type_str, quant_str, args):
    max_index = 0
    prefix = f"profiler_trace_rank-{rank}_{dispatch_type_str}_{combine_type_str}_{quant_str}_"
    suffix = ".json"
    if not args.stress:
        return f"{prefix}{max_index}{suffix}"

    pattern = re.compile(rf"^{re.escape(prefix)}(\d+){re.escape(suffix)}$")

    for filename in os.listdir('.'):
        match = pattern.match(filename)
        if match:
            current_index = int(match.group(1))
            if current_index > max_index:
                max_index = current_index

    next_index = max_index + 1

    return f"{prefix}{next_index}{suffix}"

def test_main(args, num_tokens: int, hidden: int, num_experts: int, num_topk: int,
              rank: int, num_ranks: int, group: dist.ProcessGroup, buffer: deep_ep.Buffer,
              seed: int = 0, enable_diagnose: bool = False):
    torch.manual_seed(seed + rank)
    random.seed(seed + rank)
    device_capability = get_device_capabilities()
    num_nodes = int(os.getenv('WORLD_SIZE', 1))
    local_rank = rank % (num_ranks / num_nodes)

    # NOTES: cross-rack traffic is a mix of MNNVL (inside a rack) and RDMA (across racks),
    # so RDMA is still involved even when MNNVL is allowed
    use_rdma = (not args.ll_with_icn) or ((num_nodes > 1) and (not args.allow_mnnvl)) or args.cross_rack

    assert num_experts % num_ranks == 0
    num_local_experts = num_experts // num_ranks
    dispatch_quant_size = args.hidden_size
    if args.use_mxfp4:
        dispatch_quant_size = 32
    elif args.quant_mode == "group":
        dispatch_quant_size = 128
    combine_quant_size = args.combine_quant_size
    if rank == 0:
        print(f'[config] num_tokens={num_tokens}, hidden={hidden}, num_topk={num_topk}, num_experts={num_experts}, '
        f'dispatch_quant_size={dispatch_quant_size} combine_quant_size={combine_quant_size}', flush=True)

    # NOTES: the integers greater than 256 exceeds the BF16 precision limit
    rank_offset = 128
    assert num_ranks - rank_offset < 257, 'Too many ranks (exceeding test precision limit)'

    x = torch.ones((num_tokens, hidden), dtype=torch.bfloat16, device='cuda') * (rank - rank_offset)
    x[:, -128:] = torch.arange(num_tokens, device='cuda').to(torch.bfloat16).view(-1, 1)
    scores = torch.randn((num_tokens, num_experts), dtype=torch.float32, device='cuda').abs() + 1
    topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=True)[1]
    topk_weights = torch.randn((num_tokens, num_topk), dtype=torch.float32, device='cuda').abs()

    # Randomly mask some positions
    for i in range(10):
        topk_idx[random.randint(0, num_tokens - 1), random.randint(0, num_topk - 1)] = -1

    num_nodes = int(os.getenv('WORLD_SIZE', 1))
    node_rank = int(os.getenv('RANK', 0))
    if args.balance_level and num_nodes == 2:
        torch.set_printoptions(threshold=2000)
        num_experts_per_node = num_experts // num_nodes
        topk_per_node = num_topk / num_nodes # for 2-node case only

        if args.balance_level == 1:
            # workload balance only
            for i in range(num_tokens):
                for j in range(num_topk):
                    topk_idx[i][j] = (i * topk_per_node) % num_experts_per_node + j if j < topk_per_node \
                    else num_experts_per_node + (j - topk_per_node) + (i * topk_per_node) % num_experts_per_node
        elif args.balance_level == 2:
            # workload + pxn layout
            offset_local  = 0 if node_rank < 1 else num_experts_per_node
            offset_remote = ((rank + num_ranks/num_nodes) % num_ranks) * num_local_experts
            for i in range(num_tokens):
                for j in range(num_topk):
                    topk_idx[i][j] = ((i * topk_per_node + j) % num_experts_per_node) + offset_local if j < topk_per_node \
                    else ((i * topk_per_node + j - topk_per_node) % num_local_experts) + offset_remote
        elif args.balance_level == 3:
            # pxn layout only
            offset_local  = 0 if node_rank < 1 else num_experts_per_node
            offset_remote = ((rank + num_ranks/num_nodes) % num_ranks) * num_local_experts
            for i in range(num_tokens):
                topk_per_node = random.randint(0, num_topk - 1)
                for j in range(num_topk):
                    topk_idx[i][j] = ((i * topk_per_node + j) % num_experts_per_node) + offset_local if j < topk_per_node \
                    else ((i * topk_per_node + j - topk_per_node) % num_local_experts) + offset_remote
        else:
            assert False, 'Invalid balance_level'

        rank_idx = topk_idx // num_local_experts
        rank_idx.masked_fill_(topk_idx == -1, -1)
        num_tokens_per_rank = torch.empty((num_ranks, ), dtype=torch.int, device='cuda')
        for i in range(num_ranks):
            num_tokens_per_rank[i] = (rank_idx == i).sum()

        # if rank == 0 or rank == num_ranks/num_nodes: print(f'Rank {rank}:\n{topk_idx}')
        # print(f'Rank {rank}:\n{num_tokens_per_rank}')

    # Check dispatch correctness
    do_check = args.check
    hash_value, num_times = 0, 0
    for return_recv_hook in (False, True):
        for dispatch_data_type in [TestDataType.BF16, TestDataType.FP8, TestDataType.INT8, TestDataType.MXFP4]:
            if device_capability < 89 and (dispatch_data_type == TestDataType.FP8 or dispatch_data_type == TestDataType.MXFP4): continue
            dispatch_use_bf16 = dispatch_data_type == TestDataType.BF16
            dispatch_use_fp8  = dispatch_data_type == TestDataType.FP8
            dispatch_use_int8 = dispatch_data_type == TestDataType.INT8
            dispatch_use_mxfp4 = dispatch_data_type == TestDataType.MXFP4
            for mxfp4_scale_row_major in (False, True):
                if mxfp4_scale_row_major and not dispatch_use_mxfp4:
                    continue

                for combine_data_type in [TestDataType.BF16, TestDataType.FP8, TestDataType.INT8]:
                    if device_capability < 89 and combine_data_type == TestDataType.FP8: continue
                    combine_use_bf16 = combine_data_type == TestDataType.BF16
                    combine_use_fp8 = combine_data_type == TestDataType.FP8
                    combine_use_int8 = combine_data_type == TestDataType.INT8

                    delta = 1e-5 if (dispatch_use_bf16 and combine_use_bf16) else \
                        (2e-3 if (not combine_use_bf16) else 1e-3)

                    for dispatch_quant in [128] if dispatch_use_bf16 else [32, 128, hidden]:
                        if (dispatch_use_mxfp4 and dispatch_quant != 32) or (dispatch_quant == 32 and not dispatch_use_mxfp4):
                            continue
                        for combine_quant in [128] if combine_use_bf16 else [128, 512]:
                            graph_mode = not args.disable_graph and not return_recv_hook

                            quant_info = ''
                            quant_info += 'dispatch_' + data_type_str[dispatch_data_type]
                            if dispatch_data_type != TestDataType.BF16:
                                if dispatch_quant == args.hidden_size:
                                    quant_info += '_channelwise'
                                else:
                                    quant_info += f'_{dispatch_quant}'
                            quant_info += '_combine_' + data_type_str[combine_data_type]
                            if combine_data_type != TestDataType.BF16:
                                quant_info += f'_{combine_quant}'


                            partial_check = True if dispatch_quant == hidden else False
                            if local_rank == 0:
                                print(f'Testing with {graph_mode=} {return_recv_hook=} '
                                f'{quant_info}', flush=True)

                            if graph_mode and num_tokens <= 1024:
                                if dispatch_use_mxfp4: # TODO
                                    continue
                                graph_cumulative_local_expert_recv_stats = torch.zeros((num_local_experts,), dtype=torch.int, device='cuda')
                                graph_out = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
                                x_clone, topk_idx_clone, topk_weights_clone = x.clone(), topk_idx.clone(), topk_weights.clone()

                                # Warmup: pre-build JIT kernels for this config OUTSIDE graph capture
                                # (cuLibraryLoadFromFile would invalidate stream capture).
                                warmup_recv_x, warmup_recv_count, warmup_handle, _, _ = \
                                    buffer.low_latency_dispatch(x_clone, topk_idx_clone, num_tokens, num_experts, use_int8=dispatch_use_int8, quant_size=dispatch_quant, use_fp8=dispatch_use_fp8, use_mxfp4=dispatch_use_mxfp4, mxfp4_scale_row_major=mxfp4_scale_row_major,
                                                                cumulative_local_expert_recv_stats=graph_cumulative_local_expert_recv_stats, return_recv_hook=False)
                                warmup_recv_x_t = (warmup_recv_x[0], warmup_recv_x[1].contiguous()) if not dispatch_use_bf16 else warmup_recv_x
                                warmup_simulated = per_token_cast_back(warmup_recv_x_t[0].view(-1, hidden), warmup_recv_x_t[1].view(-1, hidden // dispatch_quant), dispatch_quant, dispatch_use_mxfp4).view(warmup_recv_x_t[0].shape) \
                                    if not dispatch_use_bf16 else warmup_recv_x_t
                                buffer.low_latency_combine(warmup_simulated, topk_idx_clone, topk_weights_clone, warmup_handle, return_recv_hook=False,
                                    use_int8=combine_use_int8, quant_size=combine_quant, use_fp8=combine_use_fp8)
                                torch.cuda.synchronize()
                                graph_cumulative_local_expert_recv_stats.zero_()

                                # Capture CUDA graph for low latency dispatch and combine
                                g_all = torch.cuda.CUDAGraph()
                                with torch.cuda.graph(g_all):
                                    graph_packed_recv_x, graph_packed_recv_count, graph_handle, _, _ = \
                                        buffer.low_latency_dispatch(x, topk_idx, num_tokens, num_experts, use_int8=dispatch_use_int8, quant_size=dispatch_quant, use_fp8=dispatch_use_fp8, use_mxfp4=dispatch_use_mxfp4, mxfp4_scale_row_major=mxfp4_scale_row_major,
                                                                    cumulative_local_expert_recv_stats=graph_cumulative_local_expert_recv_stats, return_recv_hook=False)
                                    graph_packed_recv_x = (graph_packed_recv_x[0], graph_packed_recv_x[1].contiguous()) if not dispatch_use_bf16 else graph_packed_recv_x.clone()
                                    simulated_gemm_x = per_token_cast_back(graph_packed_recv_x[0].view(-1, hidden), graph_packed_recv_x[1].view(-1, hidden // dispatch_quant), dispatch_quant, dispatch_use_mxfp4).view(graph_packed_recv_x[0].shape) \
                                        if not dispatch_use_bf16 else graph_packed_recv_x
                                    combined_x, _, _ = buffer.low_latency_combine(simulated_gemm_x, topk_idx, topk_weights, graph_handle, return_recv_hook=False, out=graph_out,
                                        use_int8=combine_use_int8, quant_size=combine_quant, use_fp8=combine_use_fp8)
                                torch.cuda.synchronize()

                                num_tokens_org = num_tokens
                                while num_tokens > 16:
                                    # Prepare new tensor data for smaller num_tokens
                                    replay_x = torch.ones((num_tokens, hidden), dtype=torch.bfloat16, device='cuda') * (rank - rank_offset)
                                    replay_x[:, -128:] = torch.arange(num_tokens, device='cuda').to(torch.bfloat16).view(-1, 1)
                                    replay_scores = torch.randn((num_tokens, num_experts), dtype=torch.float32, device='cuda').abs() + 1
                                    replay_topk_idx = torch.topk(replay_scores, num_topk, dim=-1, largest=True, sorted=True)[1]
                                    replay_topk_weights = torch.randn((num_tokens, num_topk), dtype=torch.float32, device='cuda').abs()
                                    for i in range(10):
                                        replay_topk_idx[random.randint(0, num_tokens - 1), random.randint(0, num_topk - 1)] = -1

                                    graph_cumulative_local_expert_recv_stats.zero_()
                                    x.zero_()
                                    x[:num_tokens].copy_(replay_x)
                                    topk_idx.fill_(-1)
                                    topk_idx[:num_tokens].copy_(replay_topk_idx)
                                    topk_weights.zero_()
                                    topk_weights[:num_tokens].copy_(replay_topk_weights)

                                    # Replay graph and verify dispatch&combine correctness
                                    g_all.replay()
                                    torch.cuda.synchronize()
                                    all_topk_idx = torch.empty((num_ranks, num_tokens, num_topk), dtype=topk_idx.dtype, device='cuda')
                                    dist.all_gather_into_tensor(all_topk_idx, topk_idx[:num_tokens], group=group)
                                    for i in range(num_local_experts if do_check else 0):
                                        expert_id = rank * num_local_experts + i
                                        graph_recv_x = simulated_gemm_x[i]
                                        recv_count, recv_src_info, recv_layout_range = graph_packed_recv_count[i], graph_handle[0][i], graph_handle[1][i]

                                        #Check expert indices
                                        int_mask = (2 ** 32) - 1
                                        num_valid_tokens = recv_count.item()
                                        assert graph_cumulative_local_expert_recv_stats[i].item() == num_valid_tokens, f'{graph_cumulative_local_expert_recv_stats[i].item()} != {num_valid_tokens}'
                                        assert num_valid_tokens == (recv_layout_range & int_mask).sum().item(), f'{num_valid_tokens} != {recv_layout_range & int_mask}.sum().item()'
                                        assert num_valid_tokens == (all_topk_idx == expert_id).sum().item(), f'{num_valid_tokens} != {(all_topk_idx == expert_id).sum().item()}'

                                        if num_valid_tokens == 0:
                                            continue
                                        # Check received data
                                        graph_recv_x = graph_recv_x[:num_valid_tokens]
                                        graph_recv_x_amin = graph_recv_x[:, :-128].amin(dim=-1)
                                        assert torch.equal(graph_recv_x_amin, graph_recv_x[:, :-128].amax(dim=-1))
                                    # Check combine correctness
                                    diff = calc_diff((fp4quant_dequant(x, dispatch_quant) if dispatch_use_mxfp4 else x) * topk_weights.masked_fill(topk_idx == -1, 0).sum(dim=1).view(-1, 1), combined_x)
                                    assert torch.isnan(combined_x).sum().item() == 0
                                    assert diff < delta, f'Error: {diff=}'

                                    num_tokens //= 2

                                num_tokens = num_tokens_org
                                x, topk_idx, topk_weights = x_clone, topk_idx_clone, topk_weights_clone

                            num_times += 1
                            for i in range((num_times % 2) + 1):
                                cumulative_local_expert_recv_stats = torch.zeros((num_local_experts, ), dtype=torch.int, device='cuda')
                                packed_recv_x, packed_recv_count, handle, event, hook = \
                                    buffer.low_latency_dispatch(x, topk_idx, num_tokens, num_experts,
                                                                use_int8=dispatch_use_int8, quant_size=dispatch_quant, use_fp8=dispatch_use_fp8, use_mxfp4=dispatch_use_mxfp4, mxfp4_scale_row_major=mxfp4_scale_row_major,
                                                                cumulative_local_expert_recv_stats=cumulative_local_expert_recv_stats,
                                                                async_finish=not return_recv_hook, return_recv_hook=return_recv_hook)
                                hook() if return_recv_hook else event.current_stream_wait()
                            packed_recv_x = (packed_recv_x[0], packed_recv_x[1].contiguous()) if not dispatch_use_bf16 else packed_recv_x
                            simulated_gemm_x = per_token_cast_back(packed_recv_x[0].view(-1, hidden // (2 if dispatch_use_mxfp4 else 1)), packed_recv_x[1].view(-1, hidden // dispatch_quant), dispatch_quant, dispatch_use_mxfp4).view(*packed_recv_x[0].shape[:-2], -1, packed_recv_x[0].shape[-1] * (2 if dispatch_use_mxfp4 else 1)) \
                                if not dispatch_use_bf16 else packed_recv_x.clone()
                            all_topk_idx = torch.empty((num_ranks, num_tokens, num_topk), dtype=topk_idx.dtype, device='cuda')
                            dist.all_gather_into_tensor(all_topk_idx, topk_idx, group=group)
                            for i in range(num_local_experts if do_check else 0):
                                expert_id = rank * num_local_experts + i
                                recv_x = per_token_cast_back(packed_recv_x[0][i], packed_recv_x[1][i], dispatch_quant, dispatch_use_mxfp4) if not dispatch_use_bf16 else packed_recv_x[i]
                                recv_count, recv_src_info, recv_layout_range = packed_recv_count[i], handle[0][i], handle[1][i]

                                # Check expert indices
                                int_mask = (2 ** 32) - 1
                                num_valid_tokens = recv_count.item()
                                assert cumulative_local_expert_recv_stats[i].item() == num_valid_tokens, f'{cumulative_local_expert_recv_stats[i].item()} != {num_valid_tokens}'
                                assert num_valid_tokens == (recv_layout_range & int_mask).sum().item(), f'{num_valid_tokens} != {recv_layout_range & int_mask}.sum().item()'
                                assert num_valid_tokens == (all_topk_idx == expert_id).sum().item(), f'{num_valid_tokens} != {(all_topk_idx == expert_id).sum().item()}'

                                if num_valid_tokens == 0:
                                    continue
                                # Check received data
                                recv_x = recv_x[:num_valid_tokens]
                                recv_x_amin = recv_x[:, :-128].amin(dim=-1)
                                recv_x_amax = recv_x[:, :-128].amax(dim=-1)
                                src_token_idx = recv_src_info[:num_valid_tokens] & int_mask
                                assert torch.equal(recv_x_amin, recv_x_amax), f'{recv_x_amin=}, {recv_x_amax=}, {recv_x=}, {recv_x.shape=}, {num_valid_tokens=}'
                                if not partial_check:
                                    assert (recv_x[:, -128:] - (fp4quant_dequant((src_token_idx.view(-1, 1)% num_tokens).to(torch.bfloat16), 1) if dispatch_use_mxfp4 else src_token_idx.view(-1, 1) % num_tokens)).sum().item() == 0
                                    for j in range(num_ranks):
                                        begin_idx, count = (recv_layout_range[j] >> 32).item(), (recv_layout_range[j] & int_mask).item()
                                        if not dispatch_use_mxfp4:
                                            assert (recv_x_amin == j - rank_offset).sum().item() == (all_topk_idx[j] == expert_id).sum().item()
                                            assert (recv_x[begin_idx:begin_idx + count, :-128] - j + rank_offset).sum().item() == 0
                                if not dispatch_use_bf16:
                                    hash_value ^= hash_tensor(packed_recv_x[0][i, :num_valid_tokens])
                                    if not partial_check:
                                        # last dim = 1, can't call hash_tensor
                                        hash_value ^= hash_tensor(packed_recv_x[1][i, :num_valid_tokens])
                                else:
                                    hash_value ^= hash_tensor(packed_recv_x[i, :num_valid_tokens])

                            # Check combine correctness
                            for zero_copy in (False, True) if ((combine_data_type==TestDataType.BF16) or (not use_rdma)) else (False, ):
                                for overlap in (False, True) if return_recv_hook else (False, ):
                                    if zero_copy:
                                        buffer.get_next_low_latency_combine_buffer(handle)[:, :, :] = simulated_gemm_x

                                    out = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
                                    if overlap:
                                        block_m, threshold, num_sms = 16, 10, 3
                                        total_num_per_expert = ceil_div(num_tokens * num_ranks, block_m)
                                        comp_signal = torch.zeros(num_local_experts * total_num_per_expert, dtype=torch.int32, device='cuda')
                                        for i in range(num_local_experts):
                                            valid_num = ceil_div(packed_recv_count[i], block_m)
                                            comp_signal[i * total_num_per_expert : i * total_num_per_expert + valid_num] = threshold
                                        combined_x, event, hook = buffer.low_latency_combine(simulated_gemm_x, topk_idx, topk_weights, handle,
                                                                                            overlap = True, packed_recv_count = packed_recv_count,
                                                                                            comp_signal = comp_signal, block_m = block_m,
                                                                                            threshold = threshold, num_sms = num_sms,
                                                                                            async_finish=False, zero_copy=zero_copy,
                                                                                            return_recv_hook=True, out=out,
                                                                                            use_int8=combine_use_int8, quant_size=128 if dispatch_use_mxfp4 else combine_quant,
                                                                                            use_fp8=combine_use_fp8)
                                    else:
                                        combined_x, event, hook = buffer.low_latency_combine(simulated_gemm_x, topk_idx, topk_weights, handle,
                                                                                            async_finish=not return_recv_hook, zero_copy=zero_copy,
                                                                                            return_recv_hook=return_recv_hook, out=out,
                                                                                            use_int8=combine_use_int8, quant_size=128 if dispatch_use_mxfp4 else combine_quant,
                                                                                            use_fp8=combine_use_fp8)
                                    hook() if return_recv_hook else event.current_stream_wait()
                                    if do_check:
                                        diff = calc_diff((fp4quant_dequant(x, dispatch_quant) if dispatch_use_mxfp4 else x) * topk_weights.masked_fill(topk_idx == -1, 0).sum(dim=1).view(-1, 1), combined_x)
                                        assert torch.isnan(combined_x).sum().item() == 0
                                        assert diff < delta, f'Error: {diff=}, {zero_copy=}'
                                        hash_value ^= hash_tensor(combined_x)

                            if local_rank == 0: print(' passed', flush=True)
    if args.mem_check:
        return hash_value

    def create_test_cast_with_outliers(num_outliers):
        tmp = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
        tmp /= tmp.abs().amax(dim=1).view(-1, 1)
        assert tmp.abs().amax().item() <= 1

        # Create some amax outliers
        for i in range(num_outliers):
            tmp[random.randint(0, num_tokens - 1)] *= 1e3
        return tmp

    # noinspection PyShadowingNames
    def large_gemm_with_hook(hook):
        mat_0 = torch.randn((8192, 8192), dtype=torch.float)
        mat_1 = torch.randn((8192, 8192), dtype=torch.float)
        mat_0 @ mat_1
        hook()

    # noinspection PyShadowingNames
    def compute_gemm():
        mat_0 = torch.randn((2048, 2048), dtype=torch.float)
        mat_1 = torch.randn((2048, 2048), dtype=torch.float)
        mat_0 @ mat_1

    # noinspection PyShadowingNames
    def test_func(zero_copy: bool, return_recv_hook: bool,
                    dispatch_data_type: TestDataType, combine_data_type: TestDataType,
                  dispatch_quant: int = 128, combine_quant: int = 128,
                  dispatch_wait_recv_cost_stats: torch.Tensor = None,
                  combine_wait_recv_cost_stats: torch.Tensor = None):
        if args.with_gemm: compute_gemm()
        if args.with_wait: buffer.wait()
        recv_x, recv_count, handle, event, hook = \
            buffer.low_latency_dispatch(x, topk_idx, num_tokens, num_experts,
                                        use_fp8=(dispatch_data_type==TestDataType.FP8),
                                        use_int8=(dispatch_data_type==TestDataType.INT8),
                                        use_mxfp4=(dispatch_data_type==TestDataType.MXFP4),
                                        mxfp4_scale_row_major=False,
                                        quant_size=dispatch_quant,
                                        cumulative_local_expert_recv_stats=cumulative_local_expert_recv_stats,
                                        dispatch_wait_recv_cost_stats=dispatch_wait_recv_cost_stats,
                                        async_finish=False, return_recv_hook=return_recv_hook)
        large_gemm_with_hook(hook) if return_recv_hook else None
        if args.with_gemm: compute_gemm()
        if args.with_wait: buffer.wait()
        if zero_copy:
            buffer.get_next_low_latency_combine_buffer(handle)[:, :, :] = simulated_gemm_x

        combined_x, event, hook = buffer.low_latency_combine(simulated_gemm_x, topk_idx, topk_weights, handle,
                                                             zero_copy=zero_copy, return_recv_hook=return_recv_hook,
                                                             combine_wait_recv_cost_stats=combine_wait_recv_cost_stats,
                                                             use_fp8=(combine_data_type==TestDataType.FP8),
                                                             use_int8=(combine_data_type==TestDataType.INT8),
                                                             quant_size=combine_quant)
        large_gemm_with_hook(hook) if return_recv_hook else None

    if enable_diagnose and not args.daily:
        dispatch_wait_recv_cost_stats = torch.zeros((num_ranks, ), dtype=torch.int64, device='cuda')
        combine_wait_recv_cost_stats = torch.zeros((num_ranks, ), dtype=torch.int64, device='cuda')
    else:
        dispatch_wait_recv_cost_stats = None
        combine_wait_recv_cost_stats = None

    dispatch_data_type_list = [TestDataType.BF16, TestDataType.FP8, TestDataType.INT8, TestDataType.MXFP4] if device_capability >= 89 else [TestDataType.BF16, TestDataType.INT8]
    combine_data_type_list = [TestDataType.BF16, TestDataType.FP8, TestDataType.INT8] if device_capability >= 89 else [TestDataType.BF16, TestDataType.INT8]

    def get_dispatch_type_list(args):
        assert not (args.use_int8 and args.use_fp8), 'Cannot test both int8 and fp8 both, please use --daily instead'
        if args.daily:
            return dispatch_data_type_list
        elif args.use_fp8:
            return [TestDataType.FP8]
        elif args.use_int8:
            return [TestDataType.INT8]
        elif args.use_mxfp4:
            return [TestDataType.MXFP4]
        else:
            return [TestDataType.BF16]

    def get_combine_type_list(args):
        assert not (args.use_int8 and args.use_fp8), 'Cannot test both int8 and fp8 both, please use --daily instead'
        if args.daily:
            return combine_data_type_list
        elif args.use_fp8:
            return [TestDataType.FP8]
        elif args.use_int8:
            return [TestDataType.INT8]
        else:
            return [TestDataType.BF16]

    def get_dispatch_quant_size_list(args):
        if args.daily:
            return [128, hidden]
        else:
            return [dispatch_quant_size]

    # Reduce the combination of test cases
    def get_combine_quant_size_list(args):
        if args.daily:
            return [128, 512]
        else:
            return [combine_quant_size]

    dispatch_test_type_list = get_dispatch_type_list(args)
    dispatch_quant_size_list = get_dispatch_quant_size_list(args)
    combine_test_type_list = get_combine_type_list(args)
    combine_quant_size_list = get_combine_quant_size_list(args)
    for dispatch_data_type in dispatch_test_type_list:
        # avoid multiple quant size for non-int8 case
        if dispatch_data_type == TestDataType.BF16:
            test_dispatch_quant_size_list = [128]
        elif dispatch_data_type == TestDataType.MXFP4:
            test_dispatch_quant_size_list = [32]
        else:
            test_dispatch_quant_size_list = dispatch_quant_size_list

        dispatch_type_str = data_type_str[dispatch_data_type]
        for dispatch_quant in test_dispatch_quant_size_list:

            for combine_data_type in combine_test_type_list:
                # Reduce the combination of test cases
                if ((dispatch_data_type == TestDataType.MXFP4) and (combine_data_type != TestDataType.BF16)):
                    continue
                if ((dispatch_data_type == TestDataType.INT8) and (combine_data_type == TestDataType.FP8)):
                    continue
                if ((dispatch_data_type == TestDataType.FP8) and (combine_data_type == TestDataType.INT8)):
                    continue

                # avoid multiple quant size for non-int8 case
                if combine_data_type == TestDataType.BF16:
                    test_combine_quant_size_list = [128]
                else:
                    test_combine_quant_size_list = combine_quant_size_list

                combine_type_str = data_type_str[combine_data_type]
                for combine_quant in test_combine_quant_size_list:
                    quant_str = ''
                    quant_str += 'dispatch_' + dispatch_type_str
                    if dispatch_data_type != TestDataType.BF16:
                        if dispatch_quant == args.hidden_size:
                            quant_str += '_channelwise'
                        else:
                            quant_str += f'_{dispatch_quant}'
                    quant_str += '_combine_' + combine_type_str
                    if combine_data_type != TestDataType.BF16:
                        quant_str += f'_{combine_quant}'


                    # Calculate bandwidth
                    num_dispatch_mxfp4_bytes, num_dispatch_int8_bytes, num_dispatch_bf16_bytes = (hidden / 2 + hidden / dispatch_quant + 16), (hidden + hidden / dispatch_quant * 4 + 16), hidden * 2
                    num_combine_int8_bytes, num_combine_bf16_bytes = (hidden + hidden / combine_quant * 4 + 16), hidden * 2
                    num_dispatch_comm_bytes, num_combine_comm_bytes = 0, 0
                    for i in range(num_tokens):
                        num_selections = (topk_idx[i] != -1).sum().item()
                        num_dispatch_comm_bytes += (num_dispatch_mxfp4_bytes if dispatch_data_type == TestDataType.MXFP4 else (num_dispatch_int8_bytes if dispatch_data_type != TestDataType.BF16 else num_dispatch_bf16_bytes)) * num_selections
                        num_combine_comm_bytes += (num_combine_int8_bytes if (combine_data_type != TestDataType.BF16 and combine_data_type != TestDataType.MXFP4) else num_combine_bf16_bytes) * num_selections

                    # Dispatch + combine testing
                    avg_t, min_t, max_t = bench(partial(test_func, zero_copy=False, return_recv_hook=False,
                                                dispatch_data_type=dispatch_data_type,
                                                combine_data_type=combine_data_type,
                                                dispatch_quant=dispatch_quant,
                                                combine_quant=combine_quant,
                                                dispatch_wait_recv_cost_stats=dispatch_wait_recv_cost_stats,
                                                combine_wait_recv_cost_stats=combine_wait_recv_cost_stats), args=args, deep_ep=buffer)
                    print(f'[rank {rank:02}] {quant_str} zero_copy=False Dispatch + combine bandwidth: {(num_dispatch_comm_bytes + num_combine_comm_bytes) / 1e9 / avg_t:.2f} GB/s, '
                        f'avg_t={avg_t * 1e6:.2f} us, min_t={min_t * 1e6:.2f} us, max_t={max_t * 1e6:.2f} us', flush=True)
                    if args.use_asys or args.use_acu: continue

                    # Separate profiling
                    for return_recv_hook in [False, True]:
                        for zero_copy in [False] if args.daily else ([False, True] if ((combine_data_type==TestDataType.BF16) or (not use_rdma)) else [False]):
                            trace_path = None
                            if not return_recv_hook and args.trace:
                                trace_path = get_next_profiler_filename(rank, dispatch_type_str, combine_type_str, quant_str, args)
                            elif args.profile:
                                buffer.set_profiler((not return_recv_hook) and (not zero_copy))
                            dispatch_t, combine_t = bench_kineto_low_latency(partial(test_func, zero_copy=zero_copy, return_recv_hook=return_recv_hook,
                                                                dispatch_data_type=dispatch_data_type,
                                                                combine_data_type=combine_data_type,
                                                                dispatch_quant=dispatch_quant,
                                                                combine_quant=combine_quant),
                                                                trace_path=trace_path,
                                                                kernel_names=('dispatch', 'combine'), barrier_comm_profiling=True,
                                                                suppress_kineto_output=True, args=args, deep_ep=buffer)
                            if args.profile:
                                buffer.set_profiler(False)
                            if not return_recv_hook:
                                print(f'[rank {rank:02}] {quant_str} {zero_copy=} Dispatch bandwidth: {num_dispatch_comm_bytes / 1e9 / dispatch_t:.2f} GB/s, avg_t={dispatch_t * 1e6:.2f} us | '
                                    f'Combine bandwidth: {num_combine_comm_bytes / 1e9 / combine_t:.2f} GB/s, avg_t={combine_t * 1e6:.2f} us, Avg Bw: {(num_dispatch_comm_bytes + num_combine_comm_bytes) / 1e9 / (dispatch_t + combine_t): .2f} GB/s', flush=True)
                            else:
                                print(f'[rank {rank:02}] {quant_str} {zero_copy=} Dispatch send/recv time: {dispatch_t * 2 * 1e6:.2f} us | '
                                    f'Combine send/recv time: {combine_t * 2 * 1e6:.2f} us', flush=True)

    if enable_diagnose and not args.daily:
        # clocks to us
        dispatch_wait_recv_cost_stats = dispatch_wait_recv_cost_stats.float() / 1700
        combine_wait_recv_cost_stats  = combine_wait_recv_cost_stats.float() / 1700
        stats_list = [dispatch_wait_recv_cost_stats, combine_wait_recv_cost_stats]
        stats_tensor = torch.stack(stats_list, dim=0)   # (N, num_ranks)
        # gather all ranks dispatch and combine diagnose stats to rank 0
        gather_tensor = [
            torch.zeros_like(
                torch.stack(
                    stats_list,
                    dim=0)) for _ in range(
                group.size())] if rank == 0 else None
        dist.gather(stats_tensor, gather_list=gather_tensor, group=group, dst=0)
        if rank == 0:
            stats_arr = torch.stack([it for it in gather_tensor], dim=0)
            torch.set_printoptions(linewidth=500, precision=2, sci_mode=False)
            for i, name in enumerate(["Dispatch", "Combine"]):
                print(f'{name}:\n{stats_arr[:, i, :]}')
    return hash_value


# noinspection PyUnboundLocalVariable
def test_loop(local_rank: int, num_local_ranks: int, args):
    rank, num_ranks, group = init_dist(local_rank, num_local_ranks)
    num_tokens, hidden, num_topk, num_experts = args.num_tokens, args.hidden_size, args.num_topk, args.num_experts
    num_rdma_bytes = deep_ep.Buffer.get_low_latency_rdma_size_hint(num_tokens, hidden, num_ranks, num_experts)
    if local_rank == 0:
        print(f'Allocating buffer size: {num_rdma_bytes / 1e6} MB ...', flush=True)
    buffer = deep_ep.Buffer(group, num_rdma_bytes=num_rdma_bytes, low_latency_mode=True,
                            num_qps_per_rank=num_experts // num_ranks,
                            allow_nvlink_for_low_latency_mode=args.ll_with_icn,
                            explicitly_destroy=True,
                            allow_mnnvl=args.allow_mnnvl)
    test_main(args, num_tokens, hidden, num_experts, num_topk, rank, num_ranks, group, buffer, seed=1, enable_diagnose=args.enable_diagnose)

    do_pressure_test = args.pressure
    if do_pressure_test and local_rank == 0:
        print("====================Start pressure tests!====================")
    for seed in range(int(args.seed_range) if do_pressure_test else 0):
        if local_rank == 0:
            print(f'Testing with seed {seed} ...', flush=True)
        ref_hash = test_main(args, num_tokens, hidden, num_experts, num_topk, rank, num_ranks, group, buffer, seed=seed)
        for i in range(args.hash_iter):
            assert test_main(args, num_tokens, hidden, num_experts, num_topk, rank, num_ranks, group, buffer, seed=seed) == ref_hash, f'Error: seed={seed}'
    buffer.dump_profiler()

    # Destroy the buffer runtime and communication group
    buffer.destroy()
    dist.barrier()
    dist.destroy_process_group()

if __name__ == '__main__':
    # TODO: you may modify NUMA binding for less CPU overhead
    args = get_params()
    spawn_with_store(test_loop, args=(args.num_pernode, args), nprocs=args.num_pernode)
