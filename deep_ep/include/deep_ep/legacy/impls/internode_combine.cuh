#pragma once

#include <deep_ep/legacy/common/configs.cuh>
#include <deep_ep/legacy/common/buffer.cuh>
#include <deep_ep/legacy/common/utils.cuh>
#include <deep_ep/legacy/common/internode_utils.cuh>
#include <deep_ep/legacy/common/internode_meta.cuh>
#include <deep_ep/legacy/common/backend_traits.cuh>

namespace deep_ep {
namespace legacy {
namespace internode {

// Synchronous per-lane reduction with optional bias.
template <bool kMaybeWithBias, typename dtype_t, typename ReceiveFn>
__device__ __forceinline__ void combine_token_sync_reduce(
    int lane_id, int hidden_int4, int num_topk_ranks,
    const int* topk_ranks, const int* slot_indices, int4* combined_row,
    const int4* bias_0_int4, const int4* bias_1_int4, const ReceiveFn& recv_fn) {
    constexpr auto kDtypePerInt4 = sizeof(int4) / sizeof(dtype_t);
    #pragma unroll
    for (int i = lane_id; i < hidden_int4; i += 32) {
        // Read bias
        // TODO: make it as a finer-grained template
        int4 bias_0_value_int4, bias_1_value_int4;
        if constexpr (kMaybeWithBias) {
            bias_0_value_int4 = bias_0_int4 != nullptr ? ld_nc_global(bias_0_int4 + i) : make_int4(0, 0, 0, 0);
            bias_1_value_int4 = bias_1_int4 != nullptr ? ld_nc_global(bias_1_int4 + i) : make_int4(0, 0, 0, 0);
        }

        // Clean
        // Reduce bias
        float values[kDtypePerInt4] = {0};
        if constexpr (kMaybeWithBias) {
            auto bias_0_values = reinterpret_cast<const dtype_t*>(&bias_0_value_int4);
            auto bias_1_values = reinterpret_cast<const dtype_t*>(&bias_1_value_int4);
            #pragma unroll
            for (int j = 0; j < kDtypePerInt4; ++ j)
                values[j] = static_cast<float>(bias_0_values[j]) + static_cast<float>(bias_1_values[j]);
        }

        // Reduce all-to-all results
        int4 recv_value_int4;
        #pragma unroll
        for (int j = 0; j < num_topk_ranks; ++ j) {
            recv_value_int4 = recv_fn(topk_ranks[j], slot_indices[j], i);
            auto recv_value_dtypes = reinterpret_cast<const dtype_t*>(&recv_value_int4);
            #pragma unroll
            for (int k = 0; k < kDtypePerInt4; ++ k)
                values[k] += static_cast<float>(recv_value_dtypes[k]);
        }

        // Cast back to `dtype_t` and write
        int4 out_int4;
        auto out_dtypes = reinterpret_cast<dtype_t*>(&out_int4);
        #pragma unroll
        for (int j = 0; j < kDtypePerInt4; ++ j)
            out_dtypes[j] = static_cast<dtype_t>(values[j]);
        st_na_global(combined_row + i, out_int4);
    }
}

// Number of participating ranks staged at once, not a limit on top-k.
#define EP_COMBINE_STAGE_RANKS 8

// Forwarders stage 512B tiles; receivers keep synchronous loads and bias reduction.
// Two stages overlap prefetch/reduce; one stage disables overlap.
#ifndef EP_COMBINE_ASYNC_STAGES
#define EP_COMBINE_ASYNC_STAGES 2
#endif

// AIU bulk loads join the cp.async group, so commit/wait provide completion
// before any lane reads the shared tile.
__device__ __forceinline__ void combine_cp_async_commit() {
    asm volatile("ppu.cp.async.commit_group;" ::: "memory");
}

// Wait until at most `kKeep` committed async-groups remain outstanding.
template <int kKeep>
__device__ __forceinline__ void combine_cp_async_wait() {
    asm volatile("ppu.cp.async.wait_group %0;" :: "n"(kKeep) : "memory");
}

// Warp-level AIU copy of a contiguous 128 x b32 tile; joins the cp.async group.
__device__ __forceinline__ void combine_aiu_bulk_tile_512B(void* smem_dst,
                                                           const void* gmem_src) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
    constexpr int kDimW = 128, kDimH = 1, kDimZ = 1;
    constexpr int kCubeW = 128, kCubeH = 1, kCubeZ = 1, kCubeN = 1;
    constexpr int kCoordW = 0, kCoordH = 0, kCoordZ = 0;
    const uint32_t smem_addr =
        static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile(
        "ppu.cp.async.aiu.bulk.tensor.shared.global.cg.3d.padz.linear.b32"
        " [%0], [%1], {%2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11};\n"
        :: "r"(smem_addr), "l"(gmem_src),
           "r"(kDimH),   "r"(kDimW),   "r"(kDimZ),
           "r"(kCoordH), "r"(kCoordW), "r"(kCoordZ),
           "r"(kCubeH),  "r"(kCubeW),  "r"(kCubeZ), "r"(kCubeN)
        : "memory");
#elif defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150
    constexpr int kDimW = 128, kDimH = 1, kDimN = 1;
    constexpr int kCubeW = 128, kCubeH = 1, kCubeN = 1;
    constexpr uint64_t kStrideW = 4;                 // bytes per b32 element
    constexpr uint64_t kStrideN = kStrideW * kDimW;  // one plane (unused, dim_h=1)
    constexpr int kCoordW = 0, kCoordH = 0, kCoordN = 0;
    constexpr int kSwzlMode = 0;                    // 0 = linear, 1 = swizzled
    const uint32_t smem_addr =
        static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile(
        "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.linear.b32"
        " [%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;\n"
        :: "r"(smem_addr), "l"(gmem_src),
           "r"(kDimW),   "r"(kDimH),   "r"(kDimN),
           "r"(kCubeW),  "r"(kCubeH),  "r"(kCubeN),
           "l"(kStrideW), "l"(kStrideN),
           "r"(kCoordW), "r"(kCoordH), "r"(kCoordN),
           "r"(kSwzlMode)
        : "memory");
#else
    trap();
#endif
}

template <int kNumRanks, bool kMaybeWithBias, typename dtype_t, int kMaxNumRanks,
          bool kUseAIU, typename AddrFn, typename ReceiveTWFn>
__device__ int combine_token(bool is_token_in_rank, int head_idx,
                             int lane_id, int hidden_int4, int num_topk,
                             int4* combined_row, float* combined_topk_weights,
                             const int4* bias_0_int4, const int4* bias_1_int4,
                             int num_max_recv_tokens, const AddrFn& recv_addr_fn, const ReceiveTWFn& recv_tw_fn,
                             int4* stage_warp) {
    constexpr auto kDtypePerInt4 = sizeof(int4) / sizeof(dtype_t);

    // Broadcast current heads
    // Lane `i` holds the head of rank `i` and `is_token_in_rank`
    EP_STATIC_ASSERT(kMaxNumRanks <= 32, "Too many ranks");
    int num_topk_ranks = 0, topk_ranks[kMaxNumRanks], slot_indices[kMaxNumRanks];
    #pragma unroll
    for (int i = 0; i < kNumRanks; ++ i) if (__shfl_sync(0xffffffff, is_token_in_rank, i)) {
        EP_DEVICE_ASSERT(num_topk_ranks < kMaxNumRanks);
        slot_indices[num_topk_ranks] = __shfl_sync(0xffffffff, head_idx, i) % num_max_recv_tokens;
        topk_ranks[num_topk_ranks ++] = i;
    }
    EP_DEVICE_ASSERT(num_topk_ranks <= kMaxNumRanks);

    // Reduce data
    // The host selects AIU only for BF16 rows containing whole 512B tiles.
    if constexpr (kUseAIU) {
        // Each lane reduces its output column from the completed shared tile.
        constexpr int kTile = 32;                          // int4 per tile == 512B
        constexpr int kStages = EP_COMBINE_ASYNC_STAGES;
        const int num_tiles = hidden_int4 / kTile;

        // Per-warp stage layout: [stage][rank][kTile int4].
        auto stage_buf = [&](int s, int r) -> int4* {
            return stage_warp + (s * EP_COMBINE_STAGE_RANKS + r) * kTile;
        };
        // Issue tile `t` for every participating rank into stage `s`.
        auto issue_tile = [&](int s, int t) {
            const int shifted = t * kTile;
            // All lanes issue the same addresses; shuffled rank metadata is uniform.
            #pragma unroll
            for (int r = 0; r < EP_COMBINE_STAGE_RANKS; ++ r) {
                if (r < num_topk_ranks) {
                    const int src_rank = topk_ranks[r];
                    const int slot_idx = slot_indices[r];
                    int4* dst = stage_buf(s, r);
                    combine_aiu_bulk_tile_512B(dst, recv_addr_fn(src_rank, slot_idx, shifted));
                }
            }
            combine_cp_async_commit();
        };

        EP_STATIC_ASSERT(kStages == 1 or kStages == 2,
                         "Only 1 or 2 cp.async pipeline stages are supported");

        if (num_topk_ranks > EP_COMBINE_STAGE_RANKS) {
            const int num_batches = (num_topk_ranks + EP_COMBINE_STAGE_RANKS - 1) / EP_COMBINE_STAGE_RANKS;
            // Stream (tile, rank batch) pairs through the configured stage slots.
            // Only a tile's FP32 accumulator survives across rank batches.
            auto issue_batch = [&](int s, int t, int batch) {
                const int first_rank = batch * EP_COMBINE_STAGE_RANKS;
                #pragma unroll
                for (int r = 0; r < EP_COMBINE_STAGE_RANKS; ++ r) {
                    const int j = first_rank + r;
                    if (j < num_topk_ranks)
                        combine_aiu_bulk_tile_512B(stage_buf(s, r),
                            recv_addr_fn(topk_ranks[j], slot_indices[j], t * kTile));
                }
                combine_cp_async_commit();
            };
            if constexpr (kStages == 2) {
                if (num_tiles > 0) issue_batch(0, 0, 0);
            }
            for (int t = 0; t < num_tiles; ++ t) {
                float values[kDtypePerInt4] = {0};
                for (int batch = 0; batch < num_batches; ++ batch) {
                    const int s = (t * num_batches + batch) % kStages;
                    if constexpr (kStages == 1) {
                        issue_batch(s, t, batch);
                        combine_cp_async_wait<0>();
                    } else {
                        const bool last_batch = batch + 1 == num_batches;
                        const int next_tile = t + static_cast<int>(last_batch);
                        const int next_batch = last_batch ? 0 : batch + 1;
                        if (next_tile < num_tiles) {
                            issue_batch((s + 1) % kStages, next_tile, next_batch);
                            combine_cp_async_wait<1>();
                        } else {
                            combine_cp_async_wait<0>();
                        }
                    }
                    __syncwarp();
                    #pragma unroll
                    for (int r = 0; r < EP_COMBINE_STAGE_RANKS; ++ r) {
                        if (batch * EP_COMBINE_STAGE_RANKS + r < num_topk_ranks) {
                            int4 recv_value_int4 = stage_buf(s, r)[lane_id];
                            const auto recv_value_dtypes = reinterpret_cast<const dtype_t*>(&recv_value_int4);
                            #pragma unroll
                            for (int k = 0; k < kDtypePerInt4; ++ k)
                                values[k] += static_cast<float>(recv_value_dtypes[k]);
                        }
                    }
                    // All lanes must finish reading before this slot is reused.
                    __syncwarp();
                }
                int4 out_int4;
                auto out_dtypes = reinterpret_cast<dtype_t*>(&out_int4);
                #pragma unroll
                for (int k = 0; k < kDtypePerInt4; ++ k)
                    out_dtypes[k] = static_cast<dtype_t>(values[k]);
                st_na_global(combined_row + t * kTile + lane_id, out_int4);
            }
        } else {
            // Prime tile 0 for double buffering.
            if constexpr (kStages == 2) {
                if (num_tiles > 0)
                    issue_tile(0, 0);
            }

            for (int t = 0; t < num_tiles; ++ t) {
                const int s = t % kStages;

                if constexpr (kStages == 1) {
                    // No overlap: issue this tile, drain, reduce.
                    issue_tile(0, t);
                    combine_cp_async_wait<0>();
                } else {
                    // Prefetch the next tile, wait for the current one; drain at the tail.
                    const int nxt = t + 1;
                    if (nxt < num_tiles) {
                        issue_tile(nxt % kStages, nxt);
                        combine_cp_async_wait<kStages - 1>();
                    } else {
                        combine_cp_async_wait<0>();
                    }
                }
                __syncwarp();

                float values[kDtypePerInt4] = {0};
                #pragma unroll
                for (int j = 0; j < num_topk_ranks; ++ j) {
                    int4 recv_value_int4 = stage_buf(s, j)[lane_id];
                    auto recv_value_dtypes = reinterpret_cast<const dtype_t*>(&recv_value_int4);
                    #pragma unroll
                    for (int k = 0; k < kDtypePerInt4; ++ k)
                        values[k] += static_cast<float>(recv_value_dtypes[k]);
                }

                int4 out_int4;
                auto out_dtypes = reinterpret_cast<dtype_t*>(&out_int4);
                #pragma unroll
                for (int k = 0; k < kDtypePerInt4; ++ k)
                    out_dtypes[k] = static_cast<dtype_t>(values[k]);
                st_na_global(combined_row + t * kTile + lane_id, out_int4);

                // Release stage `s` before it is reused (for kStages == 2 the
                // next reuse is tile t+2, which will be issued in iteration t+1).
                __syncwarp();
            }
        }
    } else {  // if constexpr (kUseAIU)
        auto recv_fn = [&](int src_rank, int slot_idx, int i) -> int4 {
            return ld_nc_global(recv_addr_fn(src_rank, slot_idx, i));
        };
        combine_token_sync_reduce<kMaybeWithBias, dtype_t>(
            lane_id, hidden_int4, num_topk_ranks, topk_ranks, slot_indices,
            combined_row, bias_0_int4, bias_1_int4, recv_fn);
    }

    // Reduce `topk_weights`
    if (lane_id < num_topk) {
        float value = 0;
        #pragma unroll
        for (int i = 0; i < num_topk_ranks; ++ i)
            value += recv_tw_fn(topk_ranks[i], slot_indices[i], lane_id);
        st_na_global(combined_topk_weights + lane_id, value);
    }

    // Return the minimum top-k rank
    return topk_ranks[0];
}

template<typename Backend, bool kLowLatencyMode,
         int kNumRDMARanks, typename dtype_t,
         int kNumCombineForwarderWarps,
         int kNumRanksPerNode,
         bool kUseAIU,
         int kNumTopkRDMARanks = get_num_topk_rdma_ranks(kNumRDMARanks),
         int kNumWarpsPerForwarder = (kNumCombineForwarderWarps / kNumRDMARanks > 0) ? kNumCombineForwarderWarps / kNumRDMARanks : 1,
         int kNumForwarders = kNumRDMARanks * kNumWarpsPerForwarder,
         int kNumRDMAReceivers = kNumForwarders - kNumRanksPerNode>
__global__ void __launch_bounds__((kNumForwarders + 1) * 32, 1)
combine(int4* combined_x, float* combined_topk_weights,
        const bool* is_combined_token_in_rank,
        const int4* x, const float* topk_weights,
        const int4* bias_0, const int4* bias_1,
        const int* combined_rdma_head, const int* combined_nvl_head,
        const SourceMeta* src_meta, const int* rdma_channel_prefix_matrix, const int* rdma_rank_prefix_sum, const int* gbl_channel_prefix_matrix,
        const int* gbl_rank_prefix_sum, int num_tokens, int num_combined_tokens, int hidden, int num_topk,
        void* rdma_buffer_ptr, int num_max_rdma_chunked_send_tokens, int num_max_rdma_chunked_recv_tokens,
        void** buffer_ptrs, int num_max_nvl_chunked_send_tokens, int num_max_nvl_chunked_recv_tokens,
        int rank, int num_ranks, uint64_t timeout_cycles,
        typename Backend::Handle comm_handle) {
    enum class WarpRole {
        kNVLSender,
        kNVLAndRDMAForwarder,
        kRDMAReceiver,
        kCoordinator
    };

    const auto sm_id = static_cast<int>(blockIdx.x);
    const auto num_threads = static_cast<int>(blockDim.x), num_warps = num_threads / 32;
    const auto thread_id = static_cast<int>(threadIdx.x), lane_id = get_lane_id();
    const auto num_channels = static_cast<int>(gridDim.x) / 2, channel_id = sm_id / 2;
    const bool is_forwarder_sm = sm_id % 2 == 1;

    EP_DEVICE_ASSERT(num_topk <= 32);
    EP_DEVICE_ASSERT(hidden % (sizeof(int4) / sizeof(dtype_t)) == 0);
    const auto hidden_int4 = hidden / (sizeof(int4) / sizeof(dtype_t));

    // NOTES: we decouple a channel into 2 SMs
    const auto rdma_rank = rank / kNumRanksPerNode, nvl_rank = rank % kNumRanksPerNode;
    // Per-invocation communication object (Rail team, channel-based context).
    typename Backend::template Comm<kLowLatencyMode, kNumRanksPerNode, TeamKind::Rail> comm(comm_handle, channel_id, nvl_rank);
    auto role_meta = [=]() -> std::pair<WarpRole, int> {
        auto warp_id = thread_id / 32;
        if (not is_forwarder_sm) {
            if (warp_id < kNumRanksPerNode) {
                auto shuffled_warp_id = warp_id;
                shuffled_warp_id = (shuffled_warp_id + channel_id) % kNumRanksPerNode;
                return {WarpRole::kNVLSender, shuffled_warp_id};
            } else if (warp_id < kNumForwarders) {
                auto shuffled_warp_id = warp_id - kNumRanksPerNode;
                return {WarpRole::kRDMAReceiver, warp_id - kNumRanksPerNode};
            } else {
                return {WarpRole::kCoordinator, 0};
            }
        } else {
            if (warp_id < kNumForwarders) {
                auto shuffled_warp_id = (warp_id + channel_id) % kNumForwarders;
                return {WarpRole::kNVLAndRDMAForwarder, shuffled_warp_id};
            } else {
                return {WarpRole::kCoordinator, 0};
            }
        }
    }();
    auto warp_role = role_meta.first;
    auto warp_id = role_meta.second;

    EP_DEVICE_ASSERT(num_warps == kNumForwarders + 1);
    auto num_max_nvl_chunked_recv_tokens_per_rdma = num_max_nvl_chunked_recv_tokens / kNumRDMARanks;

    if (warp_role == WarpRole::kNVLSender) {
        // NVL producers
        const auto dst_nvl_rank = warp_id;

        // NVL layouts
        // NOTES: to avoid deadlocks, we use separate NVL buffers for different RDMA sources
        auto dst_buffer_ptr = buffer_ptrs[dst_nvl_rank], local_buffer_ptr = buffer_ptrs[nvl_rank];
        auto nvl_channel_x = AsymBuffer<int4>(dst_buffer_ptr, num_max_nvl_chunked_recv_tokens * hidden_int4, kNumRanksPerNode, channel_id, num_channels, nvl_rank).advance_also(local_buffer_ptr);
        auto nvl_channel_src_meta = AsymBuffer<SourceMeta>(dst_buffer_ptr, num_max_nvl_chunked_recv_tokens, kNumRanksPerNode, channel_id, num_channels, nvl_rank).advance_also(local_buffer_ptr);
        auto nvl_channel_topk_weights = AsymBuffer<float>(dst_buffer_ptr, num_max_nvl_chunked_recv_tokens * num_topk, kNumRanksPerNode, channel_id, num_channels, nvl_rank).advance_also(local_buffer_ptr);
        auto nvl_channel_head = AsymBuffer<int>(local_buffer_ptr, kNumRDMARanks, kNumRanksPerNode, channel_id, num_channels, dst_nvl_rank).advance_also(dst_buffer_ptr);
        auto nvl_channel_tail = AsymBuffer<int>(dst_buffer_ptr, kNumRDMARanks, kNumRanksPerNode, channel_id, num_channels, nvl_rank).advance_also(local_buffer_ptr);

        // Get tasks for each RDMA lane
        int token_start_idx = 0, token_end_idx = 0;
        if (lane_id < kNumRDMARanks) {
            int prefix_idx = (lane_id * kNumRanksPerNode + dst_nvl_rank) * num_channels + channel_id;
            token_start_idx = gbl_channel_prefix_matrix[prefix_idx];
            // if it is the last channel, set token_end_idx to actual recevied token count
            token_end_idx = (prefix_idx == num_channels * num_ranks - 1) ? gbl_rank_prefix_sum[num_ranks - 1] : gbl_channel_prefix_matrix[prefix_idx + 1];
        }
        __syncwarp();

        // NOTES: here the cached value of each lane is only responsible for a single RDMA buffer
        int cached_channel_head_idx = 0, cached_channel_tail_idx = 0;
        EP_STATIC_ASSERT(kNumRDMARanks <= 32, "Invalid number of RDMA peers");

        // Iterate over all tokens and send by chunks
        while (true) {
            // Exit if possible
            if (__all_sync(0xffffffff, token_start_idx >= token_end_idx))
                break;

            // Decide the next RDMA buffer to send
            bool is_lane_ready = false;
            auto start_time = clock64();
            while (true) {
                int num_used_slots = cached_channel_tail_idx - cached_channel_head_idx;
                is_lane_ready = lane_id < kNumRDMARanks and token_start_idx < token_end_idx and num_max_nvl_chunked_recv_tokens_per_rdma - num_used_slots >= num_max_nvl_chunked_send_tokens;
                if (__any_sync(0xffffffff, is_lane_ready))
                    break;

                // Retry
                if (lane_id < kNumRDMARanks and token_start_idx < token_end_idx)
                    cached_channel_head_idx = ld_volatile_global(nvl_channel_head.buffer() + lane_id);

                // Timeout check
                if (clock64() - start_time > timeout_cycles and lane_id < kNumRDMARanks) {
                    printf("DeepEP combine NVL sender timeout, channel: %d, RDMA: %d, nvl: %d, dst NVL: %d, RDMA lane: %d, head: %d, tail: %d, start: %d, end: %d\n",
                           channel_id, rdma_rank, nvl_rank, dst_nvl_rank, lane_id, ld_volatile_global(nvl_channel_head.buffer() + lane_id), cached_channel_tail_idx,
                           token_start_idx, token_end_idx);
                    trap();
                }
            }

            // Sync token start index and count
            for (int current_rdma_idx = 0; current_rdma_idx < kNumRDMARanks; ++ current_rdma_idx) {
                if (__shfl_sync(0xffffffff, (token_start_idx >= token_end_idx) or (not is_lane_ready), current_rdma_idx))
                    continue;

                // Sync token start index
                auto token_idx = static_cast<int64_t>(__shfl_sync(0xffffffff, token_start_idx, current_rdma_idx));
                int num_tokens_in_chunk = __shfl_sync(0xffffffff, min(num_max_nvl_chunked_send_tokens, token_end_idx - token_start_idx), current_rdma_idx);

                // Send by chunk
                for (int chunk_idx = 0; chunk_idx < num_tokens_in_chunk; ++ chunk_idx, ++ token_idx) {
                    // Get an empty slot
                    int dst_slot_idx = 0;
                    if (lane_id == current_rdma_idx) {
                        dst_slot_idx = (cached_channel_tail_idx ++) % num_max_nvl_chunked_recv_tokens_per_rdma;
                        dst_slot_idx = current_rdma_idx * num_max_nvl_chunked_recv_tokens_per_rdma + dst_slot_idx;
                    }
                    dst_slot_idx = __shfl_sync(0xffffffff, dst_slot_idx, current_rdma_idx);

                    // Copy data
#ifndef BYPASS_ICN
                    auto shifted_x_buffers = nvl_channel_x.buffer() + dst_slot_idx * hidden_int4;
                    auto shifted_x = x + token_idx * hidden_int4;

                    __syncwarp();
                    RemoteBulkCopy<int4, (kNumRanksPerNode > 8 ? 1 : 4)>(shifted_x, shifted_x_buffers, hidden_int4, lane_id, dst_nvl_rank != nvl_rank);
#endif

                    // Copy source meta
                    if (lane_id == 0)
                        st_na_global(nvl_channel_src_meta.buffer() + dst_slot_idx, ld_nc_global(src_meta + token_idx));

                    // Copy `topk_weights`
                    if (lane_id < num_topk)
                        st_na_global(nvl_channel_topk_weights.buffer() + dst_slot_idx * num_topk + lane_id, ld_nc_global(topk_weights + token_idx * num_topk + lane_id));
                }
                lane_id == current_rdma_idx ? (token_start_idx = static_cast<int>(token_idx)) : 0;
            }

            // Move queue tail
            __syncwarp();
            if (lane_id < kNumRDMARanks and is_lane_ready)
                st_release_sys_global(nvl_channel_tail.buffer() + lane_id, cached_channel_tail_idx);
        }
    } else {
        // Combiners and coordinators
        // RDMA symmetric layout
        auto hidden_bytes = hidden_int4 * sizeof(int4);
        auto num_bytes_per_rdma_token = get_num_bytes_per_rdma_token(hidden_int4, 0, 0, num_topk);
        auto rdma_channel_data = SymBuffer<int8_t>(rdma_buffer_ptr, num_max_rdma_chunked_recv_tokens * num_bytes_per_rdma_token, kNumRDMARanks, channel_id, num_channels);
        auto rdma_channel_head = SymBuffer<uint64_t, false>(rdma_buffer_ptr, 1, kNumRDMARanks, channel_id, num_channels);
        auto rdma_channel_tail = SymBuffer<uint64_t, false>(rdma_buffer_ptr, 1, kNumRDMARanks, channel_id, num_channels);

        // NVL layouts
        void* local_nvl_buffer = buffer_ptrs[nvl_rank];
        void* nvl_buffers[kNumRanksPerNode];
        #pragma unroll
        for (int i = 0; i < kNumRanksPerNode; ++ i)
            nvl_buffers[i] = buffer_ptrs[i];
        auto nvl_channel_x = AsymBuffer<int4>(local_nvl_buffer, num_max_nvl_chunked_recv_tokens * hidden_int4, kNumRanksPerNode, channel_id, num_channels).advance_also<kNumRanksPerNode>(nvl_buffers);
        auto nvl_channel_src_meta = AsymBuffer<SourceMeta>(local_nvl_buffer, num_max_nvl_chunked_recv_tokens, kNumRanksPerNode, channel_id, num_channels).advance_also<kNumRanksPerNode>(nvl_buffers);
        auto nvl_channel_topk_weights = AsymBuffer<float>(local_nvl_buffer, num_max_nvl_chunked_recv_tokens * num_topk, kNumRanksPerNode, channel_id, num_channels).advance_also<kNumRanksPerNode>(nvl_buffers);
        auto nvl_channel_head = AsymBuffer<int, kNumRanksPerNode>(nvl_buffers, kNumRDMARanks, kNumRanksPerNode, channel_id, num_channels, nvl_rank).advance_also(local_nvl_buffer);
        auto nvl_channel_tail = AsymBuffer<int>(local_nvl_buffer, kNumRDMARanks, kNumRanksPerNode, channel_id, num_channels).advance_also<kNumRanksPerNode>(nvl_buffers);

        // Combiner warp synchronization
        __shared__ volatile int forwarder_nvl_head[kNumForwarders][kNumRanksPerNode];
        __shared__ volatile bool forwarder_retired[kNumForwarders];
        __shared__ volatile int rdma_receiver_rdma_head[kNumRDMAReceivers][kNumRDMARanks];
        __shared__ volatile bool rdma_receiver_retired[kNumRDMAReceivers];
        auto sync_forwarder_smem = [=]() { asm volatile("ppu.bar.sync 0, %0;" :: "r"((kNumForwarders + 1) * 32)); };
        auto sync_rdma_receiver_smem = [=]() { asm volatile("ppu.bar.sync 1, %0;" :: "r"((kNumRDMAReceivers + 1) * 32)); };

#if (defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100) || (defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 150)
        // Allocate once per block, avoiding duplicate arrays in helper instantiations.
        // Each warp owns a disjoint slice; rank batches reuse its stage slots.
        constexpr bool kUseAIUCombine = kUseAIU;
        int4* stage_warp = nullptr;
        if constexpr (kUseAIUCombine) {
            constexpr int kStageInt4PerWarp = EP_COMBINE_ASYNC_STAGES * EP_COMBINE_STAGE_RANKS * 32;
            __shared__ int4 combine_stage[(kNumForwarders + 1) * kStageInt4PerWarp];
            stage_warp = combine_stage + warp_id * kStageInt4PerWarp;
        }
#else
        constexpr bool kUseAIUCombine = false;
        int4* stage_warp = nullptr;
#endif

        if (warp_role == WarpRole::kNVLAndRDMAForwarder) {
            // Receive from NVL ranks and forward to RDMA ranks
            // NOTES: this part is using "large warps" for each RDMA ranks
            const auto dst_rdma_rank = warp_id / kNumWarpsPerForwarder;
            const auto sub_warp_id = warp_id % kNumWarpsPerForwarder;
            auto send_buffer = dst_rdma_rank == rdma_rank ? rdma_channel_data.recv_buffer(dst_rdma_rank) : rdma_channel_data.send_buffer(dst_rdma_rank);
            auto sync_large_warp = [=]() {
                if (kNumWarpsPerForwarder == 1) {
                    __syncwarp();
                } else {
                    asm volatile("ppu.bar.sync %0, %1;" :: "r"(dst_rdma_rank + 2), "r"(kNumWarpsPerForwarder * 32));
                }
            };
            EP_STATIC_ASSERT(kNumWarpsPerForwarder == 1 or kNumRDMARanks + 2 <= 16, "Barriers are not enough");

            // Advance to the corresponding NVL buffer
            nvl_channel_x.advance(dst_rdma_rank * num_max_nvl_chunked_recv_tokens_per_rdma * hidden_int4);
            nvl_channel_src_meta.advance(dst_rdma_rank * num_max_nvl_chunked_recv_tokens_per_rdma);
            nvl_channel_topk_weights.advance(dst_rdma_rank * num_max_nvl_chunked_recv_tokens_per_rdma * num_topk);
            nvl_channel_head.advance(dst_rdma_rank);
            nvl_channel_tail.advance(dst_rdma_rank);

            // Clean shared memory and sync
            EP_DEVICE_ASSERT(kNumRanksPerNode <= 32);
            lane_id < kNumRanksPerNode ? (forwarder_nvl_head[warp_id][lane_id] = 0) : 0;
            lane_id == 0 ? (forwarder_retired[warp_id] = false) : false;
            sync_forwarder_smem();

            // Get count and cached head
            int cached_nvl_channel_tail_idx = 0;
            int num_tokens_to_combine = rdma_channel_prefix_matrix[dst_rdma_rank * num_channels + channel_id];
            int num_tokens_prefix = channel_id == 0 ? 0 : rdma_channel_prefix_matrix[dst_rdma_rank * num_channels + channel_id - 1];
            num_tokens_to_combine -= num_tokens_prefix;
            num_tokens_prefix += dst_rdma_rank == 0 ? 0 : rdma_rank_prefix_sum[dst_rdma_rank - 1];
            combined_nvl_head += num_tokens_prefix * kNumRanksPerNode;

            // Iterate over all tokens and combine by chunks
            for (int token_start_idx = 0; token_start_idx < num_tokens_to_combine; token_start_idx += num_max_rdma_chunked_send_tokens) {
                // Check destination queue emptiness, or wait a buffer to be released
                auto token_end_idx = min(token_start_idx + num_max_rdma_chunked_send_tokens, num_tokens_to_combine);
                auto num_chunked_tokens = token_end_idx - token_start_idx;
                auto start_time = clock64();
                int last_rdma_channel_head = 0;
                while (sub_warp_id == 0 and lane_id == 0) {
                    // Inequality: `num_max_rdma_chunked_recv_tokens - (tail - head) >= num_chunked_tokens`
                    // Here, `token_start_idx` is the actual tail
                    last_rdma_channel_head = comm.load_rdma_channel_head(
                            rdma_channel_head.buffer(dst_rdma_rank), last_rdma_channel_head);
                    int num_used_slots = token_start_idx - last_rdma_channel_head;
                    if (num_max_rdma_chunked_recv_tokens - num_used_slots >= num_chunked_tokens)
                        break;

                    // Timeout check
                    if (clock64() - start_time > timeout_cycles) {
                        printf("DeepEP combine forwarder (RDMA check) timeout, channel: %d, RDMA: %d, nvl: %d, dst RDMA: %d, head: %ld, tail: %d, chunked: %d, cached head: %d\n",
                               channel_id, rdma_rank, nvl_rank, dst_rdma_rank,
                               static_cast<long>(comm.load_rdma_channel_head(rdma_channel_head.buffer(dst_rdma_rank))),
                               token_start_idx, num_chunked_tokens, last_rdma_channel_head);
                        trap();
                    }
                }
                sync_large_warp();

                // Combine and write to the RDMA buffer
                for (int token_idx = token_start_idx + sub_warp_id; token_idx < token_end_idx; token_idx += kNumWarpsPerForwarder) {
                    // Read expected head
                    EP_STATIC_ASSERT(kNumRDMARanks <= 32, "Invalid number of RDMA peers");
                    int expected_head = -1;
                    if (lane_id < kNumRanksPerNode) {
                        expected_head = ld_nc_global(combined_nvl_head + token_idx * kNumRanksPerNode + lane_id);
                        expected_head < 0 ? (forwarder_nvl_head[warp_id][lane_id] = -expected_head - 1)
                                          : (forwarder_nvl_head[warp_id][lane_id] = expected_head);
                    }

                    // Wait lanes to be ready
                    start_time = clock64();
                    while (cached_nvl_channel_tail_idx <= expected_head) {
                        cached_nvl_channel_tail_idx = ld_acquire_sys_global(nvl_channel_tail.buffer(lane_id));

                        // Timeout check
                        if (clock64() - start_time > timeout_cycles and lane_id < kNumRanksPerNode) {
                            printf("DeepEP combine forwarder (NVL check) timeout, channel: %d, RDMA: %d, nvl: %d, src NVL: %d, dst RDMA: %d, tail: %d, waiting: %d, total: %d, sub: %d, large: %d, expected: %d\n",
                                   channel_id, rdma_rank, nvl_rank, lane_id, dst_rdma_rank, cached_nvl_channel_tail_idx, token_idx, num_tokens_to_combine, sub_warp_id, kNumWarpsPerForwarder, expected_head);
                            trap();
                        }
                    }

                    // Combine current token
                    auto rdma_slot_idx = token_idx % num_max_rdma_chunked_recv_tokens;
                    void* shifted = send_buffer + rdma_slot_idx * num_bytes_per_rdma_token;
                    auto recv_addr_fn = [&](int src_nvl_rank, int slot_idx, int hidden_int4_idx) -> const int4* { return nvl_channel_x.buffer(src_nvl_rank) + slot_idx * hidden_int4 + hidden_int4_idx; };
                    auto recv_tw_fn = [&](int src_nvl_rank, int slot_idx, int topk_idx) -> float { return ld_nc_global(nvl_channel_topk_weights.buffer(src_nvl_rank) + slot_idx * num_topk + topk_idx); };
                    combine_token<kNumRanksPerNode, false, dtype_t, kNumRanksPerNode,
                                  kUseAIUCombine>(expected_head >= 0,
                                                                                 expected_head, lane_id,
                                                                                 hidden_int4, num_topk,
                                                                                 static_cast<int4*>(shifted),
                                                                                 reinterpret_cast<float*>(static_cast<int8_t*>(shifted) + hidden_bytes + sizeof(SourceMeta)),
                                                                                 nullptr, nullptr, num_max_nvl_chunked_recv_tokens_per_rdma, recv_addr_fn, recv_tw_fn, stage_warp);

                    // Update head
                    if (lane_id < kNumRanksPerNode)
                        expected_head < 0 ? (forwarder_nvl_head[warp_id][lane_id] = -expected_head - 1) : (forwarder_nvl_head[warp_id][lane_id] = expected_head + 1);
                }
                sync_large_warp();

                // Issue RDMA send
                if (sub_warp_id == kNumWarpsPerForwarder - 1) {
                    if (dst_rdma_rank != rdma_rank) {
#ifndef BYPASS_RDMA
                        auto rdma_slot_idx = token_start_idx % num_max_rdma_chunked_recv_tokens;
                        const size_t num_bytes_per_msg = num_chunked_tokens * num_bytes_per_rdma_token;
                        const auto dst_ptr = rdma_channel_data.recv_buffer(rdma_rank) + rdma_slot_idx * num_bytes_per_rdma_token;
                        const auto src_ptr = rdma_channel_data.send_buffer(dst_rdma_rank) + rdma_slot_idx * num_bytes_per_rdma_token;
                        comm.put_data_warp(dst_ptr, src_ptr, num_bytes_per_msg, dst_rdma_rank, lane_id, 0);
#endif
                        if constexpr (Backend::kind == BackendKind::Sailshmem)
                            comm.fence();
                    } else {
                        memory_fence();
                    }

                    // Write new RDMA tail
                    __syncwarp();
                    if (lane_id == 0) {
                        comm.rdma_channel_tail_notify(rdma_channel_tail.buffer(rdma_rank),
                                                      token_end_idx,
                                                      static_cast<int64_t>(num_chunked_tokens), dst_rdma_rank);
                    }
                }
            }

            // Retired
            __syncwarp();
            if (lane_id == 0)
                forwarder_retired[warp_id] = true;
        } else if (warp_role == WarpRole::kRDMAReceiver) {
            // Receive from RDMA ranks and write to the output tensor
            // Clean shared memory and sync
            EP_DEVICE_ASSERT(kNumRDMARanks <= 32);
            lane_id < kNumRDMARanks ? (rdma_receiver_rdma_head[warp_id][lane_id] = 0) : 0;
            lane_id == 0 ? (rdma_receiver_retired[warp_id] = false) : 0;
            sync_rdma_receiver_smem();

            // The same tokens as the dispatch process
            int token_start_idx, token_end_idx;
            get_channel_task_range(num_combined_tokens, num_channels, channel_id, token_start_idx, token_end_idx);

            // Iterate over all tokens and combine
            int cached_channel_tail_idx = 0;
            for (int64_t token_idx = token_start_idx + warp_id; token_idx < token_end_idx; token_idx += kNumRDMAReceivers) {
                // Read expected head
                EP_STATIC_ASSERT(kNumRDMARanks <= 32, "Invalid number of RDMA peers");
                int expected_head = -1;
                if (lane_id < kNumRDMARanks) {
                    expected_head = ld_nc_global(combined_rdma_head + token_idx * kNumRDMARanks + lane_id);
                    (expected_head < 0) ? (rdma_receiver_rdma_head[warp_id][lane_id] = -expected_head - 1) : (rdma_receiver_rdma_head[warp_id][lane_id] = expected_head);
                }

                // Wait lanes to be ready
                auto start_time = clock64();
                while (cached_channel_tail_idx <= expected_head) {
                    cached_channel_tail_idx = comm.load_rdma_channel_tail(
                            rdma_channel_tail.buffer(lane_id), cached_channel_tail_idx);

                    // Timeout check
                    if (clock64() - start_time > timeout_cycles) {
                        printf("DeepEP combine RDMA receiver timeout, channel: %d, RDMA: %d, nvl: %d, src RDMA: %d, tail: %d, waiting: %ld, expect: %d, cached tail: %d\n",
                               channel_id, rdma_rank, nvl_rank, lane_id,
                               comm.load_rdma_channel_tail(rdma_channel_tail.buffer(lane_id)),
                               token_idx, expected_head, cached_channel_tail_idx);
                        trap();
                    }
                }
                __syncwarp();

                // Combine current token
                auto recv_addr_fn = [&](int src_rdma_rank, int slot_idx, int hidden_int4_idx) -> const int4* { return reinterpret_cast<const int4*>(rdma_channel_data.recv_buffer(src_rdma_rank) + slot_idx * num_bytes_per_rdma_token) + hidden_int4_idx;};
                auto recv_tw_fn = [&](int src_rdma_rank, int slot_idx, int topk_idx) -> float { return ld_nc_global(reinterpret_cast<const float*>(rdma_channel_data.recv_buffer(src_rdma_rank) + slot_idx * num_bytes_per_rdma_token + hidden_bytes + sizeof(SourceMeta)) + topk_idx);};
                combine_token<kNumRDMARanks, true, dtype_t, kNumTopkRDMARanks,
                              false>(expected_head >= 0,
                                                                         expected_head, lane_id,
                                                                         hidden_int4, num_topk,
                                                                         combined_x + token_idx * hidden_int4,
                                                                         combined_topk_weights + token_idx * num_topk,
                                                                         bias_0 == nullptr ? nullptr : bias_0 + token_idx * hidden_int4,
                                                                         bias_1 == nullptr ? nullptr : bias_1 + token_idx * hidden_int4,
                                                                         num_max_rdma_chunked_recv_tokens, recv_addr_fn, recv_tw_fn, stage_warp);
            }

            // Retired
            __syncwarp();
            if (lane_id == 0)
                rdma_receiver_retired[warp_id] = true;
        } else {
            // Coordinator
            // Sync shared memory status
            is_forwarder_sm ? sync_forwarder_smem() : sync_rdma_receiver_smem();
            const auto num_warps_per_rdma_rank = kNumForwarders / kNumRDMARanks;

            int last_rdma_head = 0;
            int last_nvl_head[kNumRDMARanks] = {0};
            int dst_rdma_rank = lane_id < kNumRDMARanks ? lane_id : 0;
            int dst_nvl_rank = lane_id < kNumRanksPerNode ? lane_id : 0;
            EP_STATIC_ASSERT(kNumCombineForwarderWarps <= 32, "Invalid number of forwarder warps");
            while (true) {
                // Retired
                if (not is_forwarder_sm and __all_sync(0xffffffff, lane_id >= kNumRDMAReceivers or rdma_receiver_retired[lane_id]))
                    break;
                if (is_forwarder_sm and __all_sync(0xffffffff, lane_id >= kNumForwarders or forwarder_retired[lane_id]))
                    break;

                // Find minimum head for RDMA ranks
                if (not is_forwarder_sm) {
                    int min_head = std::numeric_limits<int>::max();
                    #pragma unroll
                    for (int i = 0; i < kNumRDMAReceivers; ++ i) if (not rdma_receiver_retired[i])
                        min_head = min(min_head, rdma_receiver_rdma_head[i][dst_rdma_rank]);
                    if (min_head != std::numeric_limits<int>::max() and min_head >= last_rdma_head + num_max_rdma_chunked_send_tokens and lane_id < kNumRDMARanks) {
                        comm.rdma_channel_head_notify(rdma_channel_head.buffer(rdma_rank),
                                                      min_head,
                                                      static_cast<int64_t>(min_head - last_rdma_head), dst_rdma_rank);
                        last_rdma_head = min_head;
                    }
                } else {
                    // Find minimum head for NVL ranks
                    #pragma unroll
                    for (int i = 0; i < kNumRDMARanks; ++ i) {
                        int min_head = std::numeric_limits<int>::max();
                        #pragma unroll
                        for (int j = 0; j < num_warps_per_rdma_rank; ++ j) if (not forwarder_retired[i * num_warps_per_rdma_rank + j])
                            min_head = min(min_head, forwarder_nvl_head[i * num_warps_per_rdma_rank + j][dst_nvl_rank]);
                        if (min_head != std::numeric_limits<int>::max() and min_head > last_nvl_head[i] and lane_id < kNumRanksPerNode)
                            st_relaxed_sys_global(nvl_channel_head.buffer_by(dst_nvl_rank) + i, last_nvl_head[i] = min_head);
                    }
                }

                // Nanosleep and let other warps work
                __nanosleep(NUM_WAIT_NANOSECONDS);
            }
        }
    }
}

} // namespace internode
} // namespace legacy
} // namespace deep_ep
