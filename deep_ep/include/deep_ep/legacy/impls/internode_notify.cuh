#pragma once

#include <deep_ep/legacy/common/configs.cuh>
#include <deep_ep/legacy/common/buffer.cuh>
#include <deep_ep/legacy/common/utils.cuh>
#include <deep_ep/legacy/common/internode_utils.cuh>
#include <deep_ep/legacy/common/backend_traits.cuh>

namespace deep_ep {
namespace legacy {
namespace internode {

template <typename Backend, bool kLowLatencyMode, int kNumRDMARanks, int kNumRanksPerNode>
__global__ void
notify_dispatch(const int* num_tokens_per_rank, int* moe_recv_counter_mapped, int num_ranks,
                const int* num_tokens_per_rdma_rank, int* moe_recv_rdma_counter_mapped,
                const int* num_tokens_per_expert, int* moe_recv_expert_counter_mapped, int num_experts,
                const bool* is_token_in_rank, int num_tokens, int num_worst_tokens, int num_channels, int expert_alignment,
                const int rdma_clean_offset, const int rdma_num_int_clean,
                const int nvl_clean_offset, const int nvl_num_int_clean,
                int* rdma_channel_prefix_matrix, int* recv_rdma_rank_prefix_sum,
                int* gbl_channel_prefix_matrix, int* recv_gbl_rank_prefix_sum,
                void* rdma_buffer_ptr,
                void** buffer_ptrs, int** barrier_signal_ptrs, int rank,
                typename Backend::Handle comm_handle, uint64_t timeout_cycles) {
    auto sm_id = static_cast<int>(blockIdx.x);
    auto thread_id = static_cast<int>(threadIdx.x), warp_id = thread_id / 32, lane_id = get_lane_id();
    auto num_threads = static_cast<int>(blockDim.x), num_warps = num_threads / 32;

    auto rdma_rank = rank / kNumRanksPerNode, nvl_rank = rank % kNumRanksPerNode;
    auto num_rdma_experts = num_experts / kNumRDMARanks, num_nvl_experts = num_rdma_experts / kNumRanksPerNode;

    if (sm_id == 0) {
        // Communication with others
        // Global barrier: the first warp does intra-node sync, the second warp does internode sync
        EP_DEVICE_ASSERT(num_warps > 1);
        EP_DEVICE_ASSERT(kNumRDMARanks <= num_threads);

        // waiting for all previous inflight wrs to complete,
        // in case of rewriting cleared rdma_buffer
        if constexpr (Backend::kind == BackendKind::Sailshmem) {
            if (thread_id == 32)
                Backend::quiet_all(comm_handle, thread_id, num_threads);
            __syncthreads();
            if (thread_id == 32)
                Backend::template rdma_sync<kLowLatencyMode>(comm_handle);
            barrier_block<kNumRanksPerNode, true>(barrier_signal_ptrs, nvl_rank, timeout_cycles);
        } else {
            Backend::quiet_all(comm_handle, thread_id, num_threads);
            __syncthreads();
            if (thread_id < 32)
                Backend::world_barrier(comm_handle);
            __syncthreads();
        }

        // Send numbers of tokens per rank/expert to RDMA ranks
        auto rdma_buffer_ptr_int = static_cast<int*>(rdma_buffer_ptr);
        auto rdma_recv_num_tokens_mixed = SymBuffer<int>(rdma_buffer_ptr, kNumRanksPerNode + num_rdma_experts + 1, kNumRDMARanks);

        // Clean up for later data dispatch
        EP_DEVICE_ASSERT(rdma_recv_num_tokens_mixed.total_bytes <= rdma_clean_offset * sizeof(int));
        #pragma unroll
        for (int i = thread_id; i < rdma_num_int_clean; i += num_threads)
            rdma_buffer_ptr_int[rdma_clean_offset + i] = 0;

        // Copy to send buffer
        #pragma unroll
        for (int i = thread_id; i < num_ranks; i += num_threads)
            rdma_recv_num_tokens_mixed.send_buffer(i / kNumRanksPerNode)[i % kNumRanksPerNode] = num_tokens_per_rank[i];
        #pragma unroll
        for (int i = thread_id; i < num_experts; i += num_threads)
            rdma_recv_num_tokens_mixed.send_buffer(i / num_rdma_experts)[kNumRanksPerNode + i % num_rdma_experts] = num_tokens_per_expert[i];
        if (thread_id < kNumRDMARanks)
            rdma_recv_num_tokens_mixed.send_buffer(thread_id)[kNumRanksPerNode + num_rdma_experts] = num_tokens_per_rdma_rank[thread_id];
        __syncthreads();

        // Issue send of per-rank/expert token counts to RDMA peers.
        if constexpr (Backend::kind == BackendKind::Sailshmem) {
            if (thread_id < kNumRDMARanks) {
                Backend::put_counts(comm_handle,
                                    rdma_recv_num_tokens_mixed.recv_buffer(rdma_rank),
                                    rdma_recv_num_tokens_mixed.send_buffer(thread_id),
                                    kNumRanksPerNode + num_rdma_experts + 1,
                                    translate_dst_rdma_rank<kLowLatencyMode, kNumRanksPerNode>(thread_id, nvl_rank),
                                    nvl_rank);
                Backend::quiet_all(comm_handle, thread_id, num_threads);
            }
            __syncthreads();
            if (thread_id == 0)
                Backend::template rdma_sync<kLowLatencyMode>(comm_handle);
            __syncthreads();
        } else {
            typename Backend::template Comm<kLowLatencyMode, kNumRanksPerNode, TeamKind::Rail> comm(comm_handle, 0, nvl_rank);
            for (int i = warp_id; i < kNumRDMARanks; i += num_warps) {
                if (i != rdma_rank)
                    comm.put_meta_warp(rdma_recv_num_tokens_mixed.recv_buffer(rdma_rank), rdma_recv_num_tokens_mixed.send_buffer(i),
                                       kNumRanksPerNode + num_rdma_experts + 1, i);
                else
                    UNROLLED_WARP_COPY(1, lane_id, kNumRanksPerNode + num_rdma_experts + 1,
                                       rdma_recv_num_tokens_mixed.recv_buffer(rdma_rank),
                                       rdma_recv_num_tokens_mixed.send_buffer(i),
                                       ld_volatile_global, st_na_global);
            }
            __syncthreads();
            Backend::quiet_all(comm_handle, thread_id, num_threads);
            __syncthreads();
            if (thread_id < 32)
                Backend::rail_barrier(comm_handle);
            __syncthreads();
        }

        // NVL buffers
        auto nvl_send_buffer = thread_id < kNumRanksPerNode ? buffer_ptrs[thread_id] : nullptr;
        auto nvl_recv_buffer = buffer_ptrs[nvl_rank];
        auto nvl_reduced_num_tokens_per_expert = Buffer<int>(nvl_recv_buffer, num_rdma_experts).advance_also(nvl_send_buffer);
        auto nvl_send_num_tokens_per_rank = AsymBuffer<int>(nvl_send_buffer, kNumRDMARanks, kNumRanksPerNode);
        auto nvl_send_num_tokens_per_expert = AsymBuffer<int>(nvl_send_buffer, num_nvl_experts, kNumRanksPerNode);
        auto nvl_recv_num_tokens_per_rank = AsymBuffer<int>(nvl_recv_buffer, kNumRDMARanks, kNumRanksPerNode);
        auto nvl_recv_num_tokens_per_expert = AsymBuffer<int>(nvl_recv_buffer, num_nvl_experts, kNumRanksPerNode);

        // Clean up for later data dispatch
        auto nvl_buffer_ptr_int = static_cast<int*>(buffer_ptrs[nvl_rank]);
        EP_DEVICE_ASSERT(nvl_reduced_num_tokens_per_expert.total_bytes + nvl_send_num_tokens_per_rank.total_bytes +
                         nvl_send_num_tokens_per_expert.total_bytes <= nvl_clean_offset * sizeof(int));
        #pragma unroll
        for (int i = thread_id; i < nvl_num_int_clean; i += num_threads)
            nvl_buffer_ptr_int[nvl_clean_offset + i] = 0;

        // Reduce number of tokens per expert into the NVL send buffer
        // TODO: may use NVSHMEM reduction
        EP_DEVICE_ASSERT(num_rdma_experts <= num_threads);
        if (thread_id < num_rdma_experts) {
            int sum = 0;
            #pragma unroll
            for (int i = 0; i < kNumRDMARanks; ++ i)
                sum += rdma_recv_num_tokens_mixed.recv_buffer(i)[kNumRanksPerNode + thread_id];
            nvl_reduced_num_tokens_per_expert[thread_id] = sum;
        }
        __syncthreads();

        // Reduce RDMA received tokens
        if (thread_id == 0) {
            int sum = 0;
            #pragma unroll
            for (int i = 0; i < kNumRDMARanks; ++ i) {
                sum += rdma_recv_num_tokens_mixed.recv_buffer(i)[kNumRanksPerNode + num_rdma_experts];
                recv_rdma_rank_prefix_sum[i] = sum;
            }
            if (num_worst_tokens == 0) {
                while (ld_volatile_global(moe_recv_rdma_counter_mapped) != -1);
                *moe_recv_rdma_counter_mapped = sum;
            }
        }

        // Send numbers of tokens per rank/expert to NVL ranks
        EP_DEVICE_ASSERT(kNumRanksPerNode <= num_threads);
        if (thread_id < kNumRanksPerNode) {
            #pragma unroll
            for (int i = 0; i < kNumRDMARanks; ++ i)
                nvl_send_num_tokens_per_rank.buffer(nvl_rank)[i] = rdma_recv_num_tokens_mixed.recv_buffer(i)[thread_id];
            #pragma unroll
            for (int i = 0; i < num_nvl_experts; ++ i)
                nvl_send_num_tokens_per_expert.buffer(nvl_rank)[i] = nvl_reduced_num_tokens_per_expert[thread_id * num_nvl_experts + i];
        }
        if constexpr (Backend::kind == BackendKind::Sailshmem) {
            barrier_block<kNumRanksPerNode>(barrier_signal_ptrs, nvl_rank, timeout_cycles);
        } else {
            if (thread_id < 32) Backend::world_barrier(comm_handle);
            __syncthreads();
        }

        // Reduce the number of tokens per rank/expert
        EP_DEVICE_ASSERT(num_nvl_experts <= num_threads);
        if (thread_id == 0) {
            int sum = 0;
            #pragma unroll
            for (int i = 0; i < num_ranks; ++ i) {
                int src_rdma_rank = i / kNumRanksPerNode, src_nvl_rank = i % kNumRanksPerNode;
                sum += nvl_recv_num_tokens_per_rank.buffer(src_nvl_rank)[src_rdma_rank];
                recv_gbl_rank_prefix_sum[i] = sum;
            }
            if (num_worst_tokens == 0) {
                while (ld_volatile_global(moe_recv_counter_mapped) != -1);
                *moe_recv_counter_mapped = sum;
            }
        }
        if (thread_id < num_nvl_experts) {
            int sum = 0;
            #pragma unroll
            for (int i = 0; i < kNumRanksPerNode; ++ i)
                sum += nvl_recv_num_tokens_per_expert.buffer(i)[thread_id];
            sum = (sum + expert_alignment - 1) / expert_alignment * expert_alignment;
            if (num_worst_tokens == 0) {
                while (ld_volatile_global(moe_recv_expert_counter_mapped + thread_id) != -1);
                moe_recv_expert_counter_mapped[thread_id] = sum;
            }
        }

        // Finally barrier
        if constexpr (Backend::kind == BackendKind::Sailshmem) {
            if (thread_id == 32)
                Backend::template rdma_sync<kLowLatencyMode>(comm_handle);
            barrier_block<kNumRanksPerNode>(barrier_signal_ptrs, nvl_rank, timeout_cycles);
        } else {
            if (thread_id < 32) Backend::world_barrier(comm_handle);
            __syncthreads();
        }
    } else {
        // Calculate meta data
        int dst_rdma_rank = sm_id - 1;
        for (int channel_id = warp_id; channel_id < num_channels; channel_id += num_warps) {
            int token_start_idx, token_end_idx;
            get_channel_task_range(num_tokens, num_channels, channel_id, token_start_idx, token_end_idx);

            // Iterate over tokens
            int total_count = 0, per_nvl_rank_count[kNumRanksPerNode] = {0};
            for (int64_t i = token_start_idx + lane_id; i < token_end_idx; i += 32) {
                TokenInRank<kNumRanksPerNode> token_in_rank_i;
                token_in_rank_i.set_val(reinterpret_cast<const void*>(is_token_in_rank + i * num_ranks + dst_rdma_rank * kNumRanksPerNode));
                auto is_token_in_rank_values = token_in_rank_i.get_bool_ptr();
                #pragma unroll
                for (int j = 0; j < kNumRanksPerNode; ++ j)
                    per_nvl_rank_count[j] += is_token_in_rank_values[j];
                total_count += (token_in_rank_i.hasVal());
            }

            // Warp reduce
            total_count = warp_reduce_sum(total_count);
            #pragma unroll
            for (int i = 0; i < kNumRanksPerNode; ++ i)
                per_nvl_rank_count[i] = warp_reduce_sum(per_nvl_rank_count[i]);

            // Write into channel matrix
            if (lane_id == 0) {
                #pragma unroll
                for (int i = 0; i < kNumRanksPerNode; ++ i)
                    gbl_channel_prefix_matrix[(dst_rdma_rank * kNumRanksPerNode + i) * num_channels + channel_id] = per_nvl_rank_count[i];
                rdma_channel_prefix_matrix[dst_rdma_rank * num_channels + channel_id] = total_count;
            }
        }

        // Calculate prefix sum
        __syncthreads();
        if (thread_id == 0) {
            auto prefix_row = rdma_channel_prefix_matrix + dst_rdma_rank * num_channels;
            #pragma unroll
            for (int i = 1; i < num_channels; ++ i)
                prefix_row[i] += prefix_row[i - 1];
        }

        EP_DEVICE_ASSERT(kNumRanksPerNode <= 32);
        if (thread_id < kNumRanksPerNode) {
            auto prefix_row = gbl_channel_prefix_matrix + (dst_rdma_rank * kNumRanksPerNode + thread_id) * num_channels;
            #pragma unroll
            for (int i = 1; i < num_channels; ++ i)
                prefix_row[i] += prefix_row[i - 1];
        }
    }
}

template <typename Backend, bool kLowLatencyMode, int kNumRanksPerNode>
__global__ void cached_notify(const int rdma_clean_offset, const int rdma_num_int_clean,
                              const int nvl_clean_offset, const int nvl_num_int_clean,
                              int* combined_rdma_head, int num_combined_tokens, int num_channels,
                              const int* rdma_channel_prefix_matrix, const int* rdma_rank_prefix_sum, int* combined_nvl_head,
                              void* rdma_buffer_ptr,
                              void** buffer_ptrs, int** barrier_signal_ptrs, int rank, int num_ranks,
                              bool is_cached_dispatch, typename Backend::Handle comm_handle, uint64_t timeout_cycles) {
    auto sm_id = static_cast<int>(blockIdx.x);
    auto thread_id = static_cast<int>(threadIdx.x);
    auto num_threads = static_cast<int>(blockDim.x);
    auto num_warps = num_threads / 32;
    auto warp_id = thread_id / 32;
    auto lane_id = get_lane_id();

    auto nvl_rank = rank % kNumRanksPerNode;
    auto num_rdma_ranks = num_ranks / kNumRanksPerNode;
    auto rdma_rank = rank / kNumRanksPerNode;

    // Using SM 0 to clean the RDMA/NVL buffer.
    if (sm_id == 0) {
        if constexpr (Backend::kind == BackendKind::Sailshmem) {
            if (thread_id == 32)
                Backend::quiet_all(comm_handle, thread_id, num_threads);
            __syncthreads();
            // Barrier for RDMA
            if (thread_id == 32)
                Backend::template rdma_sync<kLowLatencyMode>(comm_handle);
            // Barrier for NVL
            barrier_block<kNumRanksPerNode, true>(barrier_signal_ptrs, nvl_rank, timeout_cycles);
        } else {
            Backend::quiet_all(comm_handle, thread_id, num_threads);
            __syncthreads();
            if (thread_id < 32) Backend::world_barrier(comm_handle);
            __syncthreads();
        }

        // Clean RDMA buffer
        auto rdma_buffer_ptr_int = static_cast<int*>(rdma_buffer_ptr);
        #pragma unroll
        for (int i = thread_id; i < rdma_num_int_clean; i += num_threads)
            rdma_buffer_ptr_int[rdma_clean_offset + i] = 0;

        // Clean NVL buffer
        auto nvl_buffer_ptr_int = static_cast<int*>(buffer_ptrs[nvl_rank]);
        #pragma unroll
        for (int i = thread_id; i < nvl_num_int_clean; i += num_threads)
            nvl_buffer_ptr_int[nvl_clean_offset + i] = 0;
        __syncthreads();

        // Barrier again
        if constexpr (Backend::kind == BackendKind::Sailshmem) {
            if (thread_id == 32)
                Backend::template rdma_sync<kLowLatencyMode>(comm_handle);
            barrier_block<kNumRanksPerNode>(barrier_signal_ptrs, nvl_rank, timeout_cycles);
        } else {
            if (thread_id < 32) Backend::world_barrier(comm_handle);
            __syncthreads();
        }
    } else if (sm_id == 1) {
        if (is_cached_dispatch)
            return;

        EP_DEVICE_ASSERT(num_warps >= num_channels);
        EP_DEVICE_ASSERT(num_rdma_ranks <= 32);

        // Iterate in reverse order
        if (lane_id < num_rdma_ranks and warp_id < num_channels) {
            int token_start_idx, token_end_idx;
            get_channel_task_range(num_combined_tokens, num_channels, warp_id, token_start_idx, token_end_idx);

            // NOTES: `1 << 25` is a heuristic large number
            int last_head = 1 << 25;
            for (int token_idx = token_end_idx - 1; token_idx >= token_start_idx; -- token_idx) {
                auto current_head = __ldg(combined_rdma_head + token_idx * num_rdma_ranks + lane_id);
                if (current_head < 0) {
                    combined_rdma_head[token_idx * num_rdma_ranks + lane_id] = -last_head - 1;
                } else {
                    last_head = current_head;
                }
            }
        }
    } else {
        if (is_cached_dispatch)
            return;

        EP_DEVICE_ASSERT(num_warps >= num_channels);
        EP_DEVICE_ASSERT(rdma_channel_prefix_matrix != nullptr and rdma_rank_prefix_sum != nullptr);
        EP_DEVICE_ASSERT(kNumRanksPerNode <= 32);

        if (lane_id < kNumRanksPerNode and warp_id < num_channels) {
            for (int dst_rdma_rank = sm_id - 2; dst_rdma_rank < num_rdma_ranks; dst_rdma_rank += num_channels * 2 - 2) {
                // Iterate in reverse order
                int token_start_idx = warp_id == 0 ? 0 : rdma_channel_prefix_matrix[dst_rdma_rank * num_channels + warp_id - 1];
                int token_end_idx = rdma_channel_prefix_matrix[dst_rdma_rank * num_channels + warp_id];
                int shift = dst_rdma_rank == 0 ? 0 : rdma_rank_prefix_sum[dst_rdma_rank - 1];
                token_start_idx += shift, token_end_idx += shift;

                // NOTES: `1 << 25` is a heuristic large number
                int last_head = 1 << 25;
                #pragma unroll
                for (int token_idx = token_end_idx - 1; token_idx >= token_start_idx; -- token_idx)  {
                    auto current_head = __ldg(combined_nvl_head + token_idx * kNumRanksPerNode + lane_id);
                    if (current_head < 0) {
                        combined_nvl_head[token_idx * kNumRanksPerNode + lane_id] = -last_head - 1;
                    } else {
                        last_head = current_head;
                    }
                }
            }
        }
    }
}

} // namespace internode
} // namespace legacy
} // namespace deep_ep
