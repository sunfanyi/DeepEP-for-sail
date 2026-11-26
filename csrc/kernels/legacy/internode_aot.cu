#include <deep_ep/legacy/common/configs.cuh>
#include <deep_ep/legacy/common/buffer.cuh>
#include "launch.cuh"
#include <deep_ep/legacy/common/internode_utils.cuh>
#include <deep_ep/legacy/common/internode_meta.cuh>
#include <deep_ep/legacy/common/utils.cuh>

#include <deep_ep/legacy/impls/internode_layout.cuh>
#include <deep_ep/legacy/impls/internode_notify.cuh>
#include <deep_ep/legacy/impls/internode_dispatch.cuh>
#include <deep_ep/legacy/impls/internode_combine.cuh>
#include "backend.cuh"

namespace deep_ep {

#ifndef DEEPEP_LEGACY_BACKEND_GIN
namespace sailshmem {

extern nvshmem_team_t cpu_rdma_team;

}
#endif

namespace legacy {

namespace internode {

// Device-side handle for the compiled backend (see backend_traits.cuh). The
// normal path needs the sailSHMEM RDMA sub-team for its cross-node barriers
// (`rdma_sync`), so it cannot use the team-less `active_backend_handle()`.
#ifdef DEEPEP_LEGACY_BACKEND_GIN
#define ACTIVE_BACKEND_HANDLE() (ActiveBackend::Handle{legacy_backend_state().pccl_dev_comm, legacy_backend_state().pccl_window})
#else
#define ACTIVE_BACKEND_HANDLE() (ActiveBackend::Handle{sailshmem::cpu_rdma_team})
#endif

// get_source_meta_bytes: declared in api.cuh and link-used by buffer.hpp / config.hpp.
// Those headers must NOT include internode_meta.cuh, so a single strong AOT symbol is the
// cleanest answer.
int get_source_meta_bytes() {
    return static_cast<int>(sizeof(SourceMeta));
}

void get_dispatch_layout_aot(const int64_t* topk_idx,
                             int* num_tokens_per_rank, int* num_tokens_per_rdma_rank,
                             int* num_tokens_per_expert, bool* is_token_in_rank,
                             int num_tokens, int num_topk, int num_ranks, int num_experts, int num_local_ranks,
                             hggcStream_t stream) {
#define GET_DISPATCH_LAYOUT_LAUNCH_CASE(ranks) { \
    LAUNCH_KERNEL(&cfg, (get_dispatch_layout<kNumThreads, kNumExpertsPerSM, kNumRanksPerSM, ranks>), \
        topk_idx, num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert, is_token_in_rank, \
        num_tokens, num_topk, num_ranks, num_experts); } \
    break

    constexpr int kNumThreads = 256, kNumExpertsPerSM = 32, kNumRanksPerSM = 16;
    int num_sms = ((num_experts + kNumExpertsPerSM - 1) / kNumExpertsPerSM) + (num_ranks + kNumRanksPerSM - 1) / kNumRanksPerSM;
    // NOTES: mirrors the kernel's own invariant (see `internode_layout.cuh`): an SM's rank
    // block must not straddle a node boundary. The second term is what admits the
    // intranode-only 32/64 rank counts, which the first one alone rejects.
    EP_HOST_ASSERT(kNumExpertsPerSM % num_local_ranks == 0 or num_local_ranks % kNumRanksPerSM == 0);

    SETUP_LAUNCH_CONFIG(num_sms, kNumThreads, stream);
    // NOTES: this helper is shared with the intranode path, which runs up to 64 local
    // ranks, so it needs the extended rank set (see `SWITCH_RANKS_EXT` in launch.cuh).
    SWITCH_RANKS_EXT(GET_DISPATCH_LAYOUT_LAUNCH_CASE, num_local_ranks);
}

void notify_dispatch_aot(const int* num_tokens_per_rank, int* moe_recv_counter_mapped, int num_ranks,
                         const int* num_tokens_per_rdma_rank, int* moe_recv_rdma_counter_mapped,
                         const int* num_tokens_per_expert, int* moe_recv_expert_counter_mapped, int num_experts,
                         const bool* is_token_in_rank, int num_tokens, int num_worst_tokens, int num_channels,
                         int hidden_int4, int num_scales, int num_topk, int expert_alignment,
                         int* rdma_channel_prefix_matrix, int* recv_rdma_rank_prefix_sum,
                         int* gbl_channel_prefix_matrix, int* recv_gbl_rank_prefix_sum,
                         void* rdma_buffer_ptr, int num_max_rdma_chunked_recv_tokens,
                         void** buffer_ptrs, int num_max_nvl_chunked_recv_tokens,
                         int** barrier_signal_ptrs, int rank,
                         hggcStream_t stream, int64_t num_rdma_bytes, int64_t num_nvl_bytes,
                         bool low_latency_mode, int num_local_ranks, uint64_t timeout_cycles) {
#define NOTIFY_DISPATCH_LAUNCH_IMPL(BK, HANDLE, num_rdma_ranks, num_local_ranks) { \
    auto notify_dispatch_func = low_latency_mode ? \
        notify_dispatch<BK, true, num_rdma_ranks, num_local_ranks> : \
        notify_dispatch<BK, false, num_rdma_ranks, num_local_ranks>; \
    LAUNCH_KERNEL(&cfg, notify_dispatch_func, \
                  num_tokens_per_rank, moe_recv_counter_mapped, num_ranks, \
                  num_tokens_per_rdma_rank, moe_recv_rdma_counter_mapped, \
                  num_tokens_per_expert, moe_recv_expert_counter_mapped, num_experts, \
                  is_token_in_rank, num_tokens, num_worst_tokens, num_channels, expert_alignment, \
                  rdma_clean_meta.first, rdma_clean_meta.second, \
                  nvl_clean_meta.first, nvl_clean_meta.second, \
                  rdma_channel_prefix_matrix, recv_rdma_rank_prefix_sum, \
                  gbl_channel_prefix_matrix, recv_gbl_rank_prefix_sum, \
                  rdma_buffer_ptr, \
                  buffer_ptrs, barrier_signal_ptrs, rank, \
                  (HANDLE), timeout_cycles); }
#define NOTIFY_DISPATCH_LAUNCH_CASE(num_rdma_ranks, num_local_ranks) { \
    NOTIFY_DISPATCH_LAUNCH_IMPL(ActiveBackend, ACTIVE_BACKEND_HANDLE(), num_rdma_ranks, num_local_ranks) \
    } break
#define NOTIFY_DISPATCH_LOCAL_RANKS_LAUNCH_CASE(dnum_local_ranks) SWITCH_RDMA_RANKS_WITH_LOCAL_RANKS(dnum_local_ranks, NOTIFY_DISPATCH_LAUNCH_CASE); break

    constexpr int kNumThreads = 512;
    const auto num_rdma_ranks = num_ranks / num_local_ranks;

    // Get clean meta
    auto rdma_clean_meta = get_rdma_clean_meta(hidden_int4, num_scales, num_topk, num_topk, num_rdma_ranks, num_max_rdma_chunked_recv_tokens, num_channels, num_local_ranks);
    auto nvl_clean_meta = get_nvl_clean_meta(hidden_int4, num_scales, num_topk, num_topk, num_rdma_ranks, num_local_ranks, num_max_nvl_chunked_recv_tokens, num_channels);
    EP_HOST_ASSERT((rdma_clean_meta.first + rdma_clean_meta.second) * sizeof(int) <= num_rdma_bytes);
    EP_HOST_ASSERT((nvl_clean_meta.first + nvl_clean_meta.second) * sizeof(int) <= num_nvl_bytes);
    EP_HOST_ASSERT(num_rdma_bytes < std::numeric_limits<int>::max());
    EP_HOST_ASSERT(num_nvl_bytes < std::numeric_limits<int>::max());

    // Launch kernel
    SETUP_LAUNCH_CONFIG(1 + num_rdma_ranks, kNumThreads, stream);
    SWITCH_RDMA_AND_LOCAL_RANKS(NOTIFY_DISPATCH_LAUNCH_CASE);
#undef NOTIFY_DISPATCH_LAUNCH_CASE
}

void cached_notify_aot(int hidden_int4, int num_scales, int num_topk_idx, int num_topk_weights,
                       int num_ranks, int num_channels, int num_combined_tokens, int* combined_rdma_head,
                       const int* rdma_channel_prefix_matrix, const int* rdma_rank_prefix_sum, int* combined_nvl_head,
                       void* rdma_buffer_ptr, int num_max_rdma_chunked_recv_tokens,
                       void** buffer_ptrs, int num_max_nvl_chunked_recv_tokens,
                       int** barrier_signal_ptrs, int rank, hggcStream_t stream,
                       int64_t num_rdma_bytes, int64_t num_nvl_bytes,
                       bool is_cached_dispatch, bool low_latency_mode, int num_local_ranks, uint64_t timeout_cycles) {
#define CACHED_NOTIFY_LAUNCH_IMPL(BK, HANDLE, num_local_ranks) { \
    auto cached_notify_func = low_latency_mode ? \
        cached_notify<BK, true, num_local_ranks> : \
        cached_notify<BK, false, num_local_ranks>; \
    LAUNCH_KERNEL(&cfg, (cached_notify_func), \
                  rdma_clean_meta.first, rdma_clean_meta.second, \
                  nvl_clean_meta.first, nvl_clean_meta.second, \
                  combined_rdma_head, num_combined_tokens, num_channels, \
                  rdma_channel_prefix_matrix, rdma_rank_prefix_sum, combined_nvl_head, \
                  rdma_buffer_ptr, \
                  buffer_ptrs, barrier_signal_ptrs, rank, num_ranks, \
                  is_cached_dispatch, (HANDLE), timeout_cycles); }
#define CACHED_NOTIFY_LAUNCH_CASE(num_local_ranks) { \
    CACHED_NOTIFY_LAUNCH_IMPL(ActiveBackend, ACTIVE_BACKEND_HANDLE(), num_local_ranks) \
    } \
    break

    const int num_threads = std::max(128, 32 * num_channels);
    const auto num_rdma_ranks = num_ranks / num_local_ranks;

    // Get clean meta
    auto rdma_clean_meta = get_rdma_clean_meta(hidden_int4, num_scales, num_topk_idx, num_topk_weights, num_rdma_ranks, num_max_rdma_chunked_recv_tokens, num_channels, num_local_ranks);
    auto nvl_clean_meta = get_nvl_clean_meta(hidden_int4, num_scales, num_topk_idx, num_topk_weights, num_rdma_ranks, num_local_ranks, num_max_nvl_chunked_recv_tokens, num_channels);
    EP_HOST_ASSERT((rdma_clean_meta.first + rdma_clean_meta.second) * sizeof(int) <= num_rdma_bytes);
    EP_HOST_ASSERT((nvl_clean_meta.first + nvl_clean_meta.second) * sizeof(int) <= num_nvl_bytes);
    EP_HOST_ASSERT(num_rdma_bytes < std::numeric_limits<int>::max());
    EP_HOST_ASSERT(num_nvl_bytes < std::numeric_limits<int>::max());
    EP_HOST_ASSERT(num_channels * 2 > 3);

    // Launch kernel
    SETUP_LAUNCH_CONFIG(num_channels * 2, num_threads, stream);
    SWITCH_RANKS(CACHED_NOTIFY_LAUNCH_CASE, num_local_ranks);
}

#if !defined(DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE)
void dispatch_aot(void* recv_x, void* recv_x_scales, int64_t* recv_topk_idx, float* recv_topk_weights, void* recv_src_meta,
              const void* x, const void* x_scales, const int64_t* topk_idx, const float* topk_weights,
              int* send_rdma_head, int* send_nvl_head,
              int* recv_rdma_channel_prefix_matrix, int* recv_gbl_channel_prefix_matrix,
              const int* rdma_channel_prefix_matrix, const int* recv_rdma_rank_prefix_sum,
              const int* gbl_channel_prefix_matrix, const int* recv_gbl_rank_prefix_sum,
              const bool* is_token_in_rank,
              int num_tokens, int num_worst_tokens, int hidden_int4, int num_scales, int num_topk, int num_experts,
              int scale_token_stride, int scale_hidden_stride,
              void* rdma_buffer_ptr, int num_max_rdma_chunked_send_tokens, int num_max_rdma_chunked_recv_tokens,
              void** buffer_ptrs, int num_max_nvl_chunked_send_tokens, int num_max_nvl_chunked_recv_tokens,
              int rank, int num_ranks, bool is_cached_dispatch,
              hggcStream_t stream, int num_channels, bool low_latency_mode, int num_local_ranks, uint64_t timeout_cycles, uint8_t scale_layout, int recv_scale_token_stride, int recv_scale_hidden_stride) {
    auto& env = getKernelEnvCache();
    if (!env.disable_hgtx) {
        std::string profiler_name = "[deepep]t:" + std::to_string(num_tokens) + " k:" + std::to_string(num_topk) + \
        " e:" + std::to_string(num_experts) + " r:" + std::to_string(rank) + " w:" + std::to_string(num_ranks) + \
        " q:" + std::to_string(num_scales) + " g:" + std::to_string(num_worst_tokens) + " h:" + std::to_string(hidden_int4) + \
        " rs:" + std::to_string(num_max_rdma_chunked_send_tokens) + " rc:" + std::to_string(num_max_rdma_chunked_recv_tokens) + \
        " ns:" + std::to_string(num_max_nvl_chunked_send_tokens) + " nc:" + std::to_string(num_max_nvl_chunked_recv_tokens);
        hgtxRangePushA(profiler_name.c_str());
    }
    constexpr int kNumDispatchRDMASenderWarps = 7;

    // Make sure never OOB
    EP_HOST_ASSERT(static_cast<int64_t>(num_scales) * scale_hidden_stride < std::numeric_limits<int>::max());
#define DISPATCH_LAUNCH_INTERNAL(BK, HANDLE, num_rdma_ranks, num_local_ranks, scale_type) \
{ \
    auto dispatch_func = low_latency_mode ?  \
    (is_cached_dispatch ? \
    dispatch<BK, true, num_rdma_ranks, true, kNumDispatchRDMASenderWarps, num_local_ranks, scale_type> : \
    dispatch<BK, true, num_rdma_ranks, false, kNumDispatchRDMASenderWarps, num_local_ranks, scale_type>) : \
    (is_cached_dispatch ? \
    dispatch<BK, false, num_rdma_ranks, true, kNumDispatchRDMASenderWarps, num_local_ranks, scale_type> : \
    dispatch<BK, false, num_rdma_ranks, false, kNumDispatchRDMASenderWarps, num_local_ranks, scale_type>); \
    LAUNCH_KERNEL(&cfg, dispatch_func, \
                    reinterpret_cast<int4*>(recv_x), recv_x_scales, recv_topk_idx, recv_topk_weights, reinterpret_cast<SourceMeta*>(recv_src_meta), \
                    reinterpret_cast<const int4*>(x), x_scales, topk_idx, topk_weights, \
                    send_rdma_head, send_nvl_head, \
                    recv_rdma_channel_prefix_matrix, recv_gbl_channel_prefix_matrix, \
                    rdma_channel_prefix_matrix, recv_rdma_rank_prefix_sum, \
                    gbl_channel_prefix_matrix, recv_gbl_rank_prefix_sum, \
                    is_token_in_rank, \
                    num_tokens, num_worst_tokens, hidden_int4, num_scales, num_topk, num_experts, \
                    scale_token_stride, scale_hidden_stride, \
                    rdma_buffer_ptr, num_max_rdma_chunked_send_tokens, num_max_rdma_chunked_recv_tokens, \
                    buffer_ptrs, num_max_nvl_chunked_send_tokens, num_max_nvl_chunked_recv_tokens, \
                    rank, num_ranks, timeout_cycles, recv_scale_token_stride, recv_scale_hidden_stride, (HANDLE));  \
}

#define DISPATCH_LAUNCH_ONE(BK, HANDLE, num_rdma_ranks, num_local_ranks) \
    if(scale_layout == MXFP4_COL_MAJOR_LAYOUT) { \
        DISPATCH_LAUNCH_INTERNAL(BK, HANDLE, num_rdma_ranks, num_local_ranks, uint16_t) \
    } else { \
        DISPATCH_LAUNCH_INTERNAL(BK, HANDLE, num_rdma_ranks, num_local_ranks, float) \
    }
#define DISPATCH_LAUNCH_CASE(num_rdma_ranks, num_local_ranks) \
    { \
        DISPATCH_LAUNCH_ONE(ActiveBackend, ACTIVE_BACKEND_HANDLE(), num_rdma_ranks, num_local_ranks) \
    } \
    break

    const auto num_rdma_ranks = num_ranks / num_local_ranks;

    EP_HOST_ASSERT((topk_idx == nullptr)  == (topk_weights == nullptr));
    EP_HOST_ASSERT((recv_topk_idx == nullptr) == (recv_topk_weights == nullptr));

    SETUP_LAUNCH_CONFIG(num_channels * 2, (kNumDispatchRDMASenderWarps + 1 + num_local_ranks) * 32, stream);
    SWITCH_RDMA_AND_LOCAL_RANKS(DISPATCH_LAUNCH_CASE);
#undef DISPATCH_LAUNCH_CASE
    if (!env.disable_hgtx) {
        hgtxRangePop();
    }
}

void combine_aot(hggcDataType_t type,
             void* combined_x, float* combined_topk_weights,
             const bool* is_combined_token_in_rank,
             const void* x, const float* topk_weights,
             const void* bias_0, const void* bias_1,
             const int* combined_rdma_head, const int* combined_nvl_head,
             const void* src_meta, const int* rdma_channel_prefix_matrix, const int* rdma_rank_prefix_sum, const int* gbl_channel_prefix_matrix,
             const int* gbl_rank_prefix_sum, int num_tokens, int num_combined_tokens, int hidden, int num_topk,
             void* rdma_buffer_ptr, int num_max_rdma_chunked_send_tokens, int num_max_rdma_chunked_recv_tokens,
             void** buffer_ptrs, int num_max_nvl_chunked_send_tokens, int num_max_nvl_chunked_recv_tokens,
             int rank, int num_ranks, hggcStream_t stream, int num_channels, bool low_latency_mode, int num_local_ranks, uint64_t timeout_cycles) {
    auto& env = getKernelEnvCache();
    if (!env.disable_hgtx) {
        std::string profiler_name = "[deepep]t:" + std::to_string(num_tokens) + " k:" + std::to_string(num_topk) + \
        " r:" + std::to_string(rank) + " w:" + std::to_string(num_ranks) + " rs:" + std::to_string(num_max_rdma_chunked_send_tokens) + \
        " rc:" + std::to_string(num_max_rdma_chunked_recv_tokens) + " ns:" + std::to_string(num_max_nvl_chunked_send_tokens) + \
        " nc:" + std::to_string(num_max_nvl_chunked_recv_tokens);
        hgtxRangePushA(profiler_name.c_str());
    }

    constexpr int kNumCombineForwarderWarps = 22;

#define COMBINE_LAUNCH_IMPL(BK, HANDLE, num_rdma_ranks, num_local_ranks, use_aiu) { \
    auto combine_func = low_latency_mode ? \
        combine<BK, true, num_rdma_ranks, ppu_bfloat16, kNumCombineForwarderWarps, num_local_ranks, use_aiu> : \
        combine<BK, false, num_rdma_ranks, ppu_bfloat16, kNumCombineForwarderWarps, num_local_ranks, use_aiu>; \
    LAUNCH_KERNEL(&cfg, combine_func, \
                  reinterpret_cast<int4*>(combined_x), combined_topk_weights, is_combined_token_in_rank, \
                  reinterpret_cast<const int4*>(x), topk_weights, \
                  reinterpret_cast<const int4*>(bias_0), reinterpret_cast<const int4*>(bias_1), \
                  combined_rdma_head, combined_nvl_head, \
                  reinterpret_cast<const SourceMeta*>(src_meta), rdma_channel_prefix_matrix, rdma_rank_prefix_sum, gbl_channel_prefix_matrix, \
                  gbl_rank_prefix_sum, num_tokens, num_combined_tokens, hidden, num_topk, \
                  rdma_buffer_ptr, num_max_rdma_chunked_send_tokens, num_max_rdma_chunked_recv_tokens, \
                  buffer_ptrs, num_max_nvl_chunked_send_tokens, num_max_nvl_chunked_recv_tokens, \
                  rank, num_ranks, timeout_cycles, (HANDLE)); }
#define COMBINE_LAUNCH_CASE(num_rdma_ranks, num_local_ranks) { \
    if (use_aiu) { \
        COMBINE_LAUNCH_IMPL(ActiveBackend, ACTIVE_BACKEND_HANDLE(), num_rdma_ranks, num_local_ranks, true) \
    } else { \
        COMBINE_LAUNCH_IMPL(ActiveBackend, ACTIVE_BACKEND_HANDLE(), num_rdma_ranks, num_local_ranks, false) \
    } \
    } break

    const bool use_aiu = isAiuSupportedComputeCapability() && hidden % 256 == 0;
    int num_rdma_ranks = num_ranks / num_local_ranks;
    auto num_warps_per_forwarder = std::max(kNumCombineForwarderWarps / num_rdma_ranks, 1);
    int num_forwarder_warps = num_rdma_ranks * num_warps_per_forwarder;
    EP_HOST_ASSERT(num_rdma_ranks <= kNumCombineForwarderWarps);
    EP_HOST_ASSERT(num_forwarder_warps > num_local_ranks and num_forwarder_warps % num_rdma_ranks == 0);
    EP_HOST_ASSERT(num_max_nvl_chunked_recv_tokens % num_rdma_ranks == 0);
    EP_HOST_ASSERT(num_max_nvl_chunked_recv_tokens / num_rdma_ranks > std::max(num_max_rdma_chunked_send_tokens, num_max_nvl_chunked_send_tokens));
    EP_HOST_ASSERT(num_max_nvl_chunked_recv_tokens / num_rdma_ranks - num_warps_per_forwarder >= num_max_nvl_chunked_send_tokens);
    EP_HOST_ASSERT(num_max_rdma_chunked_send_tokens >= num_warps_per_forwarder);
    EP_HOST_ASSERT(type == HGGC_R_16BF);

    SETUP_LAUNCH_CONFIG(num_channels * 2, (num_forwarder_warps + 1) * 32, stream);
    SWITCH_RDMA_AND_LOCAL_RANKS(COMBINE_LAUNCH_CASE);
#undef COMBINE_LAUNCH_CASE
    if (!env.disable_hgtx) {
        hgtxRangePop();
    }
}
#endif // !DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE

} // namespace internode

#ifdef DEEPEP_LEGACY_BACKEND_GIN
// Global GIN handle singleton (declared in backend.cuh). Defined here so it links
// into the same .so as the AOT launchers that read it.
LegacyBackendState& legacy_backend_state() {
    static LegacyBackendState state;
    return state;
}
#endif

} // namespace legacy

} // namespace deep_ep
