// Thin AOT compilation unit for intranode legacy kernels.
// Only contains host launcher functions that use SWITCH macros to instantiate
// the kernel templates defined in the corresponding .cuh headers.
// This file is compiled by HGCC at build time (not used by JIT).

#include <deep_ep/legacy/common/configs.cuh>
#include "launch.cuh"

// Include all intranode kernel definitions (pure device code)
#include <deep_ep/legacy/impls/intranode_barrier.cuh>
#include <deep_ep/legacy/impls/intranode_notify.cuh>
#include <deep_ep/legacy/impls/intranode_dispatch.cuh>
#include <deep_ep/legacy/impls/intranode_combine.cuh>
#include "backend.cuh"

namespace deep_ep::legacy::intranode {

// ============================================================================
// AOT host launchers (compiled only when DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE is NOT defined)
// ============================================================================

void barrier_aot(int** barrier_signal_ptrs, int rank, int num_ranks, hggcStream_t stream, uint64_t timeout_cycles) {
#define BARRIER_LAUNCH_CASE(ranks) \
    LAUNCH_KERNEL(&cfg, barrier<ranks>, barrier_signal_ptrs, rank, timeout_cycles); \
    break

    // `barrier_block` maps rank -> thread, so the block must cover every rank
    // (rounded up to a whole warp, since the wait uses `__all_sync`).
    const int num_threads = std::max(32, ((num_ranks + 31) / 32) * 32);
    SETUP_LAUNCH_CONFIG(1, num_threads, stream);
    SWITCH_RANKS_EXT(BARRIER_LAUNCH_CASE, num_ranks);
#undef BARRIER_LAUNCH_CASE
}

void notify_dispatch_aot(const int* num_tokens_per_rank, int* moe_recv_counter_mapped, int num_ranks,
                     const int* num_tokens_per_expert, int* moe_recv_expert_counter_mapped, int num_experts,
                     int num_tokens, const bool* is_token_in_rank, int* channel_prefix_matrix,
                     int* rank_prefix_matrix_copy, int num_memset_int, int expert_alignment,
                     void** buffer_ptrs, int** barrier_signal_ptrs, int rank,
                     hggcStream_t stream, int num_channels, uint64_t timeout_cycles) {
#define NOTIFY_DISPATCH_LAUNCH_CASE(ranks) \
    LAUNCH_KERNEL(&cfg, notify_dispatch<ranks>, \
        num_tokens_per_rank, moe_recv_counter_mapped, \
        num_tokens_per_expert, moe_recv_expert_counter_mapped, num_experts, \
        num_tokens, num_channels, is_token_in_rank, channel_prefix_matrix, \
        rank_prefix_matrix_copy, num_memset_int, expert_alignment, \
        buffer_ptrs, barrier_signal_ptrs, rank, timeout_cycles); \
    break

    constexpr int kNumThreads = 128;
    EP_HOST_ASSERT(num_experts % num_ranks == 0);
    EP_HOST_ASSERT(num_experts / num_ranks <= kNumThreads and num_ranks <= kNumThreads);

    SETUP_LAUNCH_CONFIG(1 + num_ranks, kNumThreads, stream);
    SWITCH_RANKS_EXT(NOTIFY_DISPATCH_LAUNCH_CASE, num_ranks);
#undef NOTIFY_DISPATCH_LAUNCH_CASE
}

void cached_notify_dispatch_aot(const int* rank_prefix_matrix, int num_memset_int,
                            void** buffer_ptrs, int** barrier_signal_ptrs,
                            int rank, int num_ranks, hggcStream_t stream, uint64_t timeout_cycles) {
#define CACHED_NOTIFY_DISPATCH_LAUNCH_CASE(ranks) \
    LAUNCH_KERNEL(&cfg, cached_notify_dispatch<ranks>, \
        rank_prefix_matrix, num_memset_int, buffer_ptrs, barrier_signal_ptrs, rank, timeout_cycles); \
    break

    SETUP_LAUNCH_CONFIG(1, 128, stream);
    SWITCH_RANKS_EXT(CACHED_NOTIFY_DISPATCH_LAUNCH_CASE, num_ranks);
#undef CACHED_NOTIFY_DISPATCH_LAUNCH_CASE
}

void cached_notify_combine_aot(void** buffer_ptrs, int* send_head, int num_channels,
                           int num_recv_tokens, int num_memset_int,
                           int** barrier_signal_ptrs, int rank, int num_ranks,
                           hggcStream_t stream, uint64_t timeout_cycles) {
#define CACHED_NOTIFY_COMBINE(ranks) \
    LAUNCH_KERNEL(&cfg, cached_notify_combine<ranks>, \
        buffer_ptrs, send_head, num_channels, num_recv_tokens, num_memset_int, barrier_signal_ptrs, rank, timeout_cycles); \
    break

    // One warp per rank, but never past the 1024-thread block limit: beyond 32
    // ranks the kernel loops a warp over several ranks instead.
    const int num_threads = std::min(1024, std::max(128, 32 * num_ranks));
    EP_HOST_ASSERT(num_threads <= 1024);
    EP_HOST_ASSERT(1 + num_channels <= num_channels * 2);
    SETUP_LAUNCH_CONFIG(1 + num_channels, num_threads, stream);
    SWITCH_RANKS_EXT(CACHED_NOTIFY_COMBINE, num_ranks);
#undef CACHED_NOTIFY_COMBINE
}

#if !defined(DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE)

void dispatch_aot(void* recv_x, void* recv_x_scales, int* recv_src_idx, int64_t* recv_topk_idx, float* recv_topk_weights, int* recv_channel_offset,
              int* send_head, const void* x, const void* x_scales, const int64_t* topk_idx, const float* topk_weights,
              const bool* is_token_in_rank, const int* channel_prefix_matrix,
              int num_tokens, int num_worst_tokens, int hidden_int4, int num_topk, int num_experts, int num_scales,
              int scale_token_stride, int scale_hidden_stride,
              void** buffer_ptrs, int rank, int num_ranks,
              hggcStream_t stream, int num_sms, int num_max_send_tokens, int num_recv_buffer_tokens, uint64_t timeout_cycles,
              uint8_t scale_layout, int recv_scale_token_stride, int recv_scale_hidden_stride) {
    auto& env = getKernelEnvCache();
    if (!env.disable_hgtx) {
        std::string profiler_name = "[deepep]t:" + std::to_string(num_tokens) + " k:" + std::to_string(num_topk) + \
        " e:" + std::to_string(num_experts) + " r:" + std::to_string(rank) + " w:" + std::to_string(num_ranks) + \
        " q:" + std::to_string(num_scales) + " g:" + std::to_string(num_worst_tokens) + " h:" + std::to_string(hidden_int4) + \
        " s:" + std::to_string(num_max_send_tokens) + " c:" + std::to_string(num_recv_buffer_tokens);
        hgtxRangePushA(profiler_name.c_str());
    }
    // Dispatch warp count scales with rank fan-out (mirrors intranode_jit_host.cpp): >=16 ranks
    // use 1024 threads (32 warps). This runtime value feeds the launch block dim; each
    // SWITCH_RANKS case below recomputes it at compile time from its own `ranks`, so the block
    // dim and the kernel's template kNumThreads always agree for the selected rank count.
    const int kNumThreads = (num_ranks >= 16) ? 1024 : 512;
    // Make sure never OOB
    EP_HOST_ASSERT(static_cast<int64_t>(num_scales) * scale_hidden_stride < std::numeric_limits<int>::max());

    // for dispatch strategy config
    LegacyDispatchConfig config;
    config.dispatch_policy = LEGACY_DISPATCH_MASK_ADAPTIVE;
    config.one_batch_per_ce = 0;
    config.num_blocks = num_sms;

#define DISPATCH_LAUNCH_CASE(ranks) do { \
    constexpr int kThreadsTpl = ((ranks) >= 16) ? 1024 : 512; \
    HGfunction kernelPtr = nullptr; \
    auto kernel = dispatch<ranks, kThreadsTpl, float>; \
    if (scale_layout == MXFP4_COL_MAJOR_LAYOUT) { \
        kernel = dispatch<ranks, kThreadsTpl, uint16_t>; \
    } \
    HGGC_CHECK(hggcGetFuncBySymbol(reinterpret_cast<hggcFunction_t*>(&kernelPtr), (const void*)kernel)); \
    EP_HOST_ASSERT(set_dispatch_strategy(kernelPtr, &config) == 0); \
    LAUNCH_KERNEL(&cfg, kernel, \
    reinterpret_cast<int4*>(recv_x), recv_x_scales, recv_src_idx, recv_topk_idx, recv_topk_weights, recv_channel_offset, \
    send_head, reinterpret_cast<const int4*>(x), x_scales, topk_idx, topk_weights, \
    is_token_in_rank, channel_prefix_matrix, \
    num_tokens, num_worst_tokens, hidden_int4, num_topk, num_experts, num_scales, \
    scale_token_stride, scale_hidden_stride, \
    buffer_ptrs, rank, \
    num_max_send_tokens, num_recv_buffer_tokens, num_sms, timeout_cycles, recv_scale_token_stride, recv_scale_hidden_stride); \
    } while (0); \
break

    // Even-numbered blocks for sending, odd-numbered blocks for receiving.
    EP_HOST_ASSERT(num_sms % 2 == 0);
    SETUP_LAUNCH_CONFIG_SUB_DISPATCH(num_sms, kNumThreads, stream);
    SWITCH_RANKS_EXT(DISPATCH_LAUNCH_CASE, num_ranks);
#undef DISPATCH_LAUNCH_CASE
    if (!env.disable_hgtx) {
        hgtxRangePop();
    }
}

void combine_aot(hggcDataType_t type,
             void* recv_x, float* recv_topk_weights,
             const void* x, const float* topk_weights,
             const void* bias_0, const void* bias_1,
             const int* src_idx, const int* rank_prefix_matrix, const int* channel_prefix_matrix,
             int* send_head, int num_tokens, int num_recv_tokens, int hidden, int num_topk,
             void** buffer_ptrs, int rank, int num_ranks,
             hggcStream_t stream, int num_sms,
             int num_max_send_tokens, int num_recv_buffer_tokens, uint64_t timeout_cycles) {
    auto& env = getKernelEnvCache();
    if (!env.disable_hgtx) {
        std::string profiler_name = "[deepep]t:" + std::to_string(num_tokens) + " k:" + std::to_string(num_topk) + \
        " r:" + std::to_string(rank) + " w:" + std::to_string(num_ranks) + " s:" + std::to_string(num_max_send_tokens) + \
        " c:" + std::to_string(num_recv_buffer_tokens) +  " h:" + std::to_string(hidden);
        hgtxRangePushA(profiler_name.c_str());
    }

    // DeepEP origin is 768, to support 810e 16 ppus per node, change it to 1024
    // NOTES: `kNumThreads / 32` warps get partitioned over `num_ranks` peers by
    // `RankWarpTiling`; either side of the division must divide the other, and
    // beyond 32 ranks one warp serves several peers (see intranode_combine.cuh).
    constexpr int kNumThreads = 1024;

    // for dispatch strategy config
    LegacyDispatchConfig config;
    config.dispatch_policy = LEGACY_DISPATCH_MASK_ADAPTIVE;
    config.one_batch_per_ce = 0;
    config.num_blocks = num_sms;

#define COMBINE_LAUNCH_CASE(dtype, ranks) do { \
    HGfunction kernelPtr = nullptr; \
    auto kernel = combine<dtype, ranks, kNumThreads, false>; \
    if (bias_0 or bias_1) { \
        kernel = combine<dtype, ranks, kNumThreads, true>; \
    } \
    HGGC_CHECK(hggcGetFuncBySymbol(reinterpret_cast<hggcFunction_t*>(&kernelPtr), (const void*)kernel)); \
    EP_HOST_ASSERT(set_dispatch_strategy(kernelPtr, &config) == 0); \
    LAUNCH_KERNEL(&cfg, kernel, \
        reinterpret_cast<dtype*>(recv_x), recv_topk_weights, \
        reinterpret_cast<const dtype*>(x), topk_weights,   \
        reinterpret_cast<const dtype*>(bias_0), reinterpret_cast<const dtype*>(bias_1), \
        src_idx, rank_prefix_matrix, channel_prefix_matrix, \
        send_head, num_tokens, num_recv_tokens, hidden, num_topk, \
        buffer_ptrs, rank, \
        num_max_send_tokens, num_recv_buffer_tokens, num_sms, timeout_cycles); \
    } while (0); \
    break
#define COMBINE_DTYPE_LAUNCH_CASE(dtype) SWITCH_RANKS_WITH_DTYPE_EXT(dtype, COMBINE_LAUNCH_CASE); break

    // Even-numbered blocks for sending, odd-numbered blocks for receiving
    EP_HOST_ASSERT(num_sms % 2 == 0);
    EP_HOST_ASSERT(kNumThreads / 32 >= num_ranks or num_ranks % (kNumThreads / 32) == 0);
    SETUP_LAUNCH_CONFIG_SUB_DISPATCH(num_sms, kNumThreads, stream);
    SWITCH_TYPES(COMBINE_DTYPE_LAUNCH_CASE);
#undef COMBINE_DTYPE_LAUNCH_CASE
#undef COMBINE_LAUNCH_CASE
    if (!env.disable_hgtx) {
        hgtxRangePop();
    }
}

#endif // !DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE

} // namespace deep_ep::legacy::intranode
