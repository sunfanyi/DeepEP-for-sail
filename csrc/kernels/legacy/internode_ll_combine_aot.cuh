#pragma once

// ============================================================================
// internode_ll combine AOT: declarations only.
//
// combine_aot() is a thin runtime switch on num_topk (see internode_ll_aot.cu)
// that forwards into one of the per-num_topk entry points below. Each entry
// point is defined in its own translation unit
// (internode_ll_combine_aot_topk<N>.cu) so that the heavy `combine<...>`
// template instantiations compile in parallel; the shared host-side launcher
// lives in internode_ll_combine_aot_impl.cuh.
//
// Rationale (compile time): combine_aot used to switch on num_topk inline and
// expand the full num_topk x hidden x quant_size product in one body,
// instantiating the whole combine kernel family. Keeping all of it in
// internode_ll_aot.cu made that single object the critical path of the whole
// build: 391.7s out of a 428s wheel build, while 27 of 32 CI cores sat idle.
//
// This header is deliberately cheap to parse so that the dispatcher TU does not
// pay for internode_ll_combine.cuh.
// ============================================================================

#include <deep_ep/legacy/impls/internode_ll_defs.cuh>

// The parameter list is long and must stay byte-identical across the shared
// implementation, the per-num_topk entry points and the thin runtime
// dispatcher in internode_ll_aot.cu. Keep it in one place.
#define DEEPEP_LL_COMBINE_AOT_PARAMS \
    void* combined_x, \
    void* rdma_recv_x, int64_t* rdma_recv_flag, void* rdma_send_x, \
    const void* x, const int64_t* topk_idx, const float* topk_weights, \
    const int64_t* src_info, const int64_t* layout_range, \
    bool overlap, int* packed_recv_count, int* comp_signal, int block_m, int threshold, \
    int64_t* combine_wait_recv_cost_stats, \
    int64_t* next_clean, int num_next_clean_count, \
    int num_combined_tokens, int hidden, int num_max_dispatch_tokens_per_rank, \
    int num_topk, int num_experts, int rank, int num_ranks, \
    void* workspace, int num_device_sms, int num_sms, hggcStream_t stream, \
    int phases, bool zero_copy, bool use_fp8, bool round_scale, bool use_int8, \
    int quant_size, int device_capability, uintptr_t* profiler_info, int icn_use

#define DEEPEP_LL_COMBINE_AOT_ARGS \
    combined_x, \
    rdma_recv_x, rdma_recv_flag, rdma_send_x, \
    x, topk_idx, topk_weights, \
    src_info, layout_range, \
    overlap, packed_recv_count, comp_signal, block_m, threshold, \
    combine_wait_recv_cost_stats, \
    next_clean, num_next_clean_count, \
    num_combined_tokens, hidden, num_max_dispatch_tokens_per_rank, \
    num_topk, num_experts, rank, num_ranks, \
    workspace, num_device_sms, num_sms, stream, \
    phases, zero_copy, use_fp8, round_scale, use_int8, \
    quant_size, device_capability, profiler_info, icn_use

namespace deep_ep::legacy {

namespace internode_ll {

#if !defined(DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE)

// Per-num_topk entry points, one translation unit each.
void combine_aot_topk4(DEEPEP_LL_COMBINE_AOT_PARAMS);
void combine_aot_topk6(DEEPEP_LL_COMBINE_AOT_PARAMS);
void combine_aot_topk7(DEEPEP_LL_COMBINE_AOT_PARAMS);
void combine_aot_topk8(DEEPEP_LL_COMBINE_AOT_PARAMS);
void combine_aot_topk10(DEEPEP_LL_COMBINE_AOT_PARAMS);
void combine_aot_topk11(DEEPEP_LL_COMBINE_AOT_PARAMS);
void combine_aot_topk16(DEEPEP_LL_COMBINE_AOT_PARAMS);

// num_topk fallback: the kNumTopk == 0 instantiation, which reads num_topk from
// the argument list. One translation unit covers every num_topk in [1, 32] that
// has no static entry point above, at the cost of a runtime top-k loop.
void combine_aot_topk_dynamic(DEEPEP_LL_COMBINE_AOT_PARAMS);

#endif // !DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE

} // namespace internode_ll

} // namespace deep_ep::legacy
