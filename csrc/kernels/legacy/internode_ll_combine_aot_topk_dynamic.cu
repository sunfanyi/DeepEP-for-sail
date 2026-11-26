// ============================================================================
// internode_ll combine AOT instantiation for the num_topk fallback.
//
// kNumTopk == 0 is the fallback sentinel: the kernel reads num_topk from its
// argument list instead of the template argument, so this single object serves
// every num_topk in [1, 32]. combine_aot() routes here for any num_topk that has
// no static entry point (and, with DEEPEP_COMBINE_TOPK_FALLBACK=1, for all of
// them, so the fallback can be A/B'd against a static path).
//
// Split out of internode_ll_aot.cu for the same reason as the static num_topk
// objects: the shared host-side launcher lives in
// internode_ll_combine_aot_impl.cuh and each instantiation compiles
// independently.
// ============================================================================

#include "internode_ll_combine_aot_impl.cuh"

#if !defined(DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE)

namespace deep_ep::legacy {

namespace internode_ll {

void combine_aot_topk_dynamic(DEEPEP_LL_COMBINE_AOT_PARAMS) {
    combine_aot_impl<0>(DEEPEP_LL_COMBINE_AOT_ARGS);
}

} // namespace internode_ll

} // namespace deep_ep::legacy

#endif // !DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE
