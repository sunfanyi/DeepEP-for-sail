// ============================================================================
// internode_ll combine AOT instantiation for num_topk == 11.
//
// Split out of internode_ll_aot.cu so the num_topk dimension of the combine
// template family compiles as independent objects; the shared host-side
// launcher lives in internode_ll_combine_aot_impl.cuh.
//
// num_topk == 11 is a production configuration, so it gets a static
// instantiation. Without this translation unit the combine_aot switch has no
// entry for it and the launch falls back to the runtime-num_topk kernel,
// which still works but reduces with a runtime top-k loop.
// ============================================================================

#include "internode_ll_combine_aot_impl.cuh"

#if !defined(DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE)

namespace deep_ep::legacy {

namespace internode_ll {

void combine_aot_topk11(DEEPEP_LL_COMBINE_AOT_PARAMS) {
    combine_aot_impl<11>(DEEPEP_LL_COMBINE_AOT_ARGS);
}

} // namespace internode_ll

} // namespace deep_ep::legacy

#endif // !DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE
