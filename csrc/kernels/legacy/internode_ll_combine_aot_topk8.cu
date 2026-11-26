// ============================================================================
// internode_ll combine AOT instantiation for num_topk == 8.
//
// Split out of internode_ll_aot.cu so the num_topk dimension of the combine
// template family compiles as independent objects; the shared host-side
// launcher lives in internode_ll_combine_aot.cuh.
// ============================================================================

#include "internode_ll_combine_aot_impl.cuh"

#if !defined(DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE)

namespace deep_ep::legacy {

namespace internode_ll {

void combine_aot_topk8(DEEPEP_LL_COMBINE_AOT_PARAMS) {
    combine_aot_impl<8>(DEEPEP_LL_COMBINE_AOT_ARGS);
}

} // namespace internode_ll

} // namespace deep_ep::legacy

#endif // !DEEPEP_LEGACY_NO_AOT_DISPATCH_COMBINE
