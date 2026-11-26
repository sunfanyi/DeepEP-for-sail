#pragma once

#include <deep_ep/legacy/common/configs.cuh>

// TROCE normal-channel counter publication through the IBRC proxy.
// The provider UMD maps this SIGNAL_SET to an inline flush write.
namespace deep_ep::legacy::troce::normal {

#ifdef __HGGC_ARCH__
__device__ __forceinline__ void publish_counter(void* addr, int absolute_value,
                                               int pe, int ep) {
    sailshmemx_signal_op_with_ep(
            reinterpret_cast<uint64_t*>(addr), static_cast<uint64_t>(absolute_value),
            NVSHMEM_SIGNAL_SET, pe, ep);
}
#endif

}  // namespace deep_ep::legacy::troce::normal
