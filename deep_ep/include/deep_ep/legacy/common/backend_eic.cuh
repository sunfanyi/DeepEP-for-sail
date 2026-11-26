#pragma once

#include <deep_ep/legacy/common/configs.cuh>
#include <deep_ep/legacy/common/utils.cuh>

// EIC adaptation of DeepEP's normal channel protocol. This is not the
// exact-QP IBGDA/LL implementation in ibgda_eic_device.cuh.
namespace deep_ep::legacy::eic::normal {

#ifdef __HGGC_ARCH__

__device__ __forceinline__ uint8_t ep_hint(int pe, int nvl_rank) {
    return static_cast<uint8_t>(((pe & 1) ^ (nvl_rank & 1)) + 1);
}

__device__ __forceinline__ void put_meta_warp(void* dst, void* src, int nelems,
                                            int pe, int nvl_rank) {
    sailshmemx_int_put_nbi_warp_with_ep_hint(
            reinterpret_cast<int*>(dst), reinterpret_cast<int*>(src), nelems,
            pe, -1, ep_hint(pe, nvl_rank));
}

__device__ __forceinline__ void put_data_warp(void* dst, void* src, size_t bytes,
                                            int pe, int nvl_rank) {
    sailshmemx_int8_put_nbi_warp_with_ep_hint(
            reinterpret_cast<int8_t*>(dst), reinterpret_cast<int8_t*>(src), bytes,
            pe, -1, ep_hint(pe, nvl_rank));
}

__device__ __forceinline__ void put_counts(void* dst, void* src, int nelems,
                                         int pe, int nvl_rank) {
    sailshmemi_put_nbi_threadgroup_with_ep_hint<int, NVSHMEMI_THREADGROUP_THREAD>(
            reinterpret_cast<int*>(dst), reinterpret_cast<const int*>(src), nelems,
            pe, -1, ep_hint(pe, nvl_rank));
}

// EIC's simulated SIGNAL_ADD publishes an absolute value in two 32-bit
// locations. This provider-level codec must not be selected by QP data path.
// The caller selects post-signal fencing (Combine head only); payload-to-tail
// ordering remains the caller's responsibility.
__device__ __forceinline__ void publish_counter(void* addr, int absolute_value,
                                               int pe, bool fence_after) {
    if (pe == nvshmemi_device_state_d.mype) {
        auto* halves = static_cast<int*>(addr);
        st_release_sys_global(halves + 0, absolute_value);
        st_release_sys_global(halves + 1, absolute_value);
        if (fence_after)
            memory_fence();
    } else {
        nvshmemx_signal_op(reinterpret_cast<uint64_t*>(addr),
                           static_cast<uint64_t>(absolute_value),
                           NVSHMEM_SIGNAL_ADD, pe);
        if (fence_after)
            nvshmem_fence();
    }
}

__device__ __forceinline__ int load_head(const uint64_t* addr) {
    const auto* halves = reinterpret_cast<const int*>(addr);
    const auto first = ld_volatile_global(halves + 0);
    const auto second = ld_volatile_global(halves + 1);
    return max(first, second);
}

// Keep the caller's monotonic lower bound specific to EIC's split counter.
// Always reload both halves; cached progress does not replace visibility loads.
__device__ __forceinline__ int load_head(const uint64_t* addr, int cached_head) {
    return max(cached_head, load_head(addr));
}

__device__ __forceinline__ int load_tail(const uint64_t* addr) {
    const auto* halves = reinterpret_cast<const int*>(addr);
    const auto first = ld_acquire_sys_global(halves + 0);
    const auto second = ld_acquire_sys_global(halves + 1);
    return min(first, second);
}

__device__ __forceinline__ int load_tail(const uint64_t* addr, int cached_tail) {
    return max(cached_tail, load_tail(addr));
}

#endif
}  // namespace deep_ep::legacy::eic::normal
