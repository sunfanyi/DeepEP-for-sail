#pragma once

#include <deep_ep/legacy/common/configs.cuh>
#include <deep_ep/legacy/common/utils.cuh>
#include "deep_ep/common/exception.cuh"

namespace deep_ep::legacy {

EP_STATIC_ASSERT(NVSHMEMI_IBGDA_MIN_QP_DEPTH >= 64, "Invalid QP minimum depth");

#ifndef likely
#define likely(x) (__builtin_expect(!!(x), 1))
#endif

#ifndef unlikely
#define unlikely(x) (__builtin_expect(!!(x), 0))
#endif

__device__ static __forceinline__ uint64_t ibgda_htobe64(uint64_t x) {
    uint64_t ret;
    asm("{\n\t"
        ".reg .b32 ign;\n\t"
        ".reg .b32 lo;\n\t"
        ".reg .b32 hi;\n\t"
        ".reg .b32 new_lo;\n\t"
        ".reg .b32 new_hi;\n\t"
        "ppu.mov.b64 {lo,hi}, %1;\n\t"
        "ppu.prmt.b32 new_hi, lo, ign, 0x0123;\n\t"
        "ppu.prmt.b32 new_lo, hi, ign, 0x0123;\n\t"
        "ppu.mov.b64 %0, {new_lo,new_hi};\n\t"
        "}" : "=l"(ret) : "l"(x));
    return ret;
}

__device__ static __forceinline__ uint32_t ibgda_htobe32(uint32_t x) {
    uint32_t ret;
    asm("{\n\t"
        ".reg .b32 ign;\n\t"
        "ppu.prmt.b32 %0, %1, ign, 0x0123;\n\t"
        "}" : "=r"(ret) : "r"(x));
    return ret;
}

__device__ static __forceinline__ uint16_t ibgda_htobe16(uint16_t x) {
    uint32_t ret;
    asm volatile("{\n\t"
                 ".reg .b32 mask;\n\t"
                 ".reg .b32 ign;\n\t"
                 "ppu.mov.b32 mask, 0x4401;\n\t"
                 "ppu.mov.b32 ign, 0x0;\n\t"
                 "ppu.prmt.b32 %0, %1, ign, mask;\n\t"
                 "}" : "=r"(ret) : "r"(static_cast<uint32_t>(x)));
    return static_cast<uint16_t>(ret);
}

__device__ static __forceinline__ nvshmemi_ibgda_device_state_t *ibgda_get_state() {
    return &nvshmemi_ibgda_device_state_d;
}

__device__ static __forceinline__ nvshmemi_ibgda_device_qp_t *
ibgda_get_rc(int pe, int id) {
    auto *state = ibgda_get_state();
    // DeepEP validates one selected RDMA device per PE during LL initialization.
    const auto rcs_per_pe = state->num_rc_per_pe;
    return &state->globalmem.rcs[(id % rcs_per_pe) * nvshmemi_device_state_d.npes + pe];
}

// Conservative, one-time launch selection. Never infer a QP protocol from
// provider_type: inspect the actual QP paths. Mixed paths retain per-QP
// dispatch, but not multi-device indexing. Return -1 for Host-backed
// queues or invalid layouts so the Host can reject them before launching LL kernels.
__device__ static __forceinline__ int
ibgda_single_device_qp_path(bool initialized, int mype, int npes) {
    if (!initialized)
        return QP_DATA_PATH_INVALID;
    if (npes < 1 || mype < 0 || mype >= npes)
        return -1;
    if (npes == 1)
        return QP_DATA_PATH_INVALID;
    const auto *state = ibgda_get_state();
    if (!state->nic_buf_on_gpumem || state->num_devices_initialized != 1 ||
        state->num_rc_per_pe == 0 ||
        state->globalmem.rcs == nullptr)
        return -1;
    auto selected = QP_DATA_PATH_INVALID;
    bool mixed = false;
    for (int pe = 0; pe < npes; ++pe) {
        if (pe == mype) continue;  // No RC to self.
        for (uint32_t id = 0; id < state->num_rc_per_pe; ++id) {
            const auto *qp = ibgda_get_rc(pe, id);
            // Skip uninitialized QP slots (qpn == INVALID means not created)
            if (qp->qpn == NVSHMEMI_IBGDA_USCALAR_INVALID)
                continue;
            const auto path = static_cast<qp_data_path_type_t>(qp->data_path_type);
            if (qp->dev_idx != 0 ||
                (path != QP_DATA_PATH_MLX5 && path != QP_DATA_PATH_EIC &&
                 path != QP_DATA_PATH_TROCE))
                return -1;
            if (selected != QP_DATA_PATH_INVALID && selected != path)
                mixed = true;
            selected = path;
        }
    }
    return mixed ? QP_DATA_PATH_INVALID : selected;
}

// Check the actual allocation's heap offset for constant-only LL key lookup,
// not the reserved virtual heap size. EIC's two-level path skips this check.
__device__ static __forceinline__ bool
ibgda_ll_buffer_uses_const_lkeys(uint64_t addr, uint64_t bytes) {
    const auto heap = reinterpret_cast<uint64_t>(nvshmemi_device_state_d.heap_base);
    const auto granularity = ibgda_get_state()->log2_cumem_granularity;
    if (addr < heap || bytes == 0 || bytes - 1 > UINT64_MAX - addr || granularity >= 64)
        return false;
    const uint64_t last_idx = ((addr - heap) + bytes - 1) >> granularity;
    return last_idx < NVSHMEMI_IBGDA_MAX_CONST_LKEYS;
}

__device__ static __forceinline__ qp_data_path_type_t
ibgda_get_qp_data_path(const nvshmemi_ibgda_device_qp_t *qp) {
    // The dispatcher's default arm rejects unknown paths. Do not repeat that
    // membership check before every switch.
    return static_cast<qp_data_path_type_t>(qp->data_path_type);
}

__device__ static __forceinline__ void ibgda_lock_acquire(int *lock) {
    while (atomicCAS(lock, 0, 1) == 1);
    memory_fence_cta();
}

__device__ static __forceinline__ void ibgda_lock_release(int *lock) {
    memory_fence_cta();
    st_na_relaxed(lock, 0);
}

// Terminal operations must force publication so that a final partial batch cannot remain queued in software.
template <bool kAlwaysDoPostSend>
__device__ static __forceinline__ bool ibgda_should_post_send(int message_idx) {
    constexpr int kNumRequestsInBatch = 4;
    return kAlwaysDoPostSend || (message_idx + 1) % kNumRequestsInBatch == 0;
}

// LL initialization validates GPU-resident NIC queues for every provider.
// Preserve publication ordering before ready_head, including cross-CTA posting.
__device__ static __forceinline__ void ibgda_membar() {
    __threadfence();
}

__device__ static __forceinline__ void ibgda_store_relaxed(uint8_t *ptr, uint8_t value) {
    st_na_relaxed(ptr, value);
}

__device__ static __forceinline__ void ibgda_store_relaxed(uint16_t *ptr, uint16_t value) {
    st_na_relaxed(ptr, value);
}

__device__ static __forceinline__ void ibgda_store_relaxed(uint32_t *ptr, uint32_t value) {
    st_na_relaxed(ptr, value);
}

__device__ static __forceinline__ void ibgda_store_relaxed(uint64_t *ptr, uint64_t value) {
    asm volatile("ppu.st.relaxed.gpu.global.L1::no_allocate.b64 [%0], %1;"
                 : : "l"(ptr), "l"(value));
}

__device__ static __forceinline__ void ibgda_store_relaxed(int4 *ptr, int4 value) {
    st_na_relaxed(ptr, value);
}

template <bool kUseGlobalLkeys = false>
__device__ static __forceinline__ uint64_t
ibgda_get_lkey_and_rkey(uint64_t laddr,
                        __be32 *lkey, uint64_t raddr, int dst_pe,
                        uint64_t *out_raddr, __be32 *out_rkey) {
    auto *state = ibgda_get_state();
    const auto heap_start = reinterpret_cast<uint64_t>(nvshmemi_device_state_d.heap_base);
    const auto granularity = state->log2_cumem_granularity;
    // EIC opts into global keys at its call site. MLX5/TROCE keep the
    // constant-only path, protected by allocation-time coverage validation.
    uint64_t idx = (laddr - heap_start) >> granularity;
    nvshmemi_ibgda_device_key_t key;
    if constexpr (kUseGlobalLkeys)
        key = idx < NVSHMEMI_IBGDA_MAX_CONST_LKEYS
            ? state->constmem.lkeys[idx]
            : state->globalmem.lkeys[idx - NVSHMEMI_IBGDA_MAX_CONST_LKEYS];
    else
        key = state->constmem.lkeys[idx];
    const auto lchunk_size = key.next_addr - laddr;
    *lkey = key.key;

    const uint64_t roffset = raddr - heap_start;
    idx = (roffset >> granularity) * nvshmemi_device_state_d.npes + dst_pe;
    if (idx < NVSHMEMI_IBGDA_MAX_CONST_RKEYS)
        key = state->constmem.rkeys[idx];
    else
        key = state->globalmem.rkeys[idx - NVSHMEMI_IBGDA_MAX_CONST_RKEYS];
    *out_raddr = reinterpret_cast<uint64_t>(
                     nvshmemi_device_state_d.peer_heap_base_remote[dst_pe]) + roffset;
    *out_rkey = key.key;
    return min(lchunk_size, key.next_addr - roffset);
}

__device__ static __forceinline__ void
ibgda_get_rkey(uint64_t addr, int dst_pe,
               uint64_t *out_raddr, __be32 *out_rkey) {
    auto *state = ibgda_get_state();
    const auto heap_start = reinterpret_cast<uint64_t>(nvshmemi_device_state_d.heap_base);
    const uint64_t roffset = addr - heap_start;
    const uint64_t idx =
        (roffset >> state->log2_cumem_granularity) * nvshmemi_device_state_d.npes + dst_pe;
    nvshmemi_ibgda_device_key_t key;
    if (idx < NVSHMEMI_IBGDA_MAX_CONST_RKEYS)
        key = state->constmem.rkeys[idx];
    else
        key = state->globalmem.rkeys[idx - NVSHMEMI_IBGDA_MAX_CONST_RKEYS];
    *out_raddr = reinterpret_cast<uint64_t>(
                     nvshmemi_device_state_d.peer_heap_base_remote[dst_pe]) + roffset;
    *out_rkey = key.key;
}

__device__ static __forceinline__ uint64_t
ibgda_reserve_wqe_slots(nvshmemi_ibgda_device_qp_t *qp, uint64_t count) {
    return atomicAdd(reinterpret_cast<unsigned long long *>(&qp->mvars.tx_wq.resv_head),
                     static_cast<unsigned long long>(count));
}

}  // namespace deep_ep::legacy
