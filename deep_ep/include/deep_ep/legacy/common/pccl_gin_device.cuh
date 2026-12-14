#pragma once

// GIN device primitives. Only reachable from a GIN build (backend_traits.cuh gates
// the include): a sailSHMEM build must not need the PCCL headers, so make an
// accidental include a clear error instead of a missing-header one.
#ifndef DEEPEP_LEGACY_BACKEND_GIN
#error "pccl_gin_device.cuh requires a GIN build (build with DEEPEP_BACKEND=pccl_gin)"
#endif

#include <pccl.h>
#include <pccl_device.h>

#include <deep_ep/legacy/common/configs.cuh>
#include <deep_ep/common/exception.cuh>

namespace deep_ep::legacy {

// === Helpers ===

__device__ __forceinline__
uint64_t pccl_gin_lsa_base(const pcclWindow_t& pccl_window, const pcclDevComm_t& pccl_dev_comm) {
    auto team_lsa = pcclTeamLsa(pccl_dev_comm);
    return reinterpret_cast<uint64_t>(pcclGetLsaPointer(pccl_window, 0, team_lsa.rank));
}

__device__ __forceinline__
int pccl_gin_lsa_rank(const pcclDevComm_t& pccl_dev_comm) {
    return pcclTeamLsa(pccl_dev_comm).rank;
}

__device__ __forceinline__
size_t pccl_gin_sym_offset(uint64_t lsa_base_ptr, const void* ptr) {
    return static_cast<size_t>(reinterpret_cast<uint64_t>(ptr) - lsa_base_ptr);
}

// === RDMA Operations ===

template <typename coop_t = pcclCoopThread>
__device__ __forceinline__
void pccl_gin_put_nbi(const pcclGin& gin, pcclTeam team,
                      const pcclWindow_t& pccl_window, uint64_t lsa_base_ptr,
                      void* dst_ptr, void* src_ptr, size_t bytes, int peer,
                      uint32_t opt_flags = pcclGinOptFlagsDefault,
                      coop_t coop = coop_t()) {
    gin.put(team, peer,
            pccl_window, pccl_gin_sym_offset(lsa_base_ptr, dst_ptr),
            pccl_window, pccl_gin_sym_offset(lsa_base_ptr, src_ptr),
            bytes,
            pcclGin_None(), pcclGin_None(), coop, pcclGin_None(),
            hggc::thread_scope_thread, hggc::thread_scope_device, opt_flags);
}

template <typename coop_t = pcclCoopThread>
__device__ __forceinline__
void pccl_gin_put_with_signal(const pcclGin& gin, pcclTeam team,
                              const pcclWindow_t& pccl_window, uint64_t lsa_base_ptr,
                              void* dst_ptr, void* src_ptr, size_t bytes,
                              int peer, pcclGinSignal_t signal_id, uint64_t signal_value = 1,
                              uint32_t opt_flags = pcclGinOptFlagsDefault,
                              coop_t coop = coop_t()) {
    gin.put(team, peer,
            pccl_window, pccl_gin_sym_offset(lsa_base_ptr, dst_ptr),
            pccl_window, pccl_gin_sym_offset(lsa_base_ptr, src_ptr),
            bytes,
            pcclGin_SignalAdd{signal_id, signal_value},
            pcclGin_None(), coop, pcclGin_None(),
            hggc::thread_scope_thread, hggc::thread_scope_device, opt_flags);
}

template <typename T>
__device__ __forceinline__
void pccl_gin_put_value(const pcclGin& gin, pcclTeam team,
                        const pcclWindow_t& pccl_window, uint64_t lsa_base_ptr,
                        void* dst_ptr, T value, int peer,
                        uint32_t opt_flags = pcclGinOptFlagsDefault) {
    gin.putValue(team, peer,
                 pccl_window, pccl_gin_sym_offset(lsa_base_ptr, dst_ptr), value,
                 pcclGin_None(), pcclCoopThread(), pcclGin_None(),
                 hggc::thread_scope_thread, hggc::thread_scope_device, opt_flags);
}

__device__ __forceinline__
void pccl_gin_signal_add(const pcclGin& gin, pcclTeam team, int peer,
                         pcclGinSignal_t signal_id, uint64_t value = 1,
                         uint32_t opt_flags = pcclGinOptFlagsDefault) {
    gin.signal(team, peer,
               pcclGin_SignalAdd{signal_id, value},
               pcclCoopThread(), pcclGin_None(),
               hggc::thread_scope_thread, hggc::thread_scope_device, opt_flags);
}

__device__ __forceinline__
void pccl_gin_remote_atomic_add(const pcclGin& gin, pcclTeam team,
                                const pcclWindow_t& pccl_window, uint64_t lsa_base_ptr,
                                void* remote_ptr, uint64_t value, int peer,
                                uint32_t opt_flags = pcclGinOptFlagsDefault) {
    if (peer == team.rank) {
        // Self-targeted: GIN signal does not support loopback, use local atomic add
        atomicAdd(reinterpret_cast<unsigned long long*>(remote_ptr), static_cast<unsigned long long>(value));
    } else {
        gin.signal(team, peer,
            pcclGin_VASignalAdd{pccl_window, pccl_gin_sym_offset(lsa_base_ptr, remote_ptr), value},
            pcclCoopThread(), pcclGin_None(),
            hggc::thread_scope_thread, hggc::thread_scope_device, opt_flags);
    }
}

__device__ __forceinline__
void pccl_gin_fast_st_release_gpu_u64(uint64_t* ptr, uint64_t val) {
    asm volatile("ppu.st.release.gpu.global.L1::no_allocate.b64 [%0], %1;" : : "l"(ptr), "l"(val));
}
__device__ __forceinline__
void pccl_gin_fast_st_release_gpu_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("ppu.st.release.gpu.global.L1::no_allocate.b32 [%0], %1;" : : "l"(ptr), "r"(val));
}

// Single-thread fast atomic-add. Signature mirrors pccl_gin_remote_atomic_add
// so the call site is a drop-in swap. Address/key/peer resolution is a literal
// transcription of the stock chain:
//   signal -> pcclGin_getSignalDescriptor(VASignalAdd)   [gin__funcs.h L217]
//          -> pcclGinApi_Put (VA branch) -> putImplMode  [gin_gdaki.h]
__device__ __forceinline__
void pccl_gin_fast_amo_add(const pcclGin& gin, pcclTeam team,
                           const pcclWindow_t& pccl_window, uint64_t lsa_base_ptr,
                           void* remote_ptr, uint64_t value, int peer) {
    using pccl::utility::loadConst;

    const auto ctx = gin._makeCtx();
    if (peer == team.rank || ctx.backend != PCCL_NET_DEVICE_GIN_GDAKI)
        return pccl_gin_remote_atomic_add(gin, team, pccl_window, lsa_base_ptr, remote_ptr, value, peer);

    // --- resolve exactly like the stock path -------------------------------
    // peer:  team rank -> gin rank (identity for World team unless railed).
    const int gin_peer = pccl::gin::internal::teamRankToGinRank(gin.comm, team, peer);
    // window -> per-connection gin window (the gdaki mem handle); rkey per peer.
    //   (== getSignalDescriptor: getGinWindow(window, connectionId))
    auto* mh = reinterpret_cast<pcclGinGdakiMemHandle*>(
        pccl::gin::internal::getGinWindow(pccl_window, gin.connectionId));
    const __be32 sig_rkey = loadConst(loadConst(&mh->rkeys) + gin_peer);
    // user offset -> gin offset (adds the window's gin base).
    //   (== getSignalDescriptor: windowOffsetToGinOffset(window, offset))
    const uint64_t raddr = pccl::gin::internal::windowOffsetToGinOffset(
        pccl_window, pccl_gin_sym_offset(lsa_base_ptr, remote_ptr));
    // QP + sink lkey from the GDAKI context.
    auto* gdaki = &reinterpret_cast<pcclGinGdakiGPUContext*>(ctx.handle)[ctx.contextId];
    doca_gpu_dev_verbs_qp* qp = loadConst(&gdaki->gdqp) + gin_peer;
    const __be32 sink_lkey = loadConst(&gdaki->sink_buffer_lkey);

    // (1) reserve one WQE slot -- plain global atomicAdd, no credit check.
    //     (== sailSHMEM ibgda_reserve_wqe_slots)
    uint64_t wqe_idx = atomicAdd(
        reinterpret_cast<unsigned long long*>(&qp->sq_rsvd_index),
        static_cast<unsigned long long>(1));

    // (2) build the ATOMIC_FA WQE in place -- REUSE DOCA's constructor (correct,
    //     vectorized 16B stores). Local addr 0 + sink lkey = discard old value.
    auto* wqe_ptr = doca_gpu_dev_verbs_get_wqe_ptr(qp, static_cast<uint16_t>(wqe_idx));
    doca_gpu_dev_verbs_wqe_prepare_atomic(
        qp, wqe_ptr, static_cast<uint16_t>(wqe_idx),
        DOCA_GPUNETIO_IB_MLX5_OPCODE_ATOMIC_FA, DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_CQ_UPDATE,
        /*raddr=*/raddr, /*rkey=*/sig_rkey,
        /*laddr=*/0, /*lkey=*/sink_lkey,
        /*bytes=*/sizeof(uint64_t), /*compare_add=*/value, /*swap_add=*/0);

    // (3) publish WQE, then advance ready_index in FIFO order.
    //     (== sailSHMEM ibgda_submit_requests: __threadfence + CAS spin)
    __threadfence();
    uint64_t new_idx = wqe_idx + 1;
    while (atomicCAS(reinterpret_cast<unsigned long long*>(&qp->sq_ready_index),
                     static_cast<unsigned long long>(wqe_idx),
                     static_cast<unsigned long long>(new_idx)) !=
           static_cast<unsigned long long>(wqe_idx));

    // (4) ring the doorbell ONCE under a CTA-fence lock.
    //     (== sailSHMEM ibgda_post_send: lock(CTA fence) + atomicMax(pi) +
    //      update_dbr + ring_db, all with .gpu-scope stores, single doorbell)
    while (atomicCAS(&qp->sq_lock, 0, 1) == 1);
    asm volatile("ppu.fence.acq_rel.blk;" ::: "memory");
    uint64_t old_pi = atomicMax(
        reinterpret_cast<unsigned long long*>(&qp->sq_wqe_pi),
        static_cast<unsigned long long>(new_idx));
    if (new_idx > old_pi) {
        // DBR: reuse DOCA's low-16-bit + big-endian formatting, publish with .gpu.
        __be32 dbr_val = doca_gpu_dev_verbs_prepare_dbr(static_cast<uint32_t>(new_idx));
        pccl_gin_fast_st_release_gpu_u32(reinterpret_cast<uint32_t*>(qp->sq_dbrec),
                                         static_cast<uint32_t>(dbr_val));
        // DB: reuse DOCA's ctrl-seg formatting, publish with .gpu (single ring).
        uint64_t db_val = doca_gpu_dev_verbs_prepare_db(qp, new_idx);
        pccl_gin_fast_st_release_gpu_u64(qp->sq_db, db_val);
    }
    asm volatile("ppu.fence.acq_rel.blk;" ::: "memory");
    // Unlock: match sailSHMEM lock_release exactly -- CTA fence above + plain
    // relaxed store (no gpu-scope ordering the platform could promote to sys).
    asm volatile("ppu.st.relaxed.gpu.global.L1::no_allocate.b32 [%0], %1;"
                 : : "l"(&qp->sq_lock), "r"(0));
}

template <typename coop_t = pcclCoopThread>
__device__ __forceinline__
void pccl_gin_wait_signal(const pcclGin& gin, pcclGinSignal_t signal_id, uint64_t least,
                          int bits = 64, coop_t coop = coop_t()) {
    gin.waitSignal(coop, signal_id, least, bits);
}

__device__ __forceinline__
uint64_t pccl_gin_read_signal(const pcclGin& gin, pcclGinSignal_t signal_id, int bits = 64) {
    return gin.readSignal(signal_id, bits);
}

__device__ __forceinline__
void pccl_gin_reset_signal(const pcclGin& gin, pcclGinSignal_t signal_id) {
    gin.resetSignal(signal_id);
}

// === Flush / Fence ===

// Flush this context only. Source buffers safe to reuse.
template <typename coop_t = pcclCoopThread>
__device__ __forceinline__
void pccl_gin_flush_local(const pcclGin& gin, coop_t coop = coop_t()) {
    gin.flush(coop, hggc::memory_order_acquire);
}

// Flush ALL contexts — equivalent to sailshmem_quiet() which drains all QPs.
// Must be called by enough threads to cover all contexts (thread_id < ginContextCount).
// Caller must __syncthreads() after this call.
__device__ __forceinline__
void pccl_gin_flush_all(const pcclDevComm_t& dev_comm, int thread_id, int num_threads) {
    for (int i = thread_id; i < static_cast<int>(dev_comm.ginContextCount); i += num_threads) {
        pcclGin(dev_comm, i, PCCL_GIN_RESOURCE_SHARING_GPU).flush(pcclCoopThread(), hggc::memory_order_acquire);
    }
}

__device__ __forceinline__
void pccl_gin_fast_flush_qp(doca_gpu_dev_verbs_qp* qp) {
    const uint64_t rsvd = doca_gpu_dev_verbs_atomic_read<uint64_t,
        DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(&qp->sq_rsvd_index);
    if (rsvd == 0) return;                       // QP never used
    const uint64_t target = rsvd - 1;            // tail (== DOCA no-arg wait)

    doca_gpu_dev_verbs_cq* cq = &qp->cq_sq;
    // Fast path: already confirmed through the stock ledger.
    if (target < doca_gpu_dev_verbs_load_relaxed<
            DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(&cq->cqe_ci))
        return;

    auto* cqe = (struct doca_gpunetio_ib_mlx5_cqe64*)__ldg((uintptr_t*)&cq->cqe_daddr);
    const uint32_t cqe_num = __ldg(&cq->cqe_num);
    const uint32_t slot = (uint32_t)(target + __ldg(&cq->cqe_rsvd)) & (cqe_num - 1);

    // Single 32b snapshot of {wqe_counter, signature, op_own} -- same
    // tear-free read as the stock poll (cq.cuh L196).
    uint16_t counter;
    uint8_t opcode;
    do {
        uint32_t chunk = doca_gpu_dev_verbs_load_relaxed_sys_global(
            (uint32_t*)&cqe[slot].wqe_counter);
        chunk = doca_gpu_dev_verbs_bswap32(chunk);
        counter = (uint16_t)(chunk >> 16);
        opcode = (uint8_t)(chunk & 0xff) >> DOCA_GPUNETIO_VERBS_MLX5_CQE_OPCODE_SHIFT;
        // Keep spinning while: slot never written (init pattern), OR progress
        // has not caught up (sailSHMEM ibgda_poll_cq test with idx=target+1;
        // wrap-safe because in-flight <= nwqes == cqe_num).
    } while (opcode == DOCA_GPUNETIO_IB_MLX5_CQE_INVALID ||
             (uint16_t)((uint16_t)(target + 1) - counter -
                        (uint16_t)2) < cqe_num);

    // Repair the stock ledger: unblocks credit check / stock Wait on this QP.
    doca_gpu_dev_verbs_atomic_max<uint64_t,
        DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU>(&cq->cqe_ci, target + 1);
}

// Drop-in replacement for pccl_gin_flush_all: drains every (context, peer) QP.
// Iterates QPs directly instead of going through the stock FlushAsync/Wait.
__device__ __forceinline__
void pccl_gin_fast_flush_all(const pcclDevComm_t& dev_comm, int thread_id, int num_threads) {
    using pccl::utility::loadConst;
    // Contexts are distributed across connections, each with its own backend.
    for (int i = 0; i < dev_comm.ginConnectionCount; ++i) {
        if (dev_comm.ginNetDeviceTypes[i] != PCCL_NET_DEVICE_GIN_GDAKI)
            return pccl_gin_flush_all(dev_comm, thread_id, num_threads);
    }

    const int num_ctx = static_cast<int>(dev_comm.ginContextCount);
    // gin-rank-space peer count (rail-aware); identical for every context.
    const int n_peers = pcclGin(dev_comm, 0, PCCL_GIN_RESOURCE_SHARING_GPU)._makeCtx().nRanks;
    for (int i = thread_id; i < num_ctx * n_peers; i += num_threads) {
        auto ctx = pcclGin(dev_comm, i / n_peers, PCCL_GIN_RESOURCE_SHARING_GPU)._makeCtx();
        auto* gdaki = &reinterpret_cast<pcclGinGdakiGPUContext*>(ctx.handle)[ctx.contextId];
        pccl_gin_fast_flush_qp(loadConst(&gdaki->gdqp) + (i % n_peers));
    }
}


// Fence on a single context — equivalent to sailshmem_fence() when only 1 QP is in use.
// Ensures all prior put/signal operations on this context have been pushed to the NIC,
// AND all prior GPU memory writes are visible system-wide (for NVLink P2P stores).
//
// This combines two guarantees:
//   1. GIN flush: NIC picks up all queued RDMA operations (replaces ibgda_quiet)
//   2. __threadfence_system(): GPU stores visible to other GPUs (replaces NVLink ordering)
//
// Legacy GIN uses ordinary stores; no asynchronous shared-memory stores need draining.
template <typename coop_t = pcclCoopThread>
__device__ __forceinline__
void pccl_gin_fence(const pcclGin& gin, coop_t coop = coop_t()) {
    gin.flush(coop, hggc::memory_order_acquire);
    __threadfence_system();
}

// Fence ALL contexts — equivalent to sailshmem_fence() with multiple QPs.
// Ensures all prior operations across ALL contexts have been pushed to the NIC,
// AND all prior GPU memory writes are visible system-wide.
//
// Typical usage: before issuing a signal/atomic that must be ordered after puts from
// potentially multiple contexts (e.g., low-latency dispatch where different warp groups
// use different contexts for data puts, but a single context for the count signal).
__device__ __forceinline__
void pccl_gin_fence_all(const pcclDevComm_t& dev_comm, int thread_id, int num_threads) {
    for (int i = thread_id; i < static_cast<int>(dev_comm.ginContextCount); i += num_threads) {
        pcclGin(dev_comm, i, PCCL_GIN_RESOURCE_SHARING_GPU).flush(pcclCoopThread(), hggc::memory_order_acquire);
    }
    __threadfence_system();
}

// === NVLink Pointer ===

template <typename T = void>
__device__ __forceinline__
T* pccl_gin_get_nvl_ptr(const pcclWindow_t& pccl_window, uint64_t lsa_base_ptr, int lsa_rank,
                         T* local_ptr, int dst_nvl_rank) {
    if (dst_nvl_rank == lsa_rank)
        return local_ptr;
    return static_cast<T*>(pcclGetLsaPointer(pccl_window, pccl_gin_sym_offset(lsa_base_ptr, local_ptr), dst_nvl_rank));
}

__device__ __forceinline__
uint64_t pccl_get_p2p_ptr(uint64_t ptr, int rank, int dst_rank,
                           pcclWindow_t pccl_window, const pcclDevComm_t& pccl_dev_comm) {
    if (rank == dst_rank)
        return ptr;
    // Check if dst_rank is within the same LSA (NVLink) domain
    const auto lsa_rank = pccl_dev_comm.lsaRank;
    const auto lsa_size = pccl_dev_comm.lsaSize;
    const auto world_rank = rank;
    const auto lsa_base_rank = world_rank - lsa_rank;  // first rank in our LSA group
    if (dst_rank < lsa_base_rank || dst_rank >= lsa_base_rank + lsa_size)
        return 0;  // not NVLink accessible
    auto local_base = reinterpret_cast<uint64_t>(pcclGetLocalPointer(pccl_window, 0));
    auto offset = ptr - local_base;
    auto* peer_ptr = pcclGetPeerPointer(pccl_window, offset, dst_rank);
    return reinterpret_cast<uint64_t>(peer_ptr);
}

} // namespace deep_ep::legacy
