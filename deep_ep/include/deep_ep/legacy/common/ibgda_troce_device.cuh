#pragma once

#include <deep_ep/legacy/common/ibgda_common_device.cuh>
#include <deep_ep/legacy/common/ibgda_troce_device.h>

namespace deep_ep::legacy::troce {

#ifdef __HGGC_ARCH__

__device__ static __forceinline__ void *
get_wqe_ptr(nvshmemi_ibgda_device_qp_t *qp, uint64_t index) {
    const uint16_t slot = static_cast<uint16_t>(index) & (qp->tx_wq.nwqes - 1);
    return reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(qp->tx_wq.wqe) +
                                    slot * TROCE_SEND_WQE_BB);
}

__device__ static __forceinline__ void
ring_db(nvshmemi_ibgda_device_qp_t *qp, uint16_t producer) {
    ibgda_troce_sq_db_t db = {};
    db.db.dw0.bs.qid = qp->qpn;
    db.db.dw0.bs.q_type = PAU_QTYPE_ROCE_SQ;
    db.db.dw1.bs.pi = producer;
    db.db.dw1.bs.tc = qp->traffic_class;
    db.db.dw0.value = ibgda_htobe32(db.db.dw0.value);
    db.db.dw1.value = ibgda_htobe32(db.db.dw1.value);
    st_na_release(reinterpret_cast<uint64_t *>(qp->tx_wq.bf), db.value);
}

__device__ static __forceinline__ void
post_send(nvshmemi_ibgda_device_qp_t *qp, uint64_t new_prod_idx) {
    auto *mvars = &qp->mvars;
    ibgda_lock_acquire(&mvars->post_send_lock);
    const auto old_prod_idx = atomicMax(
        reinterpret_cast<unsigned long long *>(&mvars->tx_wq.prod_idx),
        static_cast<unsigned long long>(new_prod_idx));
    if (new_prod_idx > old_prod_idx) {
        ibgda_membar();
        ring_db(qp, static_cast<uint16_t>(new_prod_idx));
    }
    ibgda_lock_release(&mvars->post_send_lock);
}

template <bool kAlwaysDoPostSend>
__device__ static __forceinline__ void
submit_requests(nvshmemi_ibgda_device_qp_t *qp, uint64_t base_wqe_idx,
                uint32_t num_wqes, int message_idx = 0) {
    const uint64_t new_wqe_idx = base_wqe_idx + num_wqes;
    ibgda_membar();
    auto *ready = reinterpret_cast<unsigned long long *>(&qp->mvars.tx_wq.ready_head);
    while (atomicCAS(ready, base_wqe_idx, new_wqe_idx) != base_wqe_idx);
    if (ibgda_should_post_send<kAlwaysDoPostSend>(message_idx))
        post_send(qp, new_wqe_idx);
}

__device__ static __forceinline__ void
write_rdma(nvshmemi_ibgda_device_qp_t *qp, uint64_t laddr, __be32 lkey,
           uint64_t raddr, __be32 rkey, uint32_t bytes, uint16_t wqe_idx,
           bool need_cqe, void *out_wqe, bool is_write = true) {
    ibgda_troce_ctrl_seg_t ctrl = {};
    ibgda_troce_wqe_raddr_seg_t remote = {};
    ibgda_troce_wqe_data_seg_t data = {};
    auto *ctrl_ptr = static_cast<ibgda_troce_ctrl_seg_t *>(out_wqe);
    auto *remote_ptr = reinterpret_cast<ibgda_troce_wqe_raddr_seg_t *>(
        reinterpret_cast<uintptr_t>(ctrl_ptr) + sizeof(ctrl));
    const size_t header_size = sizeof(ctrl) + sizeof(remote);
    auto *data_ptr = reinterpret_cast<ibgda_troce_wqe_data_seg_t *>(
        reinterpret_cast<uintptr_t>(remote_ptr) + sizeof(remote) +
        CALC_16B_PADDING_LEN(header_size));

    remote.raddr = ibgda_htobe64(raddr);
    remote.rkey = rkey;
    remote.len = ibgda_htobe32(bytes);
    if (bytes > 0) {
        data.len = ibgda_htobe32(bytes);
        data.dw3.bs.lkey = ibgda_htobe32(lkey);
        data.dw3.value = ibgda_htobe32(data.dw3.value);
        data.addr = ibgda_htobe64(laddr);
    }

    const size_t wqe_size = header_size + sizeof(data);
    ctrl.dw0.bs.qpn = static_cast<uint16_t>(qp->qpn);
    ctrl.dw0.bs.q_type = PAU_QTYPE_ROCE_SQ;
    ctrl.dw0.bs.tc = qp->traffic_class;
    ctrl.dw0.bs.wqe_size = static_cast<uint8_t>(
        troce_div_round_up(wqe_size, TROCE_SEND_WQE_BB) - 1);
    ctrl.dw0.value = ibgda_htobe32(ctrl.dw0.value);
    ctrl.dw1.bs.ce = need_cqe ? 2 : 0;
    ctrl.dw1.bs.opc = is_write ? TROCE_OPCODE_RDMA_WRITE : TROCE_OPCODE_RDMA_READ;
    ctrl.dw1.bs.wqe_idx = wqe_idx;
    if (bytes == 0)
        ctrl.dw1.bs.in_dat = 1;
    ctrl.dw1.value = ibgda_htobe32(ctrl.dw1.value);
    ctrl.dw2.bs.local_sge_num = bytes > 0 ? 1 : 0;
    ctrl.dw2.value = ibgda_htobe32(ctrl.dw2.value);
    ctrl.pld_len = ibgda_htobe32(bytes);

    auto *dst = reinterpret_cast<uint32_t *>(ctrl_ptr);
    auto *src = reinterpret_cast<const uint32_t *>(&ctrl);
#pragma unroll
    for (int i = 0; i < sizeof(ctrl) / sizeof(uint32_t); ++i)
        ibgda_store_relaxed(dst + i, src[i]);
    dst = reinterpret_cast<uint32_t *>(remote_ptr);
    src = reinterpret_cast<const uint32_t *>(&remote);
#pragma unroll
    for (int i = 0; i < sizeof(remote) / sizeof(uint32_t); ++i)
        ibgda_store_relaxed(dst + i, src[i]);
    dst = reinterpret_cast<uint32_t *>(data_ptr);
    src = reinterpret_cast<const uint32_t *>(&data);
#pragma unroll
    for (int i = 0; i < sizeof(data) / sizeof(uint32_t); ++i)
        ibgda_store_relaxed(dst + i, src[i]);
}

// The TROCE firmware implements an 8-byte absolute SET with the SEND_INVAL
// opcode and an inline RDMA-write layout. This is one 64-byte WQEBB and does not
// need the zero-length RDMA_READ required after the old atomic fetch-and-add.
__device__ static __forceinline__ void
write_atomic_set_wqe(nvshmemi_ibgda_device_qp_t *qp, int64_t value,
          uint64_t raddr, __be32 rkey, uint16_t wqe_idx,
          bool need_cqe, void *out_wqe) {
    ibgda_troce_ctrl_seg_t ctrl = {};
    ibgda_troce_wqe_raddr_seg_t remote = {};
    auto *ctrl_ptr = static_cast<ibgda_troce_ctrl_seg_t *>(out_wqe);
    auto *remote_ptr = reinterpret_cast<ibgda_troce_wqe_raddr_seg_t *>(
        reinterpret_cast<uintptr_t>(ctrl_ptr) + sizeof(ctrl));
    auto *payload = reinterpret_cast<uint32_t *>(
        reinterpret_cast<uintptr_t>(remote_ptr) + sizeof(remote));

#pragma unroll
    for (int i = 0; i < TROCE_SEND_WQE_BB / sizeof(uint32_t); ++i)
        ibgda_store_relaxed(reinterpret_cast<uint32_t *>(ctrl_ptr) + i, 0U);

    remote.raddr = ibgda_htobe64(raddr);
    remote.rkey = rkey;
    remote.len = sizeof(value);
    ctrl.dw0.bs.qpn = static_cast<uint16_t>(qp->qpn);
    ctrl.dw0.bs.q_type = PAU_QTYPE_ROCE_SQ;
    ctrl.dw0.bs.tc = qp->traffic_class;
    ctrl.dw0.bs.wqe_size = 0;
    ctrl.dw0.value = ibgda_htobe32(ctrl.dw0.value);
    ctrl.dw1.bs.ce = need_cqe ? 2 : 0;
    ctrl.dw1.bs.opc = TROCE_OPCODE_SEND_INVAL;
    ctrl.dw1.bs.wqe_idx = wqe_idx;
    ctrl.dw1.bs.in_dat = 1;
    ctrl.dw1.value = ibgda_htobe32(ctrl.dw1.value);
    ctrl.dw2.bs.local_sge_num = 0;
    ctrl.dw2.value = ibgda_htobe32(ctrl.dw2.value);
    ctrl.pld_len = ibgda_htobe32(sizeof(value) + sizeof(remote));

    auto *dst = reinterpret_cast<uint32_t *>(ctrl_ptr);
    auto *src = reinterpret_cast<const uint32_t *>(&ctrl);
#pragma unroll
    for (int i = 0; i < sizeof(ctrl) / sizeof(uint32_t); ++i)
        ibgda_store_relaxed(dst + i, src[i]);
    dst = reinterpret_cast<uint32_t *>(remote_ptr);
    src = reinterpret_cast<const uint32_t *>(&remote);
#pragma unroll
    for (int i = 0; i < sizeof(remote) / sizeof(uint32_t); ++i)
        ibgda_store_relaxed(dst + i, src[i]);
    const uint64_t bits = static_cast<uint64_t>(value);
    ibgda_store_relaxed(payload, static_cast<uint32_t>(bits));
    ibgda_store_relaxed(payload + 1, static_cast<uint32_t>(bits >> 32));
}

// TROCE uses one overwrite-on-completion CQE. CQE 0's cumulative wqe_idx is
// compared against the SQ depth; there is no ring-CQ owner walk.
__device__ static __forceinline__ int
poll_cq(nvshmemi_ibgda_device_cq_t *cq, uint64_t target, int *error) {
    auto *cqe = static_cast<troce_be_cqe *>(cq->cqe);
    *error = 0;
    uint64_t consumer = ld_na_relaxed(cq->cons_idx);
    if (consumer >= target) {
        memory_fence_cta();
        return 0;
    }
    while (ld_na_relaxed(cq->prod_idx) < target);
    memory_fence_cta();

    uint16_t wqe_counter;
    do {
        const uint32_t dw14 = ld_na_relaxed(
            reinterpret_cast<const uint32_t *>(&cqe->dw14.value));
        wqe_counter = ibgda_htobe16(static_cast<uint16_t>(
            (dw14 & TROCE_CQE_WQE_IDX_MASK) >> TROCE_CQE_WQE_IDX_SHIFT));
        consumer = ld_na_relaxed(cq->cons_idx);
        if (consumer >= target) {
            memory_fence_cta();
            return 0;
        }
    } while (static_cast<uint16_t>(static_cast<uint16_t>(target) -
                                  wqe_counter - static_cast<uint16_t>(2)) <
             static_cast<uint16_t>(cq->depth));

    ++wqe_counter;
    uint64_t new_consumer = (target & ~0xffffULL) | wqe_counter;
    if (static_cast<uint16_t>(target) > wqe_counter)
        new_consumer += 0x10000ULL;
    atomicMax(reinterpret_cast<unsigned long long *>(cq->cons_idx),
              static_cast<unsigned long long>(new_consumer));

    const uint32_t dw15 = ld_na_relaxed(
        reinterpret_cast<const uint32_t *>(&cqe->dw15.value));
    const uint8_t opcode = static_cast<uint8_t>(
        (dw15 & TROCE_CQE_OPCODE_MASK) >> TROCE_CQE_OPCODE_SHIFT);
    if (unlikely(opcode != TROCE_CQE_REQ)) {
        *error = opcode;
        memory_fence_cta();
        return -1;
    }
    memory_fence_cta();
    return 0;
}

__device__ static __forceinline__ void
quiet(nvshmemi_ibgda_device_qp_t *qp) {
    const uint64_t target = ld_na_relaxed(&qp->mvars.tx_wq.ready_head);
    post_send(qp, target);
    int error = 0;
    if (unlikely(poll_cq(qp->tx_wq.cq, target, &error) != 0)) {
        printf("DeepEP TROCE send CQ failure: QP=%u, CQ=%u, target=%llu, error=%d\n",
               qp->qpn, qp->tx_wq.cq->cqn,
               static_cast<unsigned long long>(target), error);
        trap();
    }
}

__device__ static __forceinline__ uint64_t
reserve_wqes(nvshmemi_ibgda_device_qp_t *qp, uint64_t count) {
    return ibgda_reserve_wqe_slots(qp, count);
}

__device__ static __forceinline__ void
put_nbi_warp(nvshmemi_ibgda_device_qp_t *qp, uint64_t req_rptr,
             uint64_t req_lptr, size_t bytes, int dst_pe,
             int lane_id, int message_idx) {
    uint32_t count = 0;
    __be32 lane_lkey = 0;
    uint64_t lane_laddr = 0;
    __be32 lane_rkey = 0;
    uint64_t lane_raddr = 0;
    uint64_t lane_size = 0;
    size_t remaining = bytes;
    while (remaining > 0) {
        if (lane_id == static_cast<int>(count))
            lane_size = min(remaining, ibgda_get_lkey_and_rkey(
                lane_laddr = req_lptr, &lane_lkey, req_rptr, dst_pe,
                &lane_raddr, &lane_rkey));
        const auto chunk = __shfl_sync(0xffffffff, lane_size, count);
        remaining -= chunk;
        req_lptr += chunk;
        req_rptr += chunk;
        ++count;
    }
    EP_DEVICE_ASSERT(remaining == 0 && count <= 32);
    uint64_t base = 0;
    if (lane_id == 0)
        base = reserve_wqes(qp, count);
    base = __shfl_sync(0xffffffff, base, 0);
    if (lane_id < static_cast<int>(count))
        write_rdma(qp, lane_laddr, lane_lkey, lane_raddr, lane_rkey,
                   lane_size, static_cast<uint16_t>(base + lane_id), true,
                   get_wqe_ptr(qp, base + lane_id));
    __syncwarp();
    if (lane_id == 0)
        submit_requests<false>(qp, base, count, message_idx);
    __syncwarp();
}

__device__ static __forceinline__ void
atomic_set(nvshmemi_ibgda_device_qp_t *qp, void *rptr,
           int64_t value, int dst_pe) {
    __be32 rkey;
    uint64_t raddr;
    ibgda_get_rkey(reinterpret_cast<uint64_t>(rptr), dst_pe, &raddr, &rkey);
    const uint64_t index = reserve_wqes(qp, 1);
    write_atomic_set_wqe(qp, value, raddr, rkey,
                         static_cast<uint16_t>(index), true,
                         get_wqe_ptr(qp, index));
    submit_requests<true>(qp, index, 1);
}

#endif

}  // namespace deep_ep::legacy::troce