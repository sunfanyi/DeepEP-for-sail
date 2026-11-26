#pragma once

#include <deep_ep/legacy/common/ibgda_common_device.cuh>

namespace deep_ep::legacy::mlx5 {

using ibgda_mlx5_ctrl_seg_t = struct mlx5_wqe_ctrl_seg;

EP_STATIC_ASSERT(sizeof(ibgda_mlx5_ctrl_seg_t) == 16, "Invalid MLX5 control segment size");
EP_STATIC_ASSERT(sizeof(struct mlx5_wqe_raddr_seg) == 16, "Invalid MLX5 remote segment size");
EP_STATIC_ASSERT(sizeof(struct mlx5_wqe_data_seg) == 16, "Invalid MLX5 data segment size");
EP_STATIC_ASSERT(sizeof(struct mlx5_wqe_atomic_seg) == 16, "Invalid MLX5 atomic segment size");

__device__ static __forceinline__ void *
get_wqe_ptr(nvshmemi_ibgda_device_qp_t *qp, uint64_t wqe_idx) {
    const uint16_t idx = static_cast<uint16_t>(wqe_idx) & (qp->tx_wq.nwqes - 1);
    return reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(qp->tx_wq.wqe) +
                                    (idx << MLX5_SEND_WQE_SHIFT));
}

__device__ static __forceinline__ void
update_dbr(nvshmemi_ibgda_device_qp_t *qp, uint32_t head) {
    __be32 value;
    asm("{\n\t"
        ".reg .b32 head16;\n\t"
        ".reg .b32 ign;\n\t"
        "ppu.and.b32 head16, %1, 0xffff;\n\t"
        "ppu.prmt.b32 %0, head16, ign, 0x123;\n\t"
        "}" : "=r"(value) : "r"(head));
    asm volatile("ppu.st.release.gpu.global.L1::no_allocate.b32 [%0], %1;"
                 : : "l"(qp->tx_wq.dbrec), "r"(value) : "memory");
}

__device__ static __forceinline__ void
ring_db(nvshmemi_ibgda_device_qp_t *qp, uint16_t producer) {
    ibgda_mlx5_ctrl_seg_t ctrl = {};
    ctrl.opmod_idx_opcode = ibgda_htobe32(static_cast<uint32_t>(producer) << 8);
    ctrl.qpn_ds = ibgda_htobe32(qp->qpn << 8);
    uint64_t value;
    static_assert(sizeof(ctrl) >= sizeof(value), "MLX5 doorbell source is too small");
    memcpy(&value, &ctrl, sizeof(value));
    asm volatile("ppu.st.release.gpu.global.L1::no_allocate.b64 [%0], %1;"
                 : : "l"(qp->tx_wq.bf), "l"(value) : "memory");
}

// LL uses GPU-resident queues: DBR/doorbell release stores provide publication.
// Keep submit_requests' pre-ready_head membar for cross-CTA posting.
__device__ static __forceinline__ void
post_send(nvshmemi_ibgda_device_qp_t *qp, uint64_t new_prod_idx) {
    auto *mvars = &qp->mvars;
    ibgda_lock_acquire(&mvars->post_send_lock);
    const auto old_prod_idx = atomicMax(
        reinterpret_cast<unsigned long long *>(&mvars->tx_wq.prod_idx),
        static_cast<unsigned long long>(new_prod_idx));
    if (new_prod_idx > old_prod_idx) {
        update_dbr(qp, static_cast<uint32_t>(new_prod_idx));
        ring_db(qp, static_cast<uint16_t>(new_prod_idx));
    }
    ibgda_lock_release(&mvars->post_send_lock);
}

template <bool kAlwaysDoPostSend>
__device__ static __forceinline__ void
submit_requests(nvshmemi_ibgda_device_qp_t *qp,
                uint64_t base_wqe_idx, uint32_t num_wqes,
                int message_idx = 0) {
    const uint64_t new_wqe_idx = base_wqe_idx + num_wqes;
    ibgda_membar();
    auto *ready = reinterpret_cast<unsigned long long *>(&qp->mvars.tx_wq.ready_head);
    while (atomicCAS(ready, base_wqe_idx, new_wqe_idx) != base_wqe_idx);
    if (ibgda_should_post_send<kAlwaysDoPostSend>(message_idx))
        post_send(qp, new_wqe_idx);
}

__device__ static __forceinline__ void
write_put(nvshmemi_ibgda_device_qp_t *qp, uint64_t laddr, __be32 lkey,
          uint64_t raddr, __be32 rkey, uint32_t bytes,
          uint16_t wqe_idx, void *out_wqe) {
    ibgda_mlx5_ctrl_seg_t ctrl = {};
    struct mlx5_wqe_raddr_seg remote = {};
    struct mlx5_wqe_data_seg data = {};
    auto *ctrl_ptr = static_cast<ibgda_mlx5_ctrl_seg_t *>(out_wqe);
    auto *remote_ptr = reinterpret_cast<struct mlx5_wqe_raddr_seg *>(ctrl_ptr + 1);
    auto *data_ptr = reinterpret_cast<struct mlx5_wqe_data_seg *>(remote_ptr + 1);

    remote.raddr = ibgda_htobe64(raddr);
    remote.rkey = rkey;
    data.byte_count = ibgda_htobe32(bytes);
    data.lkey = lkey;
    data.addr = ibgda_htobe64(laddr);
    ctrl.qpn_ds = ibgda_htobe32((qp->qpn << 8) | 3);
    ctrl.fm_ce_se = MLX5_WQE_CTRL_CQ_UPDATE;
    ctrl.opmod_idx_opcode = ibgda_htobe32((wqe_idx << 8) | MLX5_OPCODE_RDMA_WRITE);

    st_na_relaxed(reinterpret_cast<int4 *>(ctrl_ptr),
                  *reinterpret_cast<const int4 *>(&ctrl));
    st_na_relaxed(reinterpret_cast<int4 *>(remote_ptr),
                  *reinterpret_cast<const int4 *>(&remote));
    st_na_relaxed(reinterpret_cast<int4 *>(data_ptr),
                  *reinterpret_cast<const int4 *>(&data));
}

__device__ static __forceinline__ void
write_add(nvshmemi_ibgda_device_qp_t *qp, int64_t value,
          uint64_t laddr, __be32 lkey, uint64_t raddr, __be32 rkey,
          uint16_t wqe_idx, void *out_wqe) {
    ibgda_mlx5_ctrl_seg_t ctrl = {};
    struct mlx5_wqe_raddr_seg remote = {};
    struct mlx5_wqe_atomic_seg atomic = {};
    struct mlx5_wqe_data_seg data = {};
    auto *ctrl_ptr = static_cast<ibgda_mlx5_ctrl_seg_t *>(out_wqe);
    auto *remote_ptr = reinterpret_cast<struct mlx5_wqe_raddr_seg *>(ctrl_ptr + 1);
    auto *atomic_ptr = reinterpret_cast<struct mlx5_wqe_atomic_seg *>(remote_ptr + 1);
    auto *data_ptr = reinterpret_cast<struct mlx5_wqe_data_seg *>(atomic_ptr + 1);

    remote.raddr = ibgda_htobe64(raddr);
    remote.rkey = rkey;
    ctrl.opmod_idx_opcode = ibgda_htobe32(MLX5_OPCODE_ATOMIC_FA | (wqe_idx << 8));
    ctrl.qpn_ds = ibgda_htobe32((qp->qpn << 8) | 4);
    ctrl.fm_ce_se = MLX5_WQE_CTRL_CQ_UPDATE;
    atomic.swap_add = ibgda_htobe64(static_cast<uint64_t>(value));
    data.byte_count = ibgda_htobe32(sizeof(value));
    data.lkey = lkey;
    data.addr = ibgda_htobe64(laddr);

    st_na_relaxed(reinterpret_cast<int4 *>(ctrl_ptr),
                  *reinterpret_cast<const int4 *>(&ctrl));
    st_na_relaxed(reinterpret_cast<int4 *>(remote_ptr),
                  *reinterpret_cast<const int4 *>(&remote));
    st_na_relaxed(reinterpret_cast<int4 *>(atomic_ptr),
                  *reinterpret_cast<const int4 *>(&atomic));
    st_na_relaxed(reinterpret_cast<int4 *>(data_ptr),
                  *reinterpret_cast<const int4 *>(&data));
}

// Keep CQ polling out of the payload kernel's inlined instruction body.
// Completion/error handling and ordering remain unchanged.
__device__ static __noinline__ int
poll_cq(nvshmemi_ibgda_device_cq_t *cq, uint64_t target,
        int *error) {
    auto *cqe = static_cast<struct mlx5_cqe64 *>(cq->cqe);
    const uint32_t ncqes = cq->ncqes;
    *error = 0;
    uint64_t consumer = ld_na_relaxed(cq->cons_idx);
    if (consumer >= target) {
        memory_fence_cta();
        return 0;
    }
    while (ld_na_relaxed(cq->prod_idx) < target);
    memory_fence_cta();

    uint16_t counter;
    do {
        counter = ibgda_htobe16(ld_na_relaxed(&cqe->wqe_counter));
        consumer = ld_na_relaxed(cq->cons_idx);
        if (consumer >= target) {
            memory_fence_cta();
            return 0;
        }
    } while (static_cast<uint16_t>(static_cast<uint16_t>(target) - counter -
                                  static_cast<uint16_t>(2)) < ncqes);

    ++counter;
    const uint64_t new_consumer =
        ((target & ~0xffffULL) | counter) +
        (static_cast<uint16_t>(target) > counter ? 0x10000ULL : 0ULL);
    atomicMax(reinterpret_cast<unsigned long long *>(cq->cons_idx),
              static_cast<unsigned long long>(new_consumer));
    const uint8_t opcode = ld_na_relaxed(&cqe->op_own) >> 4;
    if (unlikely(opcode == MLX5_CQE_REQ_ERR)) {
        *error = reinterpret_cast<struct mlx5_err_cqe *>(cqe)->syndrome;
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
    if (unlikely(poll_cq(qp->tx_wq.cq, target, &error) != 0))
        trap();
}

__device__ static __forceinline__ uint64_t
reserve_wqes(nvshmemi_ibgda_device_qp_t *qp, uint64_t count) {
    // The LL caller must bound in-flight WQEs by QP depth.
    // Slot reservation does not poll the CQ; quiet() retains completion handling.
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
    // LL allocation validates <=64 key granules for the complete buffer.
    // Its double-buffered send/recv layout bounds a Dispatch message to
    // <=1/6 of that allocation (Combine <=1/8). Even independent local and
    // remote MR boundaries need at most 23 lanes; no per-segment guard is needed.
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
        write_put(qp, lane_laddr, lane_lkey, lane_raddr, lane_rkey,
                  lane_size, base + lane_id,
                  get_wqe_ptr(qp, base + lane_id));
    __syncwarp();
    if (lane_id == 0)
        submit_requests<false>(qp, base, count, message_idx);
    __syncwarp();
}

__device__ static __forceinline__ void
add(nvshmemi_ibgda_device_qp_t *qp, void *rptr,
    int64_t value, int dst_pe) {
    __be32 rkey;
    uint64_t raddr;
    ibgda_get_rkey(reinterpret_cast<uint64_t>(rptr), dst_pe, &raddr, &rkey);
    const uint64_t index = reserve_wqes(qp, 1);
    write_add(qp, value, reinterpret_cast<uint64_t>(qp->ibuf.buf),
              qp->ibuf.lkey, raddr, rkey, index,
              get_wqe_ptr(qp, index));
    submit_requests<true>(qp, index, 1);
}

}  // namespace deep_ep::legacy::mlx5
