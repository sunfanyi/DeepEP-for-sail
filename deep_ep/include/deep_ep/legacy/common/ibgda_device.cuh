// Portions derived from NVSHMEM (https://developer.nvidia.com/nvshmem)
// Copyright (c) NVIDIA Corporation.
// Licensed under the NVSHMEM Software License Agreement (version: September 3, 2019).
#pragma once

#include <deep_ep/legacy/common/ibgda_common_device.cuh>
#include <deep_ep/legacy/common/ibgda_mlx5_device.cuh>
#include <deep_ep/legacy/common/ibgda_eic_device.cuh>
#include <deep_ep/legacy/common/ibgda_troce_device.cuh>

namespace deep_ep::legacy {

#ifdef __HGGC_ARCH__

template <qp_data_path_type_t kPath = QP_DATA_PATH_INVALID>
__device__ static __forceinline__ void
sailshmemi_ibgda_put_nbi_warp(uint64_t rptr, uint64_t lptr, size_t bytes,
                              int dst_pe, int qp_id, int lane_id,
                              int message_idx, uint32_t flags = 0) {
    auto *qp = ibgda_get_rc(dst_pe, qp_id);
    switch (kPath == QP_DATA_PATH_INVALID ? ibgda_get_qp_data_path(qp) : kPath) {
        case QP_DATA_PATH_MLX5:
            mlx5::put_nbi_warp(qp, rptr, lptr, bytes, dst_pe, lane_id,
                               message_idx);
            return;
        case QP_DATA_PATH_EIC:
            eic::put_nbi_warp(qp, rptr, lptr, bytes, dst_pe, lane_id,
                              message_idx, flags);
            return;
        case QP_DATA_PATH_TROCE:
            troce::put_nbi_warp(qp, rptr, lptr, bytes, dst_pe, lane_id,
                                message_idx);
            return;
        default:
            EP_DEVICE_ASSERT(false);
    }
}

template <qp_data_path_type_t kPath = QP_DATA_PATH_INVALID>
__device__ static __forceinline__ void
sailshmemi_ibgda_notify_set(void *rptr, int64_t final_value,
                            int pe, int qp_id) {
    auto *qp = ibgda_get_rc(pe, qp_id);
    switch (kPath == QP_DATA_PATH_INVALID ? ibgda_get_qp_data_path(qp) : kPath) {
        case QP_DATA_PATH_EIC:
            eic::notify(qp, rptr, final_value, pe);
            return;
        case QP_DATA_PATH_MLX5:
            mlx5::add(qp, rptr, final_value, pe);
            return;
        case QP_DATA_PATH_TROCE:
            troce::atomic_set(qp, rptr, final_value, pe);
            return;
        default:
            EP_DEVICE_ASSERT(false);
    }
}

__device__ static __forceinline__ void
sailshmemi_ibgda_init_recv_queue(nvshmemi_ibgda_device_qp_t *qp) {
    switch (ibgda_get_qp_data_path(qp)) {
        case QP_DATA_PATH_EIC:
            eic::init_recv_queue(qp);
            return;
        case QP_DATA_PATH_MLX5:
        case QP_DATA_PATH_TROCE:
            return;
        default:
            EP_DEVICE_ASSERT(false);
    }
}

template <qp_data_path_type_t kPath = QP_DATA_PATH_INVALID>
__device__ static __forceinline__ int64_t
sailshmemi_ibgda_consume_notify(int src_pe, int qp_id,
                                const int64_t *notify_addr) {
    auto *qp = ibgda_get_rc(src_pe, qp_id);
    switch (kPath == QP_DATA_PATH_INVALID ? ibgda_get_qp_data_path(qp) : kPath) {
        case QP_DATA_PATH_EIC:
            return eic::consume_recv(qp, notify_addr);
        case QP_DATA_PATH_MLX5:
        case QP_DATA_PATH_TROCE:
            return 0;
        default:
            EP_DEVICE_ASSERT(false);
            return 0;
    }
}

__device__ static __forceinline__ uint64_t
sailshmemi_get_p2p_ptr(const uint64_t &ptr, const int &rank,
                       const int &dst_rank) {
    if (rank == dst_rank)
        return ptr;
    const auto peer_base = __ldg(
        reinterpret_cast<uint64_t *>(nvshmemi_device_state_d.peer_heap_base_p2p) +
        dst_rank);
    if (peer_base == 0)
        return 0;
    return peer_base +
           (ptr - reinterpret_cast<uint64_t>(nvshmemi_device_state_d.heap_base));
}

#endif

}  // namespace deep_ep::legacy
