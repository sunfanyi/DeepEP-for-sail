#pragma once

#include <deep_ep/legacy/common/configs.cuh>
#include "deep_ep/common/exception.cuh"

namespace deep_ep {
template <typename dtype_t>
__device__ __forceinline__ dtype_t broadcast(dtype_t& ptr, int src_lane_idx) {
    EP_STATIC_ASSERT(sizeof(dtype_t) % sizeof(int) == 0, "");
    auto send_int_values = reinterpret_cast<int*>(&ptr);
    int recv_int_values[sizeof(dtype_t) / sizeof(int)];
    #pragma unroll
    for (int i = 0; i < sizeof(dtype_t) / sizeof(int); ++ i)
        recv_int_values[i] = __shfl_sync(0xffffffff, send_int_values[i], src_lane_idx);
    return *reinterpret_cast<dtype_t*>(recv_int_values);
}

struct Uint128 {
    uint64_t low;
    uint64_t high;

    __device__ Uint128 () : low(0), high(0) {}

    __device__ Uint128 (const uint64_t& other) : low(other), high(0) {}

    __device__ Uint128 (const Uint128& other) : low(other.low), high(other.high) {}

    __device__ Uint128& operator = (const Uint128& other) {
        low = other.low;
        high = other.high;
        return *this;
    }

    __device__ bool operator != (const Uint128& other) {
        return other.high != high || other.low != low;
    }

    __forceinline__ __device__ bool hasVal() const {
      return high != 0 || low != 0;
    }
};

struct Uint64Mgr {
    uint64_t is_token_in_rank;
    uint64_t recv_is_token_in_rank;

    __device__ Uint64Mgr() : is_token_in_rank(0), recv_is_token_in_rank(0) {}

    __forceinline__ __device__ void set_val(const void* ptr) {
        is_token_in_rank = *reinterpret_cast<const uint64_t*>(ptr);
    }

    __forceinline__ __device__ bool hasVal() const {
        return is_token_in_rank != 0;
    }

    __forceinline__ __device__  const bool* get_recv_is_token_in_rank(int i) {
        recv_is_token_in_rank = broadcast(is_token_in_rank, i);
        return reinterpret_cast<const bool*>(&recv_is_token_in_rank);
    }

    __forceinline__ __device__  const bool* get_bool_ptr() {
        return reinterpret_cast<const bool*>(&is_token_in_rank);
    }
};

struct Uint128Mgr {
    Uint128 is_token_in_rank;
    Uint128 recv_is_token_in_rank;

    __device__ Uint128Mgr() : is_token_in_rank(0), recv_is_token_in_rank(0) {}

    __forceinline__ __device__ void set_val(const void* ptr) {
        is_token_in_rank = *reinterpret_cast<const Uint128*>(ptr);
    }

    __forceinline__ __device__ bool hasVal() const {
        return is_token_in_rank.hasVal();
    }

    __forceinline__ __device__  const bool* get_recv_is_token_in_rank(int i) {
        recv_is_token_in_rank = broadcast(is_token_in_rank, i);
        return reinterpret_cast<const bool*>(&recv_is_token_in_rank);
    }

    __forceinline__ __device__  const bool* get_bool_ptr() {
        return reinterpret_cast<const bool*>(&is_token_in_rank);
    }
};

template <int kNumRanksPerNode>
struct TokenInRank {
    Uint128Mgr is_token_in_rank_uint128;
    Uint64Mgr is_token_in_rank_uint64;

    __device__  void set_val(const void* ptr) {
        switch (kNumRanksPerNode) {
            case 16: {
                is_token_in_rank_uint128.set_val(ptr);
                break;
            }
            case 8: {
                is_token_in_rank_uint64.set_val(ptr);
                break;
            }
            default: {
                EP_DEVICE_ASSERT(false);
                break;
            }
        }
    }

    __forceinline__ __device__ bool hasVal() const {
        switch (kNumRanksPerNode) {
            case 16: {
                return is_token_in_rank_uint128.hasVal();
            }
            case 8: {
                return is_token_in_rank_uint64.hasVal();
            }
            default: {
                EP_DEVICE_ASSERT(false);
                break;
            }
        }
        return false;
    }

    __forceinline__ __device__  const bool* get_bool_ptr() {
        switch (kNumRanksPerNode) {
            case 16: {
                return is_token_in_rank_uint128.get_bool_ptr();
            }
            case 8: {
                return is_token_in_rank_uint64.get_bool_ptr();
            }
            default: {
                EP_DEVICE_ASSERT(false);
                break;
            }
        }
        return nullptr;
    }

    __forceinline__ __device__  const bool* get_recv_is_token_in_rank(int i) {
        switch (kNumRanksPerNode) {
            case 16: {
                return is_token_in_rank_uint128.get_recv_is_token_in_rank(i);
            }
            case 8: {
                return is_token_in_rank_uint64.get_recv_is_token_in_rank(i);
            }
            default: {
                EP_DEVICE_ASSERT(false);
                break;
            }
        }
        return nullptr;
    }
};


namespace legacy {
namespace internode {

// At most 8 RDMA ranks to be sent
constexpr int get_num_topk_rdma_ranks(int num_rdma_ranks) {
    return num_rdma_ranks < 8 ? num_rdma_ranks : 8;
}

template <bool kLowLatencyMode, int kNumRanksPerNode>
__forceinline__ __device__ int translate_dst_rdma_rank(const int dst_rdma_rank, const int nvl_rank) {
    return kLowLatencyMode ? (dst_rdma_rank * kNumRanksPerNode + nvl_rank) : dst_rdma_rank;
}

// sailSHMEM-only: `sailshmem_team_t` / `sailshmem_sync` come from the nvshmem
// headers, which a GIN build does not pull in. The GIN peer is
// `PcclGinBackend::rdma_sync` (see backend_traits.cuh).
#ifndef DEEPEP_LEGACY_BACKEND_GIN
template <bool kLowLatencyMode>
__forceinline__ __device__ void sailshmem_sync_with_same_gpu_idx(const nvshmem_team_t& rdma_team) {
    // Callers complete outstanding transfers with quiet before synchronization.
    // Use the same team/world sync semantics for every provider.
    kLowLatencyMode ? void(nvshmem_sync(rdma_team)) : nvshmem_sync_all();
}
#endif

} // namespace internode
} // namespace legacy

} // namespace deep_ep
