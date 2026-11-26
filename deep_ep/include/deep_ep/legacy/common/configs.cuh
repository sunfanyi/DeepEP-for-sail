#pragma once

// Caps `local_ranks` and sizes the host-side per-peer arrays in csrc/legacy/buffer.hpp
// (IPC handles, peer buffer pointers, barrier signals). Raised from 16 to 64 to
// support 64 intranode ranks; the constant is not used by any device-side array.
#define NUM_MAX_NVL_PEERS 64
#define NUM_MAX_RDMA_PEERS 20
#define NUM_WORKSPACE_BYTES (32 * 1024 * 1024)
#define NUM_MAX_LOCAL_EXPERTS 1024
#define NUM_BUFFER_ALIGNMENT_BYTES 128

// Warp geometry. Defined here (a host-safe, plain-constant header) rather than
// in utils.cuh so host translation units can reference it without pulling in
// utils.cuh's device intrinsics. utils.cuh includes this header for device use.
#define WARP_SIZE 32
#define HALF_WARP_SIZE 16

#define FINISHED_SUM_TAG 1024
#define NUM_CPU_TIMEOUT_SECS 100
#define NUM_TIMEOUT_CYCLES 200000000000ull // 200G cycles ~= 100s
#define NUM_WAIT_NANOSECONDS 500

#define LOW_LATENCY_SEND_PHASE 1
#define LOW_LATENCY_RECV_PHASE 2
#define LL_NUM_BLOCKS_PER_SM 1
#define LL_LAUNCH_BOUNDS_HALF_CU_SCALE_FACTOR 2

#define USE_ICNLINK  (1 << 0)   // bit 0: intranode NVLink
#define ALLOW_MNNVL  (1 << 1)   // bit 1: internode NVLink (MNNVL)
#define SINGLE_NODE  (1 << 2)   // bit 2: group_size == local_ranks

inline bool is_icn_only(int icn_use) {
    // bit 0 = intranode icn, bit 1 = internode icn(mnnvl), bit 2 single node
    // 1. Single Node: icn or icn + mnnvl
    // 2. Multi-Node: icn + mmnvl
    return ((icn_use & USE_ICNLINK) && (icn_use & ALLOW_MNNVL))
        || ((icn_use & USE_ICNLINK) && (icn_use & SINGLE_NODE));
}

using clock64_t = unsigned long long;

// Support different scale layout
enum Layout {
    DEFAULT_LAYOUT,  //for fp8
    MXFP4_ROW_MAJOR_LAYOUT, // use float to pack 4 uint8_t
    MXFP4_COL_MAJOR_LAYOUT  // use uint16_t to pack 2 uint8_t
};

enum CombineQuantType {
    COMBINE_QUANT_TYPE_NONE = 0,
    COMBINE_QUANT_TYPE_BF16 = 1,
    COMBINE_QUANT_TYPE_INT8 = 2,
    COMBINE_QUANT_TYPE_FP8 = 3
};

enum CombineQuantSize {
    COMBINE_QUANT_SIZE_NONE = 0,
    COMBINE_QUANT_SIZE_128 = 128,
    COMBINE_QUANT_SIZE_512 = 512
};

// Make CLion HGGC indexing work
#ifdef __CLION_IDE__
#define __HGGC_ARCH__ 150 // NOLINT(*-reserved-identifier)
#define __HGGCCC_RDC__
#define __HGGCCC__
__host__ __device__ __forceinline__ void host_device_printf(const char* format, ...) { __trap(); }
#define printf host_device_printf
#endif

// Remove Torch restrictions
#ifdef __HGGC_NO_HALF_CONVERSIONS__
#undef __HGGC_NO_HALF_CONVERSIONS__
#endif
#ifdef __HGGC_NO_HALF_OPERATORS__
#undef __HGGC_NO_HALF_OPERATORS__
#endif
#ifdef __HGGC_NO_HALF2_OPERATORS__
#undef __HGGC_NO_HALF2_OPERATORS__
#endif
#ifdef __HGGC_NO_BFLOAT16_CONVERSIONS__
#undef __HGGC_NO_BFLOAT16_CONVERSIONS__
#endif
#ifdef __HGGC_NO_BFLOAT162_OPERATORS__
#undef __HGGC_NO_BFLOAT162_OPERATORS__
#endif

#define SIZE_512B 512

#define ALIGN_512B(size) \
   size = ((size + SIZE_512B - 1) / SIZE_512B) * (SIZE_512B);

#define ALIGN_PTR_512B(ptr) do { \
  uintptr_t align_ptr = reinterpret_cast<uintptr_t>(ptr); \
  align_ptr = (align_ptr + SIZE_512B - 1) & ~(SIZE_512B - 1); \
  ptr = reinterpret_cast<void *>(align_ptr); \
} while(0)

#include <hggc_bf16.h>
#include <hggc_fp8.h>
#include <hggc_runtime.h>
#include <hggc.h>

// sailSHMEM (an NVSHMEM port, hence the nvshmem-spelled headers) is only the
// transport of the sailSHMEM legacy backend. This header is included by nearly
// every legacy translation unit -- including the intranode path, which needs none
// of it -- so gate the transport headers on the backend rather than pulling them
// in unconditionally. A GIN build then requires no sailSHMEM installation at all.
// NOTES: <infiniband/mlx5dv.h> is listed here too because the only consumer of the
// verbs types is nvshmem's ibgda layer (`ibgda_device.cuh`), which is itself
// sailSHMEM-only; no DeepEP code references mlx5dv/ibv_ symbols directly.
#ifndef DEEPEP_LEGACY_BACKEND_GIN
#include <nvshmem.h>
#include <nvshmemx.h>
#include <infiniband/mlx5dv.h>
#include <non_abi/device/threadgroup/nvshmemi_common_device_defines.cuh>
#include <device_host_transport/nvshmem_common_ibgda.h>
#include <device_host_transport/nvshmem_common_transport.h>
#endif
