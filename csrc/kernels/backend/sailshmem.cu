#include <cstring>
#include <optional>
#include <vector>

#include <deep_ep/common/exception.cuh>
#include <deep_ep/legacy/common/configs.cuh>
#include <deep_ep/legacy/common/ibgda_device.cuh>

namespace deep_ep::sailshmem {

// Prepare RQEs for LL WRITE_IMM terminal notifications on remote EIC QPs.
// Dispatch by each QP's final data path; MLX5 requires no receive preparation.
__global__ void init_ibgda_recv_queues() {
#ifdef __HGGC_ARCH__
    if (!nvshmemi_device_state_d.ibgda_is_initialized)
        return;

    const int peer = static_cast<int>(blockIdx.x);
    if (peer == nvshmemi_device_state_d.mype || peer >= nvshmemi_device_state_d.npes)
        return;

    auto* state = legacy::ibgda_get_state();
    const int rcs_per_peer = state->num_rc_per_pe * state->num_devices_initialized;
    const int warp_id = static_cast<int>(threadIdx.x) / WARP_SIZE;
    const int num_warps = static_cast<int>(blockDim.x) / WARP_SIZE;

    for (int qp_id = warp_id; qp_id < rcs_per_peer; qp_id += num_warps) {
        auto* qp = legacy::ibgda_get_rc(peer, qp_id);
        legacy::sailshmemi_ibgda_init_recv_queue(qp);
    }
#endif
}

// QP protocol/device layout is final after SailSHMEM init and immutable until
// finalize. Recompute on each init; inspect actual QP paths rather than provider hints.
static int cpu_ll_single_device_path = QP_DATA_PATH_INVALID;
static bool cpu_low_latency_mode = false;
int ll_single_device_path() { return cpu_ll_single_device_path; }

__global__ void query_ll_single_device_path(int* output) {
#ifdef __HGGC_ARCH__
    int result = legacy::ibgda_single_device_qp_path(
        nvshmemi_device_state_d.ibgda_is_initialized,
        nvshmemi_device_state_d.mype, nvshmemi_device_state_d.npes);
    *output = result;
#endif
}

__global__ void check_ll_buffer_keys(const void* ptr, size_t size, int* output) {
#ifdef __HGGC_ARCH__
    // With networking disabled, LL uses only P2P and never looks up RDMA keys.
    *output = !nvshmemi_device_state_d.ibgda_is_initialized ||
        legacy::ibgda_ll_buffer_uses_const_lkeys(reinterpret_cast<uint64_t>(ptr), size);
#endif
}

nvshmem_team_t cpu_rdma_team = NVSHMEM_TEAM_INVALID;
nvshmem_team_config_t cpu_rdma_team_config;

std::vector<uint8_t> get_unique_id() {
    nvshmemx_uniqueid_t unique_id;
    nvshmemx_get_uniqueid(&unique_id);
    std::vector<uint8_t> result(sizeof(nvshmemx_uniqueid_t));
    std::memcpy(result.data(), &unique_id, sizeof(nvshmemx_uniqueid_t));
    return result;
}

int init(const std::vector<uint8_t> &root_unique_id_val,
         const int& rank,
         const int& local_ranks,
         const int& num_ranks,
         const bool& low_latency_mode) {
    cpu_ll_single_device_path = QP_DATA_PATH_INVALID;
    cpu_low_latency_mode = low_latency_mode;
    nvshmemx_uniqueid_t root_unique_id;
    nvshmemx_init_attr_t attr;
    std::memcpy(&root_unique_id, root_unique_id_val.data(), sizeof(nvshmemx_uniqueid_t));
    nvshmemx_set_attr_uniqueid_args(rank, num_ranks, &root_unique_id, &attr);
    nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &attr);

    // Create sub-RDMA teams
    // NOTES: if `num_ranks <= NUM_MAX_NVL_PEERS` then only low-latency kernels are used
    if (low_latency_mode and num_ranks > local_ranks) {
        EP_HOST_ASSERT(cpu_rdma_team == NVSHMEM_TEAM_INVALID);
        EP_HOST_ASSERT(num_ranks % local_ranks == 0);
        EP_HOST_ASSERT(nvshmem_team_split_strided(NVSHMEM_TEAM_WORLD, rank % local_ranks, local_ranks,
                                                  num_ranks / local_ranks, &cpu_rdma_team_config, 0, &cpu_rdma_team) == 0);
        EP_HOST_ASSERT(cpu_rdma_team != NVSHMEM_TEAM_INVALID);
    }

    if (low_latency_mode) {
        int* gpu_ll_single_device_path = nullptr;
        HGGC_CHECK(hggcMalloc(&gpu_ll_single_device_path, sizeof(int)));
        query_ll_single_device_path<<<1, 1>>>(gpu_ll_single_device_path);
        HGGC_CHECK(hggcGetLastError());
        HGGC_CHECK(hggcMemcpy(&cpu_ll_single_device_path, gpu_ll_single_device_path, sizeof(int),
                              hggcMemcpyDeviceToHost));
        HGGC_CHECK(hggcFree(gpu_ll_single_device_path));
        EP_HOST_ASSERT_MSG(cpu_ll_single_device_path >= 0,
                           "DeepEP LL requires GPU-resident NIC queues, one RDMA device per PE and valid RC QPs");
    }

    // Validate the QP layout before receive preparation or any LL kernel uses it.
    // Avoid a launch when no remote QP needs WRITE_IMM reception.
    if (low_latency_mode && sailshmemx_ibgda_has_write_imm_recv_qps()) {
        constexpr int kNumRecvQueueInitThreads = 128;
        init_ibgda_recv_queues<<<num_ranks, kNumRecvQueueInitThreads>>>();
        HGGC_CHECK(hggcGetLastError());
        HGGC_CHECK(hggcDeviceSynchronize());
    }

    nvshmem_barrier_all();
    return nvshmem_my_pe();
}

void* alloc(const size_t& size, const size_t& alignment) {
    void* ptr = nvshmem_align(alignment, size);
    if (cpu_low_latency_mode && size > 0) {
        EP_HOST_ASSERT(ptr != nullptr);
        // Only the validated, uniform EIC QP path enables global lkey lookup.
        // Other paths keep the original allocation-time constant-table check.
        if (cpu_ll_single_device_path == QP_DATA_PATH_EIC)
            return ptr;
        int valid = 0;
        int* valid_d = nullptr;
        HGGC_CHECK(hggcMalloc(&valid_d, sizeof(int)));
        check_ll_buffer_keys<<<1, 1>>>(ptr, size, valid_d);
        HGGC_CHECK(hggcGetLastError());
        HGGC_CHECK(hggcMemcpy(&valid, valid_d, sizeof(int), hggcMemcpyDeviceToHost));
        HGGC_CHECK(hggcFree(valid_d));
        EP_HOST_ASSERT_MSG(valid,
                           "DeepEP LL buffer exceeds local-key constant table address coverage");
    }
    return ptr;
}

void free(void* ptr) {
    nvshmem_free(ptr);
}

void barrier() {
    nvshmem_barrier_all();
}

void finalize() {
    cpu_ll_single_device_path = QP_DATA_PATH_INVALID;
    cpu_low_latency_mode = false;
    if (cpu_rdma_team != NVSHMEM_TEAM_INVALID) {
        nvshmem_team_destroy(cpu_rdma_team);
        cpu_rdma_team = NVSHMEM_TEAM_INVALID;
    }
    nvshmem_finalize();
}

}  // namespace deep_ep::sailshmem
