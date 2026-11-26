#pragma once

#include <hggc.h>
#include <deep_ep/common/exception.cuh>

// #include "lazy_driver.hpp"

namespace deep_ep::shared_memory {

union MemHandleInner {
    hggcIpcMemHandle_t hggc_ipc_mem_handle;
    HGmemFabricHandle hg_mem_fabric_handle;
};

struct MemHandle {
    MemHandleInner inner;
    size_t size;
};

constexpr size_t HANDLE_SIZE = sizeof(MemHandle);

class SharedMemoryAllocator {
public:
    SharedMemoryAllocator(bool use_fabric);
    void malloc(void** ptr, size_t size);
    void free(void* ptr);
    void get_mem_handle(MemHandle* mem_handle, void* ptr);
    void open_mem_handle(void** ptr, MemHandle* mem_handle);
    void close_mem_handle(void* ptr);

private:
    bool use_fabric;
};

void hg_mem_set_access_all(void* ptr, size_t size) {
    int device_count;
    HGGC_CHECK(hggcGetDeviceCount(&device_count));

    HGmemAccessDesc access_desc[device_count];
    for (int idx = 0; idx < device_count; ++idx) {
        access_desc[idx].location.type = HG_MEM_LOCATION_TYPE_DEVICE;
        access_desc[idx].location.id = idx;
        access_desc[idx].flags = HG_MEM_ACCESS_FLAGS_PROT_READWRITE;
    }

    HG_CHECK(hgMemSetAccess((HGdeviceptr)ptr, size, access_desc, device_count));
}

void hg_mem_free(void* ptr) {
    HGmemGenericAllocationHandle handle;
    HG_CHECK(hgMemRetainAllocationHandle(&handle, ptr));

    size_t size = 0;
    HG_CHECK(hgMemGetAddressRange(NULL, &size, (HGdeviceptr)ptr));

    HG_CHECK(hgMemUnmap((HGdeviceptr)ptr, size));
    HG_CHECK(hgMemAddressFree((HGdeviceptr)ptr, size));
    HG_CHECK(hgMemRelease(handle));
}

size_t get_size_align_to_granularity(size_t size_raw, size_t granularity) {
    size_t size = (size_raw + granularity - 1) & ~(granularity - 1);
    if (size == 0)
        size = granularity;
    return size;
}
SharedMemoryAllocator::SharedMemoryAllocator(bool use_fabric) : use_fabric(use_fabric) {}

void SharedMemoryAllocator::malloc(void** ptr, size_t size_raw) {
    if (use_fabric) {
        HGdevice device;
        HG_CHECK(hgCtxGetDevice(&device));

        HGmemAllocationProp prop = {};
        prop.type = HG_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = HG_MEM_LOCATION_TYPE_DEVICE;
        prop.requestedHandleTypes = HG_MEM_HANDLE_TYPE_FABRIC;
        prop.location.id = device;

        size_t granularity = 0;
        HG_CHECK(hgMemGetAllocationGranularity(&granularity, &prop, HG_MEM_ALLOC_GRANULARITY_MINIMUM));

        size_t size = get_size_align_to_granularity(size_raw, granularity);

        HGmemGenericAllocationHandle handle;
        HG_CHECK(hgMemCreate(&handle, size, &prop, 0));

        HG_CHECK(hgMemAddressReserve((HGdeviceptr*)ptr, size, granularity, 0, 0));
        HG_CHECK(hgMemMap((HGdeviceptr)*ptr, size, 0, handle, 0));
        hg_mem_set_access_all(*ptr, size);
    } else {
        HGGC_CHECK(hggcMalloc(ptr, size_raw));
    }
}

void SharedMemoryAllocator::free(void* ptr) {
    if (use_fabric) {
        hg_mem_free(ptr);
    } else {
        HGGC_CHECK(hggcFree(ptr));
    }
}

void SharedMemoryAllocator::get_mem_handle(MemHandle* mem_handle, void* ptr) {
    size_t size = 0;
    HG_CHECK(hgMemGetAddressRange(NULL, &size, (HGdeviceptr)ptr));

    mem_handle->size = size;

    if (use_fabric) {
        HGmemGenericAllocationHandle handle;
        HG_CHECK(hgMemRetainAllocationHandle(&handle, ptr));

        HG_CHECK(hgMemExportToShareableHandle(&mem_handle->inner.hg_mem_fabric_handle, handle, HG_MEM_HANDLE_TYPE_FABRIC, 0));
    } else {
        HGGC_CHECK(hggcIpcGetMemHandle(&mem_handle->inner.hggc_ipc_mem_handle, ptr));
    }
}

void SharedMemoryAllocator::open_mem_handle(void** ptr, MemHandle* mem_handle) {
    if (use_fabric) {
        size_t size = mem_handle->size;

        HGmemGenericAllocationHandle handle;
        HG_CHECK(hgMemImportFromShareableHandle(&handle, &mem_handle->inner.hg_mem_fabric_handle, HG_MEM_HANDLE_TYPE_FABRIC));

        HG_CHECK(hgMemAddressReserve((HGdeviceptr*)ptr, size, 0, 0, 0));
        HG_CHECK(hgMemMap((HGdeviceptr)*ptr, size, 0, handle, 0));
        hg_mem_set_access_all(*ptr, size);
    } else {
        HGGC_CHECK(hggcIpcOpenMemHandle(ptr, mem_handle->inner.hggc_ipc_mem_handle, hggcIpcMemLazyEnablePeerAccess));
    }
}

void SharedMemoryAllocator::close_mem_handle(void* ptr) {
    if (use_fabric) {
        hg_mem_free(ptr);
    } else {
        HGGC_CHECK(hggcIpcCloseMemHandle(ptr));
    }
}

}  // namespace deep_ep::shared_memory
