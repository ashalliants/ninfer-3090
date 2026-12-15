#pragma once

// Adapted from Infernix a3edb450 src/core/cuda_vmm.h (Apache-2.0).
// Modified for NInfer-3090: NInfer's namespace.

// Internal helpers over the CUDA driver's virtual memory management (cuMemCreate / cuMemMap):
// shared by EvictableWeightPool and VmmArena. Device-resident pinned allocations with
// read-write access for one device.

#include <cuda.h>

#include <cstddef>
#include <mutex>
#include <stdexcept>
#include <string>

namespace ninfer::vmm {

inline void check(CUresult result, const char* expr) {
    if (result == CUDA_SUCCESS) { return; }
    const char* name = nullptr;
    (void)cuGetErrorName(result, &name);
    throw std::runtime_error(std::string(expr) + " failed: " + (name != nullptr ? name : "unknown CUresult"));
}

inline void ensure_driver_initialized() {
    static std::once_flag once;
    std::call_once(once, [] { check(cuInit(0), "cuInit(0)"); });
}

inline bool supported(int device) {
    ensure_driver_initialized();
    CUdevice handle = 0;
    if (cuDeviceGet(&handle, device) != CUDA_SUCCESS) { return false; }
    int value = 0;
    if (cuDeviceGetAttribute(&value, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, handle) !=
        CUDA_SUCCESS) {
        return false;
    }
    return value != 0;
}

inline CUmemAllocationProp device_prop(int device) {
    CUmemAllocationProp prop{};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = device;
    return prop;
}

inline std::size_t granularity(int device) {
    ensure_driver_initialized();
    const CUmemAllocationProp prop = device_prop(device);
    std::size_t bytes              = 0;
    check(cuMemGetAllocationGranularity(&bytes, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
          "cuMemGetAllocationGranularity");
    return bytes;
}

// A result that means "no memory or residency right now": a refused grow, not a fatal error. Under
// Windows WDDM, mapping past this process's video-memory budget makes the OS evict other
// allocations; when a device-memory query (cudaMemGetInfo) runs on another thread meanwhile, the
// driver returns CUDA_ERROR_NOT_READY from cuMemSetAccess instead of waiting (reproduced on an RTX
// 3090, driver 616.64). The caller treats it as an out-of-memory refusal.
inline bool grow_refused(CUresult result) {
    return result == CUDA_ERROR_OUT_OF_MEMORY || result == CUDA_ERROR_NOT_READY;
}

// The raw result, so a caller can treat a refusal for lack of memory as a failed grow.
inline CUresult try_set_access(CUdeviceptr va, std::size_t bytes, int device) {
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id   = device;
    access.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    return cuMemSetAccess(va, bytes, &access, 1);
}

inline void set_access(CUdeviceptr va, std::size_t bytes, int device) {
    check(try_set_access(va, bytes, device), "cuMemSetAccess");
}

// The driver calls VmmRegion makes to create, map, grant, unmap and release its physical pieces.
// Production always uses the real driver; this table exists so a fault-injection test can make one
// of them fail on demand (ScopedDriverOps) and check that the region's failure paths leave nothing
// mapped or allocated behind. Not thread-safe to swap: a test swaps it while no region is in use.
struct DriverOps {
    CUresult (*mem_create)(CUmemGenericAllocationHandle* handle, std::size_t bytes,
                           const CUmemAllocationProp* prop, unsigned long long flags);
    CUresult (*mem_map)(CUdeviceptr va, std::size_t bytes, std::size_t offset,
                        CUmemGenericAllocationHandle handle, unsigned long long flags);
    CUresult (*mem_set_access)(CUdeviceptr va, std::size_t bytes, const CUmemAccessDesc* desc,
                               std::size_t count);
    CUresult (*mem_unmap)(CUdeviceptr va, std::size_t bytes);
    CUresult (*mem_release)(CUmemGenericAllocationHandle handle);
};

inline DriverOps real_driver_ops() noexcept {
    return DriverOps{
        .mem_create =
            [](CUmemGenericAllocationHandle* handle, std::size_t bytes,
               const CUmemAllocationProp* prop,
               unsigned long long flags) { return cuMemCreate(handle, bytes, prop, flags); },
        .mem_map =
            [](CUdeviceptr va, std::size_t bytes, std::size_t offset,
               CUmemGenericAllocationHandle handle,
               unsigned long long flags) { return cuMemMap(va, bytes, offset, handle, flags); },
        .mem_set_access = [](CUdeviceptr va, std::size_t bytes, const CUmemAccessDesc* desc,
                             std::size_t count) { return cuMemSetAccess(va, bytes, desc, count); },
        .mem_unmap      = [](CUdeviceptr va, std::size_t bytes) { return cuMemUnmap(va, bytes); },
        .mem_release    = [](CUmemGenericAllocationHandle handle) { return cuMemRelease(handle); },
    };
}

inline DriverOps& driver_ops() noexcept {
    static DriverOps ops = real_driver_ops();
    return ops;
}

// Installs `ops` for its lifetime and puts the previous table back.
class ScopedDriverOps {
public:
    explicit ScopedDriverOps(const DriverOps& ops) noexcept : previous_(driver_ops()) {
        driver_ops() = ops;
    }

    ~ScopedDriverOps() { driver_ops() = previous_; }

    ScopedDriverOps(const ScopedDriverOps&)            = delete;
    ScopedDriverOps& operator=(const ScopedDriverOps&) = delete;

private:
    DriverOps previous_;
};

} // namespace ninfer::vmm
