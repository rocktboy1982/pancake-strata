#pragma once
// Included only by STRATA_ENABLE_HIP builds. CUDA builds use NVIDIA headers.
#if defined(_WIN32)
// hip_runtime.h pulls in <windows.h> on Windows: keep its min/max macros and the rarely used APIs out of the engine.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif
#include <cstdlib>
#include <hip/hip_runtime.h>
#include <hip/hip_version.h>
#include "../core/hip_levels.hpp"
// Do not let HIP's legacy macro corrupt libstdc++ attribute names.
#ifdef __noinline__
#undef __noinline__
#endif
#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeMaxSharedMemoryPerBlock
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDevAttrClockRate hipDeviceAttributeClockRate
#define cudaDevAttrMemoryClockRate hipDeviceAttributeMemoryClockRate
#define cudaDevAttrGlobalMemoryBusWidth hipDeviceAttributeMemoryBusWidth
#define cudaDevAttrComputeCapabilityMajor hipDeviceAttributeComputeCapabilityMajor
#define cudaDevAttrComputeCapabilityMinor hipDeviceAttributeComputeCapabilityMinor
#define cudaDevAttrIntegrated hipDeviceAttributeIntegrated
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDeviceGetPCIBusId hipDeviceGetPCIBusId
#define cudaDeviceCanAccessPeer hipDeviceCanAccessPeer
#define cudaDeviceEnablePeerAccess hipDeviceEnablePeerAccess
#define cudaDeviceDisablePeerAccess hipDeviceDisablePeerAccess
#define cudaDeviceProp hipDeviceProp_t
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaDriverGetVersion hipDriverGetVersion
#define cudaErrorNotReady hipErrorNotReady
#define cudaErrorMemoryAllocation hipErrorOutOfMemory
#define cudaErrorPeerAccessAlreadyEnabled hipErrorPeerAccessAlreadyEnabled
#define cudaErrorStreamCaptureUnsupported hipErrorStreamCaptureUnsupported
#define cudaError_t hipError_t
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDestroy hipEventDestroy
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventBlockingSync hipEventBlockingSync
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaEventQuery hipEventQuery
#define cudaEventRecord hipEventRecord
#if (HIP_VERSION_MAJOR > 6) || (HIP_VERSION_MAJOR == 6 && HIP_VERSION_MINOR >= 2)
#define cudaEventRecordWithFlags hipEventRecordWithFlags
#define cudaEventRecordDefault hipEventRecordDefault
#define cudaEventRecordExternal hipEventRecordExternal
#endif
#define cudaEventSynchronize hipEventSynchronize
#define cudaEvent_t hipEvent_t
#define cudaFree hipFree
#if HIP_VERSION_MAJOR < 7
#define cudaFreeHost hipHostFree
#else
#define cudaFreeHost hipFreeHost
#endif
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaFuncAttributePreferredSharedMemoryCarveout hipFuncAttributePreferredSharedMemoryCarveout
#define cudaGetDevice hipGetDevice
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaSetDeviceFlags hipSetDeviceFlags
#define cudaDeviceScheduleAuto hipDeviceScheduleAuto
#define cudaDeviceScheduleSpin hipDeviceScheduleSpin
#define cudaDeviceScheduleYield hipDeviceScheduleYield
#define cudaDeviceScheduleBlockingSync hipDeviceScheduleBlockingSync
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaGetErrorString hipGetErrorString
#define cudaGetLastError hipGetLastError
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cudaGraphExec_t hipGraphExec_t
#define cudaGraphGetNodes hipGraphGetNodes
#define cudaGraphInstantiateWithFlags hipGraphInstantiateWithFlags
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraphUpload hipGraphUpload
#define cudaGraph_t hipGraph_t
#define cudaHostAlloc(...) (::strata::hip_compat::host_alloc(__VA_ARGS__))
#if HIP_VERSION_MAJOR < 7
#define cudaHostAllocDefault hipHostMallocDefault
#define cudaHostAllocMapped hipHostMallocMapped
#define cudaHostAllocPortable hipHostMallocPortable
#else
#define cudaHostAllocDefault hipHostAllocDefault
#define cudaHostAllocMapped hipHostAllocMapped
#define cudaHostAllocPortable hipHostAllocPortable
#endif
#define cudaHostGetDevicePointer(...) (::strata::hip_compat::host_get_device_pointer(__VA_ARGS__))
#define cudaHostRegister hipHostRegister
#define cudaHostRegisterMapped hipHostRegisterMapped
#define cudaHostRegisterPortable hipHostRegisterPortable
#define cudaHostRegisterReadOnly hipHostRegisterReadOnly
#define cudaHostUnregister hipHostUnregister
#define cudaLaunchHostFunc hipLaunchHostFunc
#define cudaMalloc hipMalloc
#define cudaOccupancyMaxActiveBlocksPerMultiprocessor hipOccupancyMaxActiveBlocksPerMultiprocessor
#define cudaMallocHost(...) (::strata::hip_compat::malloc_host(__VA_ARGS__))
#if defined(_WIN32)
// Windows: hipMemGetInfo counts this process's own allocations only, so the desktop's and other programs' share of
// the card is invisible to it, and VRAM sized by it overfills the card (WDDM then moves memory out to system RAM and
// the GPU slows down).  Its free figure is lowered by what Windows' video memory budget for this process withholds
// (src/core/device.cu; STRATA_WDDM_BUDGET=0: hipMemGetInfo as it is).
namespace strata::hip_compat {
hipError_t mem_get_info(size_t* free_bytes, size_t* total_bytes);
}
#define cudaMemGetInfo ::strata::hip_compat::mem_get_info
#elif defined(__linux__)
// Linux: hipMemGetInfo does not count what the desktop holds either.  On an RX 7900 XT that drove a desktop it read
// 20,428 MiB free where the kernel had 17,933 (carrotciallo's figures, ROCm 7), and VRAM sized by it overfills the card.
// Two opt-in switches lower the free figure; neither can raise it, and with neither set it is hipMemGetInfo's:
//   STRATA_VRAM_FREE=device    at most the kernel's figure for the whole card (sysfs mem_info_vram_total - _used)
//   STRATA_VRAM_LIMIT_MIB=N    at most N MiB less what HIP counts as used
// They steer what the engine sizes from free VRAM; they do not make an allocation fail.  A direct hipMemGetInfo call
// (Inkling 2 and Hy4-Flash runners, their guards) and the gfx906 shim are not lowered.  Inline in this header, so that
// the builds without src/core/device.cu (the other model families) link unchanged.
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
namespace strata::hip_compat {
inline bool read_vram_sysfs(const hipDeviceProp_t& p, const char* file, unsigned long long& out) {
    char path[128];
    std::snprintf(path, sizeof path, "/sys/bus/pci/devices/%04x:%02x:%02x.0/%s", p.pciDomainID, p.pciBusID,
                  p.pciDeviceID, file);
    std::FILE* f = std::fopen(path, "r");
    if (f == nullptr) return false;
    const bool ok = std::fscanf(f, "%llu", &out) == 1;
    std::fclose(f);
    return ok;
}

// The whole card's free VRAM; false on an integrated GPU, whose sysfs figure is only the BIOS carve-out.
inline bool card_free_bytes(size_t& out) {
    int device = 0;
    hipDeviceProp_t p{};
    if (hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties(&p, device) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    unsigned long long total = 0, used = 0;
    if (p.integrated || !read_vram_sysfs(p, "mem_info_vram_total", total) ||
        !read_vram_sysfs(p, "mem_info_vram_used", used))
        return false;
    out = total > used ? (size_t) (total - used) : 0;
    return true;
}

// STRATA_VRAM_LIMIT_MIB in bytes; 0: no limit
inline size_t vram_limit_bytes() {
    static const size_t limit = [] {
        const char* v = std::getenv("STRATA_VRAM_LIMIT_MIB");
        if (v == nullptr || *v == '\0') return (size_t) 0;
        char* end = nullptr;
        const long mib = std::strtol(v, &end, 10);
        if (*end == '\0' && mib > 0 && mib <= (1L << 24)) return (size_t) mib << 20;
        std::fprintf(stderr, "strata: STRATA_VRAM_LIMIT_MIB=%s is not a whole number of MiB above 0: no limit\n", v);
        return (size_t) 0;
    }();
    return limit;
}

inline hipError_t mem_get_info(size_t* free_bytes, size_t* total_bytes) {
    const hipError_t e = hipMemGetInfo(free_bytes, total_bytes);
    static const bool device_wide = [] {
        const char* v = std::getenv("STRATA_VRAM_FREE");
        return v != nullptr && std::strcmp(v, "device") == 0;
    }();
    const size_t limit = vram_limit_bytes();
    if (e != hipSuccess || free_bytes == nullptr || total_bytes == nullptr || (!device_wide && limit == 0)) return e;
    const size_t hip_free = *free_bytes;
    const size_t held = *total_bytes > hip_free ? *total_bytes - hip_free : 0;
    size_t card_free = 0;
    const bool got = device_wide && card_free_bytes(card_free);
    if (got) *free_bytes = std::min(*free_bytes, card_free);
    if (limit != 0) *free_bytes = std::min(*free_bytes, limit > held ? limit - held : (size_t) 0);
    static std::atomic<bool> said{false};
    if (!said.exchange(true)) {
        std::fprintf(stderr, "strata: free VRAM is counted as %llu MiB (HIP: %llu MiB", (unsigned long long) (*free_bytes >> 20),
                     (unsigned long long) (hip_free >> 20));
        if (got) std::fprintf(stderr, "; STRATA_VRAM_FREE=device, the whole card: %llu MiB", (unsigned long long) (card_free >> 20));
        else if (device_wide) std::fprintf(stderr, "; STRATA_VRAM_FREE=device: the kernel's figure was not read");
        if (limit != 0) std::fprintf(stderr, "; STRATA_VRAM_LIMIT_MIB: %llu", (unsigned long long) (limit >> 20));
        std::fprintf(stderr, ")\n");
    }
    return e;
}
}  // namespace strata::hip_compat
#define cudaMemGetInfo ::strata::hip_compat::mem_get_info
#else
#define cudaMemGetInfo hipMemGetInfo
#endif
#define cudaMemcpy hipMemcpy
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyPeerAsync hipMemcpyPeerAsync
#define cudaMemcpyPeer hipMemcpyPeer
#define cudaMemcpyDefault hipMemcpyDefault
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaPeekAtLastError hipPeekAtLastError
#define cudaRuntimeGetVersion hipRuntimeGetVersion
#define cudaSetDevice hipSetDevice
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaStreamCaptureModeGlobal hipStreamCaptureModeGlobal
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaErrorNoKernelImageForDevice hipErrorNoBinaryForGpu
#ifndef CUDART_CB
#define CUDART_CB
#endif
#define cudaStreamCaptureStatus hipStreamCaptureStatus
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#define cudaStreamCreate hipStreamCreate
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamIsCapturing hipStreamIsCapturing
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamQuery hipStreamQuery
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaStream_t hipStream_t
#define cudaSuccess hipSuccess

namespace strata::hip_compat {
inline bool mapped_coherent_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HIP_MAPPED_COHERENT");
        return !(v != nullptr && v[0] == '0');
    }();
    return on;
}
template <typename T>
inline hipError_t host_alloc(T** pointer, size_t bytes, unsigned int flags = cudaHostAllocDefault) {
#if defined(_WIN32)
    // Windows WDDM: hipHostMallocMapped without hipHostMallocCoherent allocates cached host pages
    // whose CPU writes and GPU PCIe reads/atomics do not snoop each other, causing doorbell hangs
    // and stale y_miss reads.  STRATA_HIP_MAPPED_COHERENT=0 restores plain flags for diagnostics.
    if ((flags & cudaHostAllocMapped) != 0u && mapped_coherent_enabled()) {
        flags |= hipHostMallocCoherent;
    }
#endif
    return hipHostMalloc(reinterpret_cast<void**>(pointer), bytes, flags);
}
// CUDA's runtime API takes any T** here; HIP's C signature takes void** only.
template <typename T>
inline hipError_t host_get_device_pointer(T** device_pointer, void* host_pointer, unsigned int flags) {
    return hipHostGetDevicePointer(reinterpret_cast<void**>(device_pointer), host_pointer, flags);
}
template <typename T>
inline hipError_t malloc_host(T** pointer, size_t bytes) {
    return hipHostMalloc(reinterpret_cast<void**>(pointer), bytes, hipHostMallocDefault);
}
}  // namespace strata::hip_compat

#ifndef STRATA_HIP_SHIM_INLINE_FUNCS
#define STRATA_HIP_SHIM_INLINE_FUNCS
template <typename Kernel>
inline hipError_t cudaFuncSetAttribute(Kernel kernel, hipFuncAttribute attribute, int value) {
    return hipFuncSetAttribute(reinterpret_cast<const void*>(kernel), attribute, value);
}
// Every graph of a HIP engine is instantiated here, so this is where its branches get the shape that one hardware queue needs (hip_levels.hpp; off = no change)
inline hipError_t cudaGraphInstantiate(hipGraphExec_t* exec, hipGraph_t graph, unsigned long long flags) {
    const hipError_t e = strata::core::hip_levels::relink(graph);
    return e != hipSuccess ? e : hipGraphInstantiateWithFlags(exec, graph, flags);
}
inline hipError_t cudaGraphInstantiate(hipGraphExec_t* exec, hipGraph_t graph,
                                     hipGraphNode_t* error, char* log, size_t size) {
    const hipError_t e = strata::core::hip_levels::relink(graph);
    return e != hipSuccess ? e : hipGraphInstantiate(exec, graph, error, log, size);
}
#endif
#define __trap() __builtin_trap()   // the compiled-out sm_80 paths (never selected on AMD)
#define cudaMemcpyToSymbol(symbol, ...) hipMemcpyToSymbol(HIP_SYMBOL(symbol), __VA_ARGS__)
#define cudaMemcpyFromSymbol(dst, symbol, ...) hipMemcpyFromSymbol(dst, HIP_SYMBOL(symbol), __VA_ARGS__)

#include "permlane_pin.hpp"   // ROCm 6.3 to 7.1.1 only
#include "intrinsics.hpp"
