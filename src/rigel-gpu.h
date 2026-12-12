// rigel-gpu.h -- the CUDA runtime calls of the paged MoE runtime, on NVIDIA (CUDA) or AMD (HIP).
//
// The runtime is written against the CUDA runtime API. With RIGEL_HIP (set by CMake when GGML_HIP is on) the same
// names map to HIP, the way ggml's own HIP build maps them (ggml/src/ggml-cuda/vendors/hip.h).
#pragma once

#if defined(RIGEL_HIP)

#include <hip/hip_runtime.h>

#define cudaError_t                    hipError_t
#define cudaSuccess                    hipSuccess
#define cudaErrorNotReady              hipErrorNotReady
#define cudaGetErrorString             hipGetErrorString
#define cudaGetDevice                  hipGetDevice
#define cudaSetDevice                  hipSetDevice
#define cudaMemGetInfo                 hipMemGetInfo

#define cudaStream_t                   hipStream_t
#define cudaStreamNonBlocking          hipStreamNonBlocking
#define cudaStreamCreateWithFlags      hipStreamCreateWithFlags
#define cudaStreamDestroy              hipStreamDestroy
#define cudaStreamSynchronize          hipStreamSynchronize
#define cudaStreamWaitEvent            hipStreamWaitEvent
#define cudaStreamIsCapturing          hipStreamIsCapturing
#define cudaStreamCaptureStatus        hipStreamCaptureStatus
#define cudaStreamCaptureStatusNone    hipStreamCaptureStatusNone
#define cudaStreamCaptureStatusActive  hipStreamCaptureStatusActive

#define cudaEvent_t                    hipEvent_t
#define cudaEventCreate                hipEventCreate
#define cudaEventCreateWithFlags       hipEventCreateWithFlags
#define cudaEventDisableTiming         hipEventDisableTiming
#define cudaEventDestroy               hipEventDestroy
#define cudaEventRecord                hipEventRecord
#define cudaEventQuery                 hipEventQuery
#define cudaEventSynchronize           hipEventSynchronize
#define cudaEventElapsedTime           hipEventElapsedTime

#define cudaMalloc                     hipMalloc
#define cudaFree                       hipFree
#define cudaMemset                     hipMemset
#define cudaMemsetAsync                hipMemsetAsync
#define cudaMemcpy                     hipMemcpy
#define cudaMemcpyAsync                hipMemcpyAsync
#define cudaMemcpy2DAsync              hipMemcpy2DAsync
#define cudaMemcpyHostToDevice         hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost         hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice       hipMemcpyDeviceToDevice

// Pinned host memory. Memory the GPU reads while the host writes it (the doorbells) must be coherent on AMD, so
// mapped allocations are also made coherent (fine-grained) rather than left to the default.
#define cudaHostAlloc(p, n, f)         hipHostMalloc((p), (n), (f))
#define cudaFreeHost                   hipHostFree
#define cudaHostAllocDefault           hipHostMallocDefault
#define cudaHostAllocPortable          hipHostMallocPortable
#define cudaHostAllocMapped            (hipHostMallocMapped | hipHostMallocCoherent)
#define cudaHostAllocWriteCombined     hipHostMallocWriteCombined
#define cudaHostGetDevicePointer       hipHostGetDevicePointer
#define cudaHostRegister               hipHostRegister
#define cudaHostRegisterDefault        hipHostRegisterDefault
#define cudaHostUnregister             hipHostUnregister

#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC__)
// Warp shuffles: HIP's *_sync forms want a 64-bit mask; the runtime always passes a full 32-lane mask.
#define __shfl_down_sync(mask, ...) __shfl_down(__VA_ARGS__)
#define __shfl_xor_sync(mask, ...)  __shfl_xor(__VA_ARGS__)
#define __shfl_sync(mask, ...)      __shfl(__VA_ARGS__)
#endif

#elif defined(RIGEL_CPU)

// No GPU: a CPU-only build. The paged MoE runtime is never switched on here (moe_direct_io is refused in llama-context.cpp),
// so these host stand-ins only let the shared code compile. Streams and events are inert; copies are plain memcpy.
#include <cstdlib>
#include <cstring>

typedef int   cudaError_t;
typedef void * cudaStream_t;
typedef void * cudaEvent_t;
enum { cudaSuccess = 0, cudaErrorNotReady = 600 };
enum { cudaStreamNonBlocking = 1, cudaEventDisableTiming = 2, cudaHostAllocDefault = 0, cudaHostRegisterDefault = 0 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone = 0, cudaStreamCaptureStatusActive = 1 };

static inline const char * cudaGetErrorString(cudaError_t) { return "no GPU in this build"; }
static inline cudaError_t cudaGetDevice(int * d) { if (d) *d = 0; return cudaSuccess; }
static inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
static inline cudaError_t cudaMemGetInfo(size_t * f, size_t * t) { if (f) *f = 0; if (t) *t = 0; return cudaSuccess; }
static inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t * s, unsigned) { *s = nullptr; return cudaSuccess; }
static inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
static inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
static inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned = 0) { return cudaSuccess; }
static inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus * st) { if (st) *st = cudaStreamCaptureStatusNone; return cudaSuccess; }
static inline cudaError_t cudaEventCreate(cudaEvent_t * e) { *e = nullptr; return cudaSuccess; }
static inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t * e, unsigned) { *e = nullptr; return cudaSuccess; }
static inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
static inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t = nullptr) { return cudaSuccess; }
static inline cudaError_t cudaEventQuery(cudaEvent_t) { return cudaSuccess; }
static inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
static inline cudaError_t cudaEventElapsedTime(float * ms, cudaEvent_t, cudaEvent_t) { if (ms) *ms = 0.0f; return cudaSuccess; }
template <typename T> static inline cudaError_t cudaMalloc(T ** p, size_t n) { *p = (T *) std::malloc(n); return *p ? cudaSuccess : 2; }
static inline cudaError_t cudaFree(void * p) { std::free(p); return cudaSuccess; }
static inline cudaError_t cudaMemset(void * p, int v, size_t n) { std::memset(p, v, n); return cudaSuccess; }
static inline cudaError_t cudaMemsetAsync(void * p, int v, size_t n, cudaStream_t = nullptr) { std::memset(p, v, n); return cudaSuccess; }
static inline cudaError_t cudaMemcpy(void * d, const void * s, size_t n, cudaMemcpyKind) { std::memcpy(d, s, n); return cudaSuccess; }
static inline cudaError_t cudaMemcpyAsync(void * d, const void * s, size_t n, cudaMemcpyKind, cudaStream_t = nullptr) { std::memcpy(d, s, n); return cudaSuccess; }
template <typename T> static inline cudaError_t cudaHostAlloc(T ** p, size_t n, unsigned) { *p = (T *) std::malloc(n); return *p ? cudaSuccess : 2; }
static inline cudaError_t cudaFreeHost(void * p) { std::free(p); return cudaSuccess; }
static inline cudaError_t cudaMemcpy2DAsync(void * d, size_t dpitch, const void * s, size_t spitch, size_t width, size_t height, cudaMemcpyKind, cudaStream_t = nullptr) {
    for (size_t i = 0; i < height; i++) std::memcpy((char *) d + i * dpitch, (const char *) s + i * spitch, width);
    return cudaSuccess;
}
static inline cudaError_t cudaHostRegister(void *, size_t, unsigned) { return cudaSuccess; }
static inline cudaError_t cudaHostUnregister(void *) { return cudaSuccess; }

#else

#include <cuda_runtime.h>

#endif
