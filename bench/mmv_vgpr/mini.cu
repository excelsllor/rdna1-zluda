// Mini-experiment: does the 2nd __launch_bounds__ argument cap VGPR on this clang,
// and what else does?
// The body keeps 96 values live across the loop back edge, so the natural pressure
// (~100 VGPR) exceeds every budget we test: whatever VGPR count comes out is the
// cap the compiler was given, not the pressure it wanted.
#include <cstdint>
#include <hip/hip_runtime.h>

#define NREGS 96

#define BODY                                                                          \
    {                                                                                 \
        const int tid = threadIdx.x;                                                  \
        float a[NREGS];                                                               \
        _Pragma("unroll")                                                             \
        for (int i = 0; i < NREGS; ++i) a[i] = src[tid + i];                           \
        for (int it = 0; it < n; ++it) {                                              \
            _Pragma("unroll")                                                         \
            for (int i = 0; i < NREGS; ++i)                                            \
                a[i] = a[i] * a[(i + 1) % NREGS] + a[(i + 7) % NREGS];                 \
        }                                                                             \
        float s = 0.0f;                                                               \
        _Pragma("unroll")                                                             \
        for (int i = 0; i < NREGS; ++i) s += a[i];                                     \
        dst[tid] = s;                                                                 \
    }

__global__ void k_plain(const float * __restrict__ src, float * __restrict__ dst, int n) BODY

__global__ void __launch_bounds__(128, 4)  k_lb4 (const float * __restrict__ src, float * __restrict__ dst, int n) BODY
__global__ void __launch_bounds__(128, 8)  k_lb8 (const float * __restrict__ src, float * __restrict__ dst, int n) BODY
__global__ void __launch_bounds__(128, 12) k_lb12(const float * __restrict__ src, float * __restrict__ dst, int n) BODY
__global__ void __launch_bounds__(128, 16) k_lb16(const float * __restrict__ src, float * __restrict__ dst, int n) BODY
__global__ void __launch_bounds__(128, 20) k_lb20(const float * __restrict__ src, float * __restrict__ dst, int n) BODY

// one-argument form: only max threads, no waves request
__global__ void __launch_bounds__(128) k_lbmax(const float * __restrict__ src, float * __restrict__ dst, int n) BODY

// attribute form
__global__ void __attribute__((amdgpu_waves_per_eu(16, 16)))
k_wpe16(const float * __restrict__ src, float * __restrict__ dst, int n) BODY
