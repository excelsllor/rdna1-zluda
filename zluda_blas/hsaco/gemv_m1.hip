// M==1 GEMV kernels for ZLUDA's cuBLAS fast path (gfx1010 / wave32).
//
// y[row * inc_y] = alpha * sum_i w[row * ldw + i] * x[i] + beta * y[row * inc_y]
//
//   * w   - n rows, each `k` contiguous elements, row stride `ldw`
//   * x   - `k` contiguous elements
//   * y   - `n` elements, element stride `inc_y` (== ldc of the cublas call)
//   * 16B-aligned w/x, ldw % (16 / sizeof(T)) == 0, k % (16 / sizeof(T)) == 0
//
// Three variants by rows-per-block (BLOCK=256 fixed):
//   * _r8: 32 threads (one warp) per row  -> small K (<= 1024)
//   * _r4: 64 threads (two warps) per row -> K ~ 1k..3k
//   * _r2: 128 threads per row            -> large K
// One block per row (the naive variant) spends too much on the block-wide tree
// reduction when K is small: for N=151936, K=896 it only reached ~108 GB/s.
// Rows-per-block cuts the grid by 2-8x and uses warp shuffles + a tiny shared
// reduce, which is what the tuned bench/gemv_kernel/gemv_hip.cpp does.
//
// Build with tools/build-gemv-hsaco.cmd (see docs/PLAN_GEMV_INTEGRATION.md §7):
// clang --cuda-device-only -nogpulib, then clang-offload-bundler --unbundle to
// strip the __CLANG_OFFLOAD_BUNDLE__ container down to the gfx1010 code object.
#include <hip/hip_runtime.h>

#define BLOCK 256

__device__ __forceinline__ float dot8_f16(uint4 a, uint4 b) {
    const _Float16* ah = reinterpret_cast<const _Float16*>(&a);
    const _Float16* bh = reinterpret_cast<const _Float16*>(&b);
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc += (float)ah[j] * (float)bh[j];
    return acc;
}

__device__ __forceinline__ float dot8_bf16(uint4 a, uint4 b) {
    const __bf16* ah = reinterpret_cast<const __bf16*>(&a);
    const __bf16* bh = reinterpret_cast<const __bf16*>(&b);
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc += (float)ah[j] * (float)bh[j];
    return acc;
}

__device__ __forceinline__ float dot4_f32(uint4 a, uint4 b) {
    const float* af = reinterpret_cast<const float*>(&a);
    const float* bf = reinterpret_cast<const float*>(&b);
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) acc += af[j] * bf[j];
    return acc;
}

template <typename T>
__device__ __forceinline__ float dotv(uint4 a, uint4 b);
template <>
__device__ __forceinline__ float dotv<_Float16>(uint4 a, uint4 b) { return dot8_f16(a, b); }
template <>
__device__ __forceinline__ float dotv<__bf16>(uint4 a, uint4 b) { return dot8_bf16(a, b); }
template <>
__device__ __forceinline__ float dotv<float>(uint4 a, uint4 b) { return dot4_f32(a, b); }

template <typename T>
__device__ __forceinline__ void write_out(T* y, int row, int inc_y, float acc,
                                          float alpha, float beta, int has_beta) {
    float out = alpha * acc;
    if (has_beta && beta != 0.f) out += beta * (float)y[(long)row * (long)inc_y];
    y[(long)row * (long)inc_y] = (T)out;
}

// ROWS weight rows per block; TPR = BLOCK / ROWS threads (multiple of 32) per row.
// All threads of the block reach __syncthreads() even when `row >= n`.
template <typename T, int ROWS>
__device__ __forceinline__ void gemv_rows_body(const T* __restrict__ w,
                                               const T* __restrict__ x,
                                               T* __restrict__ y,
                                               int n, int k, int ldw, int inc_y,
                                               float alpha, float beta, int has_beta) {
    constexpr int TPR = BLOCK / ROWS;
    constexpr int VW = (sizeof(T) == 4) ? 4 : 8;

    const int tid = threadIdx.x % TPR;
    const int r = threadIdx.x / TPR;
    const int row = blockIdx.x * ROWS + r;
    const bool active = row < n;

    const int kvec = k / VW;
    const uint4* wrow = reinterpret_cast<const uint4*>(w + (long)row * (long)ldw);
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    float acc = 0.f;
    if (active) {
        for (int i = tid; i < kvec; i += TPR) acc += dotv<T>(wrow[i], xv[i]);
        for (int i = (kvec * VW) + tid; i < k; i += TPR)
            acc += (float)w[(long)row * (long)ldw + i] * (float)x[i];
    }

    // Per-row reduction inside the block (no warp shuffles: those pull in OCML
    // and -nogpulib has no device libs). Groups of TPR threads are contiguous,
    // so sm[threadIdx.x] already holds the right value.
    __shared__ float sm[BLOCK];
    sm[threadIdx.x] = acc;
    __syncthreads();
    for (int s = TPR >> 1; s > 0; s >>= 1) {
        if (tid < s) sm[r * TPR + tid] += sm[r * TPR + tid + s];
        __syncthreads();
    }
    if (tid == 0 && active)
        write_out<T>(y, row, inc_y, sm[r * TPR], alpha, beta, has_beta);
}

#define GEMV_ROWS_KERNEL(NAME, T, ROWS_)                                      \
    extern "C" __global__ void __launch_bounds__(BLOCK) NAME(                 \
        const T* __restrict__ w, const T* __restrict__ x, T* __restrict__ y,  \
        int n, int k, int ldw, int inc_y, float alpha, float beta,            \
        int has_beta) {                                                       \
        gemv_rows_body<T, ROWS_>(w, x, y, n, k, ldw, inc_y, alpha, beta,      \
                                 has_beta);                                   \
    }

GEMV_ROWS_KERNEL(gemv_m1_f16_r8, _Float16, 8)
GEMV_ROWS_KERNEL(gemv_m1_f16_r4, _Float16, 4)
GEMV_ROWS_KERNEL(gemv_m1_f16_r2, _Float16, 2)
GEMV_ROWS_KERNEL(gemv_m1_bf16_r8, __bf16, 8)
GEMV_ROWS_KERNEL(gemv_m1_bf16_r4, __bf16, 4)
GEMV_ROWS_KERNEL(gemv_m1_bf16_r2, __bf16, 2)
GEMV_ROWS_KERNEL(gemv_m1_f32_r8, float, 8)
GEMV_ROWS_KERNEL(gemv_m1_f32_r4, float, 4)
GEMV_ROWS_KERNEL(gemv_m1_f32_r2, float, 2)
