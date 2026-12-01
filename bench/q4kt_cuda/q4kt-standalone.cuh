// Shims that let mmvq-q4kt-cuda.cu - a ggml-cuda source file - be compiled on
// its own by clang (CUDA device pass only), without the llama.cpp tree.
//
// The kernel text is not changed by this: build.ps1 counts the PTX of the very
// same file that CMake would hand to nvcc, so the instruction counts are the
// ones the integrated kernel has.
//
// Only what the *device* code of mmvq-q4kt-cuda.cu touches is declared here.
#pragma once

#include <cuda_fp16.h>
#include <cstdint>

#define QK_K 256
#define QK8_1 32

#ifdef __cplusplus
#define GGML_RESTRICT __restrict__
#else
#define GGML_RESTRICT restrict
#endif

typedef __half half;

// ggml/src/ggml-common.h:264
typedef struct {
    __half2 ds;        // (d, s) of the block
    int8_t  qs[QK8_1]; // quants
} block_q8_1;

// ggml/src/ggml-cuda/common.cuh:772 (in a HIP build this is a v_dot4_i32_i8 /
// per-byte emulation on RDNA1; the CUDA build gets the real __dp4a)
static __device__ __forceinline__ int ggml_cuda_dp4a(const int a, const int b, int c) {
    return __dp4a(a, b, c);
}

// clang 22 + CUDA 11.8: the CUDA headers declare a device-side min()/max() that
// lowers to the __nv_min/__nv_max intrinsics, but the definitions are gone from
// these headers (CUDA 11.x is deprecated in clang 22), so a device-only compile
// leaves `extern __nv_min` unresolved in the PTX.  nvcc has min()/max() as real
// intrinsics, so this only affects the standalone ISA-count build.  Expanded
// here, after the CUDA headers, where nothing else can pick the macro up.
static __device__ __forceinline__ int q4kt_min(int a, int b) { return a < b ? a : b; }
#define min(a, b) q4kt_min((a), (b))

// Same story for __fmaf_rn: CUDA declares it __device_builtin__ (device_functions.h:1298)
// and only nvcc provides it, so clang 22 would leave `extern __nv_fmaf_rn`.  The
// clang builtin is the same llvm.fma.f32, i.e. the same `fma.rn.f32` in the PTX.
#define __fmaf_rn(a, b, c) __builtin_fmaf((a), (b), (c))
