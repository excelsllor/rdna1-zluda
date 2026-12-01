// probe.cu - standalone translation unit for the static ISA count of the
// Q4_K_T CUDA kernels.
//
// It defines Q4KT_STANDALONE and includes the *integration file*
// mmvq-q4kt-cuda.cu itself (the same text llama.cpp compiles), then forces the
// template instantiations whose PTX we want to count.  Nothing here changes the
// kernel: the explicit instantiations exist only because the kernels are
// internal-linkage templates and clang would otherwise drop the ones no host
// code refers to.
//
// The argument lists mirror the launcher in ggml_cuda_mul_mat_vec_q_q4kt_multi:
//   T=2  -> LAUNCH_MULTI( 2, 1, 16, 4)     decode path, chunks inlined
//   T=8  -> LAUNCH_MULTI( 8, 1, 16, 1)     prompt path, chunk loop rolled
//   T=4  -> LAUNCH_MULTI( 4, 1, 12, 4)
// MINW goes through Q4KT_MINW(), i.e. the CUDA-capped occupancy hint.
//
// Built by build.ps1:
//   clang -x cuda --cuda-device-only --cuda-gpu-arch=sm_86 -O3 -S
#define Q4KT_STANDALONE
#define Q4KT_STATIC            // external linkage, so an explicit instantiation is enough

#include "mmvq-q4kt-cuda.cu"

// decode path: T=2, 1 row per lane, 4 warps, chunks inlined
template __global__ void mul_mat_vec_q4kt_multi_kernel<2, 1, 4, Q4KT_MINW(2, 16), 4>(
        const uint4 *, const uint4 *, const float *, float *, float *,
        int, int, int64_t, int64_t, int, int, int, int);

// prompt path: T=8, rolled chunk loop
template __global__ void mul_mat_vec_q4kt_multi_kernel<8, 1, 4, Q4KT_MINW(8, 16), 1>(
        const uint4 *, const uint4 *, const float *, float *, float *,
        int, int, int64_t, int64_t, int, int, int, int);

// T=8 with the chunks inlined (CSTEP=4): same arithmetic as the shipped rolled
// variant, used as the per-group instruction-count reference
template __global__ void mul_mat_vec_q4kt_multi_kernel<8, 1, 4, Q4KT_MINW(8, 16), 4>(
        const uint4 *, const uint4 *, const float *, float *, float *,
        int, int, int64_t, int64_t, int, int, int, int);

// T=4 reference
template __global__ void mul_mat_vec_q4kt_multi_kernel<4, 1, 4, Q4KT_MINW(4, 12), 4>(
        const uint4 *, const uint4 *, const float *, float *, float *,
        int, int, int64_t, int64_t, int, int, int, int);

// the dp4a GEMV (only reachable with GGML_Q4KT_GEMV=1 on the CUDA path)
template __global__ void mul_mat_vec_q4kt_kernel<4>(
        const uint4 *, const uint4 *, const block_q8_1 *, float *, float *,
        int, int, int64_t, int64_t, int, int);

// prefill fallback / GET_ROWS
template __global__ void dequant_q4kt_kernel<half, 8>(
        const uint8_t *, const uint8_t *, half *, int, int);

template __global__ void get_rows_q4kt_kernel<half>(
        const uint8_t *, const uint8_t *, const int32_t *, half *,
        int, int, int64_t, int64_t);

