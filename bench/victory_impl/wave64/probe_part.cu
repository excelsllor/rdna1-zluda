// Isolation test: which part of the T=8 MMV kernel makes the wave64 backend crash?
//   -DPART=0  only the LDS staging + 32-lane reduction (q4kt_fill)
//   -DPART=1  only one 64-value chunk of the compute body (q4kt_mmv_c_rt)
// Compile with and without -mwavefrontsize64; the crash (if any) names the
// function in "Running pass 'Branch relaxation pass'".
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

#define QK_K 256
#ifndef Q4KT_WAVE_FIX
#define Q4KT_WAVE_FIX 0
#endif
#include "mmv_t8.inc"

#ifndef PART
#define PART 0
#endif

__global__ void probe(const uint4 * qsT, const float * x, float * out, int nrows, int nkb) {
    __shared__ __align__(16) char smem[8*QK_K*2 + 8*8*4];
    half  * X = (half *) smem;
    float * S = (float *) (X + 8*QK_K);
#if PART == 0
    q4kt_fill<8, 4>(x, X, S, 0, 0, 8, QK_K, threadIdx.x);
    __syncthreads();
    out[threadIdx.x] = S[threadIdx.x & 63];
#elif PART == 2
    uint4 h[1]; float2 dm[1]; int row[1] = { (int) threadIdx.x }; float acc[1][8];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[0][t] = 0.0f;
    h[0] = qsT[threadIdx.x]; dm[0] = q4kt_dm(h[0].x);
    __syncthreads();
    q4kt_mmv_c_rt<8, 1, 2>(qsT, h, dm, X, S, 0, 0, nrows, row, acc);
    out[threadIdx.x] = acc[0][0];
#else
    uint4 h[1]; float2 dm[1]; int row[1] = { (int) threadIdx.x }; float acc[1][8];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[0][t] = 0.0f;
    h[0] = qsT[threadIdx.x]; dm[0] = q4kt_dm(h[0].x);
    q4kt_fill<8, 4>(x, X, S, 0, 0, 8, QK_K, threadIdx.x);
    __syncthreads();
    q4kt_mmv_c_rt<8, 1, 2>(qsT, h, dm, X, S, 0, 0, nrows, row, acc);
    out[threadIdx.x] = acc[0][0];
#endif
}

