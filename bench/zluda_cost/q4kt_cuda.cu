// q4kt_cuda.cu - static cost model of the Q4_K_T hot loop as CUDA sees it.
//
// This is deliberately NOT a port of bench/q4kt/mmvq-q4kt-mmv.cu: it is the
// same arithmetic written with plain CUDA intrinsics instead of the RDNA1
// inline asm (v_and_or_b32 / v_pk_add_f16 / v_fma_mix_f32), so that nvcc can be
// asked what PTX a CUDA port of the kernel would cost.  The loop body is one
// 32-weight group = one 144-byte block's qs granule = one Q4_K sub-block, so
// the PTX instruction count of one iteration is directly comparable to the
// 96.0 AMDGCN instructions/group measured for the HIP kernel.
//
// Layout assumed (identical to the HIP kernel):
//   qsT[group][row]  uint4   16 B of nibbles = 32 weights of one output row
//   xg[group]        4x uint4 half2, pre-permuted so that the two nibbles a
//                    half2 holds are (p, p+2) and one 16 B read feeds the four
//                    half2 a qs dword produces -- see q4kt_h2() below.
//   ab[group]        (a_s, b_s) = (d*sc_s, -dmin*m_s) of the 32-value sub-block
//   S[group]         sum of the 32 activations (token-only, precomputed)
//
// Deferred dequantisation, as in HIP:  y += a_s * sum(q*x) + b_s * sum(x).
//
// Variants (all three exist as HIP kernels, see results.md of bench/rq4):
//   _a  naive CUDA: q and x are half2, both widened to f32 per pair
//       (2 cvt + 2 fma  <->  1 v_fma_mix_f32 in HIP)
//   _b  activations pre-converted to f32 (x cvt hoisted out of the row loop,
//       costs 2x LDS bytes for x): 2 cvt + 2 fma per pair
//   _c  fp16 accumulator (__hfma2, HIP's "Vh" variant): 1 fma.rn.f16x2 per pair
//       -- cheapest in PTX but rel_fro 8.2e-4 instead of 1e-7

#include <cuda_fp16.h>
#include <cstdint>

#define QK_K 256

// ---------------------------------------------------------------------------
// int4 -> half2 unpack, the HIP kernel's v_and_or_b32 + v_pk_add_f16 pair
//   ((w >> 4t) & 0x000F000F) | 0x64006400  == half2(1024+q0, 1024+q1)
//   0x6400 = 1024.0h in fp16, so one HADD2 of -1024 yields the exact integers.
// ---------------------------------------------------------------------------
__device__ __forceinline__ __half2 q4kt_h2(const uint32_t w, const int sh) {
    const uint32_t v = ((w >> sh) & 0x000F000Fu) | 0x64006400u;
    const __half2 h = *reinterpret_cast<const __half2 *>(&v);
    return __hsub2(h, __float2half2_rn(1024.0f));
}

__device__ __forceinline__ __half2 as_h2(const uint32_t u) {
    return *reinterpret_cast<const __half2 *>(&u);
}

// x += w.lo*x.lo + w.hi*x.hi, fp32 accumulator (needs 2 cvt for w + 2 for x)
__device__ __forceinline__ float dot_pair_h2h2(float acc, const __half2 w, const __half2 x) {
    const float2 wf = __half22float2(w);
    const float2 xf = __half22float2(x);
    acc = fmaf(wf.x, xf.x, acc);
    acc = fmaf(wf.y, xf.y, acc);
    return acc;
}

// same, activations already fp32
__device__ __forceinline__ float dot_pair_h2f2(float acc, const __half2 w, const float2 xf) {
    const float2 wf = __half22float2(w);
    acc = fmaf(wf.x, xf.x, acc);
    acc = fmaf(wf.y, xf.y, acc);
    return acc;
}

// ---------------------------------------------------------------------------
// A: naive CUDA -- both operands half2
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128)
q4kt_mmv_a(const uint4 * __restrict__ qsT, const uint4 * __restrict__ xg,
           const float2 * __restrict__ ab, const float * __restrict__ S,
           float * __restrict__ dst, const int nrows, const int ngran) {
    const int row = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= nrows) return;
    float acc = 0.0f;
#pragma unroll 1
    for (int g = 0; g < ngran; ++g) {
        const uint4 qv = qsT[(int64_t) g * nrows + row];
        const uint4 x0 = xg[4 * g + 0], x1 = xg[4 * g + 1];
        const uint4 x2 = xg[4 * g + 2], x3 = xg[4 * g + 3];
        const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
        const uint32_t xw[16] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w,
                                 x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w};
        float A = 0.0f;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                A = dot_pair_h2h2(A, q4kt_h2(qw[d], 4 * t), as_h2(xw[4 * d + t]));
            }
        }
        const float2 abg = ab[g];
        acc = fmaf(abg.x, A, acc);      // y += a_s * A
        acc = fmaf(abg.y, S[g], acc);   // y += b_s * S
    }
    dst[row] = acc;
}

// ---------------------------------------------------------------------------
// B: activations pre-converted to fp32 (one cvt per activation pair saved)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128)
q4kt_mmv_b(const uint4 * __restrict__ qsT, const float2 * __restrict__ xf,
           const float2 * __restrict__ ab, const float * __restrict__ S,
           float * __restrict__ dst, const int nrows, const int ngran) {
    const int row = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= nrows) return;
    float acc = 0.0f;
#pragma unroll 1
    for (int g = 0; g < ngran; ++g) {
        const uint4 qv = qsT[(int64_t) g * nrows + row];
        const float2 f0 = xf[8 * g + 0], f1 = xf[8 * g + 1], f2 = xf[8 * g + 2], f3 = xf[8 * g + 3];
        const float2 f4 = xf[8 * g + 4], f5 = xf[8 * g + 5], f6 = xf[8 * g + 6], f7 = xf[8 * g + 7];
        const float2 f8 = xf[8 * g + 8], f9 = xf[8 * g + 9], fa = xf[8 * g + 10], fb = xf[8 * g + 11];
        const float2 fc = xf[8 * g + 12], fd = xf[8 * g + 13], fe = xf[8 * g + 14], ff = xf[8 * g + 15];
        const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
        const float2 xfw[16] = {f0, f1, f2, f3, f4, f5, f6, f7,
                                f8, f9, fa, fb, fc, fd, fe, ff};
        float A = 0.0f;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                A = dot_pair_h2f2(A, q4kt_h2(qw[d], 4 * t), xfw[4 * d + t]);
            }
        }
        const float2 abg = ab[g];
        acc = fmaf(abg.x, A, acc);
        acc = fmaf(abg.y, S[g], acc);
    }
    dst[row] = acc;
}

// ---------------------------------------------------------------------------
// C: fp16 accumulator (HIP "Vh"): one fma.rn.f16x2 per pair, no widening
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128)
q4kt_mmv_c(const uint4 * __restrict__ qsT, const uint4 * __restrict__ xg,
           const float2 * __restrict__ ab, const float * __restrict__ S,
           float * __restrict__ dst, const int nrows, const int ngran) {
    const int row = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= nrows) return;
    float acc = 0.0f;
#pragma unroll 1
    for (int g = 0; g < ngran; ++g) {
        const uint4 qv = qsT[(int64_t) g * nrows + row];
        const uint4 x0 = xg[4 * g + 0], x1 = xg[4 * g + 1];
        const uint4 x2 = xg[4 * g + 2], x3 = xg[4 * g + 3];
        const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
        const uint32_t xw[16] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w,
                                 x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w};
        __half2 hacc = __float2half2_rn(0.0f);
#pragma unroll
        for (int d = 0; d < 4; ++d) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                hacc = __hfma2(q4kt_h2(qw[d], 4 * t), as_h2(xw[4 * d + t]), hacc);
            }
        }
        const float2 abg = ab[g];
        acc = fmaf(abg.x, __low2float(hacc) + __high2float(hacc), acc);
        acc = fmaf(abg.y, S[g], acc);
    }
    dst[row] = acc;
}
