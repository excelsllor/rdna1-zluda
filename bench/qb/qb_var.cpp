// ---------------------------------------------------------------------------
// B7 / rq4: does the RQ4 layout actually buy anything?  Decisive measurement on
// real gemma-2b Q4_K weights (RX 5700 XT, gfx1010, RDNA1).
//
// The Q4_K kernel below is a verbatim copy of llama.cpp's MMVQ Q4_K decode path
// (vecdotq.cuh vec_dot_q4_K_q8_1 + common.cuh ggml_cuda_dp4a RDNA1 branch +
// mmvq.cu mul_mat_vec_q, ncols_dst=1) taken from bench/q4k_kernel/q4k_mmvq.cpp,
// where it was validated to rel_fro 1.4e-07 against a double CPU reference.
//
// Variants are built from the SAME real Q4_K weights, so the only difference
// between them is the metadata layout / unpack path:
//
//   var 0  Q4K      the shipped Q4_K block: 256 w / 144 B, 6-bit packed
//                   scales+mins, dp4a int8 dots                -> 4.5 bpw
//   var 1  LITE     same nibble stream and same dp4a dots as Q4_K, but the
//                   per-32 scale+bias are a ready half2(s,b)  -> 5.0 bpw
//                   (isolates the price of the packed 6-bit scale decode)
//   var 2  RQ4-V0   RQ4 layout: 16 B nibbles (p = k/2 + 4*(k%2)) + half2(s,b),
//                   magic-mask unpack, v_pk_add_f16(-1024), v_fma_mix_f32 dots
//   var 3  RQ4-V2   same but the odd nibble pairs are read with mask
//                   0x00F000F0 (1024+16q, no shift) and the activation for
//                   those slots is pre-divided by 16
//   var 4  RQ4-Vh   RQ4 layout, packed half2 FMA accumulation (fp16 acc per
//                   dword) - ALU floor probe, accuracy ~1e-3
//   var 5  QB       RQ4 nibbles, but s,b are int8 with one shared fp16 pair
//                   per 256 weights: 4.625 bpw
//
// All six are checked against a double-precision CPU reference of their own
// representation, and LITE/RQ4/QB are additionally checked against the Q4_K
// representation (that number is the format's own quantisation cost).
//
// Build:
//   cmd /c '"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\
//   Auxiliary\Build\vcvars64.bat" >nul && D:\Ai_Progs\rocm-sdk\bin\hipcc.exe
//   --offload-arch=gfx1010 -O3 rq4_mmvq.cpp -o rq4_mmvq.exe'
// Run (needs D:\Ai_Progs\rocm-sdk\bin on PATH):
//   rq4_mmvq.exe --gguf ... --list
//   rq4_mmvq.exe --gguf ... --shapes --iters 60 --rounds 3
//   rq4_mmvq.exe --gguf ... --tensor blk.0.attn_q.weight --only 2,2,1
// ---------------------------------------------------------------------------
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#ifndef GGML_RESTRICT
#define GGML_RESTRICT __restrict__
#endif

#define HIP_CHECK(x)                                                            \
    do {                                                                        \
        hipError_t _e = (x);                                                    \
        if (_e != hipSuccess) {                                                 \
            printf("HIP error %s at line %d\n", hipGetErrorString(_e), __LINE__); \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

static const double PEAK_GBS = 421.0;   // measured streaming-read ceiling, GB/s

// ------------------------------ ggml constants ------------------------------
#define QK_K   256
#define QK8_1   32
#define QR4_K       2
#define QI4_K (QK_K / (4 * QR4_K))       // 32
#define QR8_1       1
#define QI8_1 (QK8_1 / (4 * QR8_1))      // 8
#define VDR_Q4_K_Q8_1_MMVQ 2

typedef struct { half2 ds; int8_t qs[QK8_1]; } block_q8_1;
typedef struct { half2 dm; uint8_t scales[12]; uint8_t qs[QK_K / 2]; } block_q4_K;
// LITE: identical nibble bytes to Q4_K (128 B), metadata = one half2(s,b) per
// 32-weight subgroup (8 * 4 B).  160 B per 256 weights = 5.0 bpw.
typedef struct { uint8_t qs[QK_K / 2]; uint32_t sb[8]; } block_lite;
static_assert(sizeof(block_q8_1) == 4 + QK8_1, "bad block_q8_1");
static_assert(sizeof(block_q4_K) == 4 + 12 + QK_K / 2, "bad block_q4_K");
static_assert(sizeof(block_lite) == QK_K / 2 + 32, "bad block_lite");

// ------------------------- device code from llama.cpp ------------------------
// common.cuh : ggml_cuda_dp4a, HIP branch (gfx1010 has no sdot4 builtin, so
// RDNA1 pays this 6-instruction v_mul_i32_i24 sequence).
static __device__ __forceinline__ int ggml_cuda_dp4a(const int a, const int b, int c) {
#if defined(RDNA1) || defined(__gfx1010__)
    int tmp1;
    int tmp2;
    asm("\n \
        v_mul_i32_i24 %1, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0 src1_sel:BYTE_0 \n \
        v_mul_i32_i24 %2, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1 src1_sel:BYTE_1 \n \
        v_add3_u32 %0, %1, %2, %0 \n \
        v_mul_i32_i24 %1, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2 src1_sel:BYTE_2 \n \
        v_mul_i32_i24 %2, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3 src1_sel:BYTE_3 \n \
        v_add3_u32 %0, %1, %2, %0 \n \
        "
        : "+v"(c), "=&v"(tmp1), "=&v"(tmp2)
        : "v"(a), "v"(b));
#else
    const int8_t * a8 = (const int8_t *) &a;
    const int8_t * b8 = (const int8_t *) &b;
    c += a8[0] * b8[0] + a8[1] * b8[1] + a8[2] * b8[2] + a8[3] * b8[3];
#endif
    return c;
}

// vecdotq.cuh : vec_dot_q4_K_q8_1_impl_vmmq
static __device__ __forceinline__ float vec_dot_q4_K_q8_1_impl_vmmq(
    const int * __restrict__ v, const int * __restrict__ u, const uint8_t * __restrict__ sc,
    const uint8_t * __restrict__ m, const half2 & dm4, const float * __restrict__ d8) {

    float sumf_d = 0.0f;
    float sumf_m = 0.0f;

#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4 * i)) & 0x0F0F0F0F;

        const int dot1 = ggml_cuda_dp4a(v1i, u[2 * i + 1], ggml_cuda_dp4a(v0i, u[2 * i + 0], 0));
        const int dot2 = ggml_cuda_dp4a(0x01010101, u[2 * i + 1], ggml_cuda_dp4a(0x01010101, u[2 * i + 0], 0));

        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }

    const float2 dm4f = __half22float2(dm4);

    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

// vecdotq.cuh : vec_dot_q4_K_q8_1
static __device__ __forceinline__ float vec_dot_q4_K_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_q4_K * bq4_K = (const block_q4_K *) vbq + kbx;

    int v[2];
    int u[2 * QR4_K];
    float d8[QR4_K];

    const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));

    const int * q4 = (const int *) (bq4_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    v[0] = q4[0];
    v[1] = q4[4];

    const uint16_t * scales = (const uint16_t *) bq4_K->scales;
    const int j  = bq8_offset / 2;
    const int jm = j & 1;

    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];

    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);

    uint16_t aux[2];
    aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t * sc = (const uint8_t *) aux;
    const uint8_t * m  = sc + 2;

    for (int i = 0; i < QR4_K; ++i) {
        const block_q8_1 * bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);

        const int * q8 = (const int *) bq8i->qs + ((iqs / 2) % 4);
        u[2 * i + 0] = q8[0];
        u[2 * i + 1] = q8[4];
    }

    return vec_dot_q4_K_q8_1_impl_vmmq(v, u, sc, m, bq4_K->dm, d8);
}

// mmvq.cu : mul_mat_vec_q, specialised to ncols_dst == 1, no fusion, no ids.
template <int NWARPS, int ROWS>
__launch_bounds__(NWARPS * 32, 1)
static __global__ void mul_mat_vec_q4_K_1(
        const void * vx_ptr, const void * vy_ptr, float * dst_ptr,
        const uint32_t ncols_x, const uint32_t stride_row_x, const uint32_t nrows_x) {
    constexpr int warp_size = 32;
    constexpr int qk  = QK_K;
    constexpr int qi  = QI4_K;
    constexpr int vdr = VDR_Q4_K_Q8_1_MMVQ;

    const void * GGML_RESTRICT vx = vx_ptr;
    const void * GGML_RESTRICT vy = vy_ptr;
    float * GGML_RESTRICT dst = dst_ptr;

    const int tid = warp_size * threadIdx.y + threadIdx.x;
    const int row0 = ROWS * blockIdx.x;
    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * NWARPS * warp_size / qi;

    float tmp[ROWS] = {0.0f};

    const block_q8_1 * y = (const block_q8_1 *) vy;
    const int kbx_offset = row0 * stride_row_x;

    for (int kbx = tid / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (tid % (qi / vdr));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            tmp[i] += vec_dot_q4_K_q8_1(vx, &y[kby], kbx_offset + i * stride_row_x + kbx, kqs);
        }
    }

    __shared__ float tmp_shared[NWARPS - 1 > 0 ? NWARPS - 1 : 1][ROWS][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            tmp_shared[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    dst += row0;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < NWARPS - 1; ++l) {
            tmp[i] += tmp_shared[l][i][threadIdx.x];
        }
        for (int off = 16; off > 0; off >>= 1) {
            tmp[i] += __shfl_xor_sync(0xffffffffffffffffull, tmp[i], off, 32);
        }
        if (threadIdx.x == i && row0 + i < (int) nrows_x) {
            dst[i] = tmp[i];
        }
    }
}

// ------------------------------ LITE variant --------------------------------
// Same nibble stream, same dp4a dots, same q8_1 activations as Q4_K.  The only
// change: scale/min for the two subgroups this thread touches are a ready
// half2(s,b) load instead of the packed 6-bit pair + bit twiddling.
static __device__ __forceinline__ float vec_dot_lite(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_lite * b = (const block_lite *) vbq + kbx;

    int v[2];
    int u[2 * QR4_K];
    float d8[QR4_K];

    const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
    const int * q4 = (const int *) (b->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    v[0] = q4[0];
    v[1] = q4[4];

    float sumf = 0.0f;
    for (int i = 0; i < QR4_K; ++i) {
        const block_q8_1 * bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int * q8 = (const int *) bq8i->qs + ((iqs / 2) % 4);
        u[2 * i + 0] = q8[0];
        u[2 * i + 1] = q8[4];
    }

#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4 * i)) & 0x0F0F0F0F;
        const int dot1 = ggml_cuda_dp4a(v1i, u[2 * i + 1], ggml_cuda_dp4a(v0i, u[2 * i + 0], 0));
        const int dot2 = ggml_cuda_dp4a(0x01010101, u[2 * i + 1], ggml_cuda_dp4a(0x01010101, u[2 * i + 0], 0));
        const float2 sb = __half22float2(*(const half2 *) &b->sb[bq8_offset + i]);
        // w = s*q + b  and  b already carries the minus sign
        sumf += d8[i] * (dot1 * sb.x + dot2 * sb.y);
    }
    return sumf;
}

template <int NWARPS, int ROWS>
__launch_bounds__(NWARPS * 32, 1)
static __global__ void mul_mat_vec_lite_1(
        const void * vx_ptr, const void * vy_ptr, float * dst_ptr,
        const uint32_t ncols_x, const uint32_t stride_row_x, const uint32_t nrows_x) {
    constexpr int warp_size = 32;
    constexpr int qk  = QK_K;
    constexpr int qi  = QI4_K;
    constexpr int vdr = VDR_Q4_K_Q8_1_MMVQ;

    const void * GGML_RESTRICT vx = vx_ptr;
    const void * GGML_RESTRICT vy = vy_ptr;
    float * GGML_RESTRICT dst = dst_ptr;

    const int tid = warp_size * threadIdx.y + threadIdx.x;
    const int row0 = ROWS * blockIdx.x;
    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * NWARPS * warp_size / qi;

    float tmp[ROWS] = {0.0f};

    const block_q8_1 * y = (const block_q8_1 *) vy;
    const int kbx_offset = row0 * stride_row_x;

    for (int kbx = tid / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (tid % (qi / vdr));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            tmp[i] += vec_dot_lite(vx, &y[kby], kbx_offset + i * stride_row_x + kbx, kqs);
        }
    }

    __shared__ float tmp_shared[NWARPS - 1 > 0 ? NWARPS - 1 : 1][ROWS][warp_size];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) tmp_shared[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;

    dst += row0;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < NWARPS - 1; ++l) tmp[i] += tmp_shared[l][i][threadIdx.x];
        for (int off = 16; off > 0; off >>= 1)
            tmp[i] += __shfl_xor_sync(0xffffffffffffffffull, tmp[i], off, 32);
        if (threadIdx.x == i && row0 + i < (int) nrows_x) dst[i] = tmp[i];
    }
}

// ------------------------------ RQ4 variants --------------------------------
// VAR: 2 = V0 (mask 0x000F000F + shift 4t), 3 = V2 (odd pairs 0x00F000F0, no
// shift, x pre-divided by 16), 4 = Vh (packed half2 FMA accumulation).
//
// Per group of 32 weights: 16 B qs (4 dwords) + 4 B half2(s,b).
// Weight k of dword d sits in nibble p = k/2 + 4*(k%2), so
//   ((w >> 4t) & 0x000F000F) | 0x64006400  ==  half2(1024+q[2t], 1024+q[2t+1])
// and one v_pk_add_f16(-1024) turns it into the exact integer pair, which
// v_fma_mix_f32 then dots against the fp16 activation pair in fp32.
static __device__ __forceinline__ float h2low(__half2 h) { return __low2float(h); }
static __device__ __forceinline__ float h2high(__half2 h) { return __high2float(h); }

template <int VAR>
static __device__ __forceinline__ float dot_dword(const uint32_t w, const uint4 xv) {
    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
    const half2 h1024 = __float2half2_rn(1024.0f);
    float a = 0.0f;
    half2 hacc = __float2half2_rn(0.0f);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        uint32_t v;
        if (VAR == 3) {
            const uint32_t sh = (t < 2) ? 0u : 8u;
            const uint32_t mask = (t & 1) ? 0x00F000F0u : 0x000F000Fu;
            v = ((w >> sh) & mask) | 0x64006400u;
        } else {
            v = ((w >> (4 * t)) & 0x000F000Fu) | 0x64006400u;
        }
        half2 q2 = *(const half2 *) &v;
        q2 = __hsub2(q2, h1024);                 // exact: 1024+q -> q  (q = 0..15)
        half2 x2v = *(const half2 *) &xw[t];
        if (VAR == 4) {
            hacc = __hfma2(q2, x2v, hacc);
        } else {
            a = fmaf(h2low(q2), h2low(x2v), a);
            a = fmaf(h2high(q2), h2high(x2v), a);
        }
    }
    if (VAR == 4) a = h2low(hacc) + h2high(hacc);
    return a;
}

template <int VAR>
static __device__ __forceinline__ float dot_group(const uint4 qv, const uint4 xd[4]) {
    float acc0 = dot_dword<VAR>(qv.x, xd[0]);
    float acc1 = dot_dword<VAR>(qv.y, xd[1]);
    float acc2 = dot_dword<VAR>(qv.z, xd[2]);
    float acc3 = dot_dword<VAR>(qv.w, xd[3]);
    return (acc0 + acc1) + (acc2 + acc3);
}

// Each lane owns one 32-weight group; all NWARPS*32 threads cover consecutive
// groups (coalesced 16 B qs loads), the activation vector is shared across the
// ROWS weight rows of the block.  Epilogue per (row, group):
//   y += s * sum(q*x) + b * sum(x)
// sum(x) comes from a precomputed per-group table (row independent), so the
// in-loop cost is 2 fp32 FMA per group.
template <int NWARPS, int ROWS, int VAR>
__launch_bounds__(NWARPS * 32, 1)
static __global__ void rq4_mmvq(const uint4 * __restrict__ qsg, const uint32_t * __restrict__ sbg,
                                const uint4 * __restrict__ x4, const float * __restrict__ sx,
                                float * __restrict__ dst, const uint32_t G, const uint32_t N) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;
    const uint32_t row0 = (uint32_t) ROWS * blockIdx.x;

    const uint4 * qp[ROWS];
    const uint32_t * sp[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        qp[r] = qsg + (size_t) (row0 + r) * G;
        sp[r] = sbg + (size_t) (row0 + r) * G;
    }

    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;

    for (uint32_t g = tid; g < G; g += NWARPS * 32) {
        uint4 xd[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) xd[i] = x4[4 * g + i];
        const float sxv = sx[g];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const uint4 qv = qp[r][g];
            const uint32_t sd = sp[r][g];
            const float sq = dot_group<VAR>(qv, xd);
            const half2 hsb = *(const half2 *) &sd;
            acc[r] = fmaf(h2high(hsb), sxv, acc[r]);
            acc[r] = fmaf(h2low(hsb), sq, acc[r]);
        }
    }

    __shared__ float sm[NWARPS][ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float v = acc[r];
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_xor_sync(0xffffffffffffffffull, v, off, 32);
        if (lane == 0) sm[warp][r] = v;
    }
    __syncthreads();
    if (tid < ROWS) {
        float v = 0.0f;
#pragma unroll
        for (int wi = 0; wi < NWARPS; ++wi) v += sm[wi][tid];
        if (row0 + tid < N) dst[row0 + tid] = v;
    }
}

// ------------------------------ QB variant ----------------------------------
// RQ4 nibbles + int8 s,b per group with one shared fp16 pair per 256 weights
// (4.625 bpw).  plane A: uint16 per group = (s8, b8); plane B: uint32 per
// superblock = half2(ds, db); s = ds*s8, b = db*b8.
template <int NWARPS, int ROWS>
__launch_bounds__(NWARPS * 32, 1)
static __global__ void qb_mmvq(const uint4 * __restrict__ qsg, const uint16_t * __restrict__ sg,
                               const uint32_t * __restrict__ dsg, const uint4 * __restrict__ x4,
                               const float * __restrict__ sx, float * __restrict__ dst,
                               const uint32_t G, const uint32_t N) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;
    const uint32_t row0 = (uint32_t) ROWS * blockIdx.x;
    const uint32_t SB = G / 8;   // superblocks per row

    const uint4 * qp[ROWS];
    const uint16_t * s8p[ROWS];
    const uint32_t * dsp[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        qp[r]   = qsg + (size_t) (row0 + r) * G;
        s8p[r]  = sg + (size_t) (row0 + r) * G;
        dsp[r]  = dsg + (size_t) (row0 + r) * SB;
    }

    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;

    for (uint32_t g = tid; g < G; g += NWARPS * 32) {
        uint4 xd[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) xd[i] = x4[4 * g + i];
        const float sxv = sx[g];
        const uint32_t sbIdx = g >> 3;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const uint4 qv = qp[r][g];
            const uint16_t sdp = s8p[r][g];
            const half2 dsh = *(const half2 *) &dsp[r][sbIdx];
            const float s = h2low(dsh) * (float) (int8_t) (sdp & 0xFF);
            const float b = h2high(dsh) * (float) (int8_t) (sdp >> 8);
            const float sq = dot_group<2>(qv, xd);
            acc[r] = fmaf(b, sxv, acc[r]);
            acc[r] = fmaf(s, sq, acc[r]);
        }
    }

    __shared__ float sm[NWARPS][ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float v = acc[r];
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_xor_sync(0xffffffffffffffffull, v, off, 32);
        if (lane == 0) sm[warp][r] = v;
    }
    __syncthreads();
    if (tid < ROWS) {
        float v = 0.0f;
#pragma unroll
        for (int wi = 0; wi < NWARPS; ++wi) v += sm[wi][tid];
        if (row0 + tid < N) dst[row0 + tid] = v;
    }
}

// ------------------------- QB-66 / QB-84 (4.5 bpw) ---------------------------
// Both read 1.5 B of metadata per group: 12 bits, plus half2(ds,db) per 256.
// QB66: field = s6 | (b6 << 6) at bit 12*g of the superblock's 12-byte block,
//       so lane's byte offset is (3*g)>>1 and the shift is 4 for odd g.
// QB84: 1 byte s (0..255) per group, 1 nibble |b| (0..15) per group.
// The nibble plane holds 8 groups in 4 bytes, the byte plane 8 groups in 8.
template <int NWARPS, int ROWS, int KIND>
__launch_bounds__(NWARPS * 32, 1)
static __global__ void qb45_mmvq(const uint4 * __restrict__ qsg,
                                 const uint8_t * __restrict__ meta,
                                 const uint32_t * __restrict__ dsg,
                                 const uint4 * __restrict__ x4, const float * __restrict__ sx,
                                 float * __restrict__ dst, const uint32_t G, const uint32_t N) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;
    const uint32_t row0 = (uint32_t) ROWS * blockIdx.x;
    const uint32_t SB = G >> 3;                     // superblocks per row
    const uint32_t mb = 12u;                        // metadata bytes per superblock
    const uint32_t rb = G * mb / 8u;                // metadata bytes per row (= 3K/64)

    const uint4 * qp[ROWS];
    const uint8_t * mp[ROWS];
    const uint32_t * dsp[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        qp[r]  = qsg + (size_t) (row0 + r) * G;
        mp[r]  = meta + (size_t) (row0 + r) * rb;
        dsp[r] = dsg + (size_t) (row0 + r) * SB;
    }

    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;

    for (uint32_t g = tid; g < G; g += NWARPS * 32) {
        uint4 xd[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) xd[i] = x4[4 * g + i];
        const float sxv = sx[g];
        const uint32_t sbIdx = g >> 3;
        const uint32_t go = g & 7;
        // QB66: 12-bit field; QB84: s byte at go, |b| nibble at go
        const uint32_t boff = (KIND == 0) ? (sbIdx * 12u + ((3u * go) >> 1))
                                          : (sbIdx * 12u + go);
        const uint32_t bsh  = (KIND == 0) ? ((go & 1u) ? 4u : 0u) : 0u;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const uint4 qv = qp[r][g];
            const half2 dsh = *(const half2 *) &dsp[r][sbIdx];
            const float ds = h2low(dsh);
            const float db = h2high(dsh);
            float s, b;
            if (KIND == 0) {
                const uint16_t rawv = *(const uint16_t *) (mp[r] + boff);
                const uint32_t f = ((uint32_t) rawv >> bsh) & 0xFFFu;
                s = ds * (float) (f & 63u);
                b = db * (float) (f >> 6);
            } else {
                const uint8_t sv = mp[r][boff];
                const uint8_t nb1 = mp[r][sbIdx * 12u + 8u + (go >> 1)];
                const uint32_t bv = (go & 1u) ? (uint32_t) (nb1 >> 4) : (uint32_t) (nb1 & 0xF);
                s = ds * (float) sv;
                b = db * (float) bv;
            }
            const float sq = dot_group<2>(qv, xd);
            acc[r] = fmaf(b, sxv, acc[r]);
            acc[r] = fmaf(s, sq, acc[r]);
        }
    }

    __shared__ float sm[NWARPS][ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float v = acc[r];
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_xor_sync(0xffffffffffffffffull, v, off, 32);
        if (lane == 0) sm[warp][r] = v;
    }
    __syncthreads();
    if (tid < ROWS) {
        float v = 0.0f;
#pragma unroll
        for (int wi = 0; wi < NWARPS; ++wi) v += sm[wi][tid];
        if (row0 + tid < N) dst[row0 + tid] = v;
    }
}

// ------------------- RQ4-S: symmetric 4-bit, 4.5 bpw, 2 loads/group -----------
// w = s*(q-8): one fp16 scale per 32 weights, no bias term at all.  Same 4.5 bpw
// as Q4_K, but the per-group metadata is ONE 2-byte load instead of Q4_K's
// 12 B packed scales + 4 B d/dmin (three streams with different strides).
// Zero point is folded into the existing v_pk_add_f16 (1032 = 1024+8), so the
// epilogue is a single fma per group.
template <int VAR>
static __device__ __forceinline__ float dot_dword_sym(const uint32_t w, const uint4 xv) {
    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
    const half2 h1032 = __float2half2_rn(1032.0f);
    float a = 0.0f;
    half2 hacc = __float2half2_rn(0.0f);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        uint32_t v;
        if (VAR == 3) {
            const uint32_t sh = (t < 2) ? 0u : 8u;
            const uint32_t mask = (t & 1) ? 0x00F000F0u : 0x000F000Fu;
            v = ((w >> sh) & mask) | 0x64006400u;
        } else {
            v = ((w >> (4 * t)) & 0x000F000Fu) | 0x64006400u;
        }
        half2 q2 = *(const half2 *) &v;
        q2 = __hsub2(q2, h1032);                 // exact: 1024+q-8 = 1016+q
        half2 x2v = *(const half2 *) &xw[t];
        if (VAR == 4) {
            hacc = __hfma2(q2, x2v, hacc);
        } else {
            a = fmaf(h2low(q2), h2low(x2v), a);
            a = fmaf(h2high(q2), h2high(x2v), a);
        }
    }
    if (VAR == 4) a = h2low(hacc) + h2high(hacc);
    return a;
}

template <int VAR>
static __device__ __forceinline__ float dot_group_sym(const uint4 qv, const uint4 xd[4]) {
    float acc0 = dot_dword_sym<VAR>(qv.x, xd[0]);
    float acc1 = dot_dword_sym<VAR>(qv.y, xd[1]);
    float acc2 = dot_dword_sym<VAR>(qv.z, xd[2]);
    float acc3 = dot_dword_sym<VAR>(qv.w, xd[3]);
    return (acc0 + acc1) + (acc2 + acc3);
}

// (a) planar: qs plane [row][group] + scale plane [row][group]  = 2 streams
template <int NWARPS, int ROWS>
__launch_bounds__(NWARPS * 32, 1)
static __global__ void rq4s_p_mmvq(const uint4 * __restrict__ qsg, const __half * __restrict__ scg,
                                   const uint4 * __restrict__ x4, float * __restrict__ dst,
                                   const uint32_t G, const uint32_t N) {
    const int lane = threadIdx.x, warp = threadIdx.y;
    const uint32_t tid = warp * 32 + lane;
    const uint32_t row0 = (uint32_t) ROWS * blockIdx.x;
    const uint4 * qp[ROWS];
    const __half * sp[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        qp[r] = qsg + (size_t) (row0 + r) * G;
        sp[r] = scg + (size_t) (row0 + r) * G;
    }
    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
    for (uint32_t g = tid; g < G; g += NWARPS * 32u) {
        uint4 xd[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) xd[i] = x4[4 * g + i];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const uint4 qv = qp[r][g];
            acc[r] = fmaf(__half2float(sp[r][g]), dot_group_sym<2>(qv, xd), acc[r]);
        }
    }
    __shared__ float sm[NWARPS][ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float v = acc[r];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffffffffffull, v, off, 32);
        if (lane == 0) sm[warp][r] = v;
    }
    __syncthreads();
    if (tid < ROWS) {
        float v = 0.0f;
        for (int wi = 0; wi < NWARPS; ++wi) v += sm[wi][tid];
        if (row0 + tid < N) dst[row0 + tid] = v;
    }
}

// (b) interleaved per superblock: 144 B record = 128 B qs (8 groups) + 16 B
// (8 fp16 scales).  One contiguous region, 16 B aligned, same 144 B/256 as Q4_K.
// Lane g reads rec[is] (16 B) and rec[8] (16 B, shared by the 8 lanes of that
// superblock => one transaction for the whole warp).
template <int NWARPS, int ROWS>
__launch_bounds__(NWARPS * 32, 1)
static __global__ void rq4s_i_mmvq(const uint4 * __restrict__ rec, const uint4 * __restrict__ x4,
                                   float * __restrict__ dst, const uint32_t G, const uint32_t N) {
    const int lane = threadIdx.x, warp = threadIdx.y;
    const uint32_t tid = warp * 32 + lane;
    const uint32_t row0 = (uint32_t) ROWS * blockIdx.x;
    const uint32_t SB = G / 8;
    const uint4 * rp[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) rp[r] = rec + (size_t) (row0 + r) * SB * 9;
    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
    for (uint32_t g = tid; g < G; g += NWARPS * 32u) {
        uint4 xd[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) xd[i] = x4[4 * g + i];
        const uint32_t sb = g >> 3, is = g & 7u;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const uint4 * rbase = rp[r] + (size_t) sb * 9;
            const uint4 qv = rbase[is];
            const uint4 svec = rbase[8];
            const __half sh = ((const __half *) &svec)[is];
            acc[r] = fmaf(__half2float(sh), dot_group_sym<2>(qv, xd), acc[r]);
        }
    }
    __shared__ float sm[NWARPS][ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float v = acc[r];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffffffffffull, v, off, 32);
        if (lane == 0) sm[warp][r] = v;
    }
    __syncthreads();
    if (tid < ROWS) {
        float v = 0.0f;
        for (int wi = 0; wi < NWARPS; ++wi) v += sm[wi][tid];
        if (row0 + tid < N) dst[row0 + tid] = v;
    }
}

// byte probes of the two 4.5 bpw layouts (no decode)
template <int NWARPS, int ROWS>
__launch_bounds__(NWARPS * 32, 1)
static __global__ void rq4s_pp_mmvq(const uint4 * __restrict__ qsg, const __half * __restrict__ scg,
                                    float * __restrict__ dst, const uint32_t G, const uint32_t N) {
    const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    const uint32_t row0 = (uint32_t) ROWS * blockIdx.x;
    uint32_t acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0u;
    for (uint32_t g = tid; g < G; g += NWARPS * 32u) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const uint4 qv = qsg[(size_t) (row0 + r) * G + g];
            const uint16_t s16 = *(const uint16_t *) &scg[(size_t) (row0 + r) * G + g];
            acc[r] ^= (qv.x ^ qv.y) ^ (qv.z ^ qv.w) ^ (uint32_t) s16;
        }
    }
    __shared__ uint32_t sm[NWARPS][ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        uint32_t v = acc[r];
        for (int off = 16; off > 0; off >>= 1) v ^= __shfl_xor_sync(0xffffffffffffffffull, v, off, 32);
        if (threadIdx.x == 0) sm[threadIdx.y][r] = v;
    }
    __syncthreads();
    if (tid < ROWS) {
        uint32_t v = 0u;
        for (int wi = 0; wi < NWARPS; ++wi) v ^= sm[wi][tid];
        if (row0 + tid < N) dst[row0 + tid] = __uint_as_float(v);
    }
}

template <int NWARPS, int ROWS>
__launch_bounds__(NWARPS * 32, 1)
static __global__ void rq4s_ip_mmvq(const uint4 * __restrict__ rec, float * __restrict__ dst,
                                    const uint32_t G, const uint32_t N) {
    const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    const uint32_t row0 = (uint32_t) ROWS * blockIdx.x;
    const uint32_t SB = G / 8;
    uint32_t acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0u;
    for (uint32_t g = tid; g < G; g += NWARPS * 32u) {
        const uint32_t sb = g >> 3, is = g & 7u;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const uint4 * rbase = rec + ((size_t) (row0 + r) * SB + sb) * 9;
            const uint4 qv = rbase[is];
            uint32_t h = 0u;
            if (is == 0) { const uint4 s = rbase[8]; h = (s.x ^ s.y) ^ (s.z ^ s.w); }
            acc[r] ^= (qv.x ^ qv.y) ^ (qv.z ^ qv.w) ^ h;
        }
    }
    __shared__ uint32_t sm[NWARPS][ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        uint32_t v = acc[r];
        for (int off = 16; off > 0; off >>= 1) v ^= __shfl_xor_sync(0xffffffffffffffffull, v, off, 32);
        if (threadIdx.x == 0) sm[threadIdx.y][r] = v;
    }
    __syncthreads();
    if (tid < ROWS) {
        uint32_t v = 0u;
        for (int wi = 0; wi < NWARPS; ++wi) v ^= sm[wi][tid];
        if (row0 + tid < N) dst[row0 + tid] = __uint_as_float(v);
    }
}

// ------------------- RQ4-T / Q4K-T: transposed physical layout -----------------
// Idea (task item 8): the shipped layout is [row][group] вЂ” one warp reads 32
// consecutive groups of ONE row (512 B), so a block with ROWS rows runs ROWS
// independent streams 1-2 KB apart.  The transposed layout stores [group][row]
// so that for one group the 32 rows of a warp are 32*16 = 512 B contiguous, and
// one lane owns one output row: no cross-lane reduction at all, and the whole
// [g][row] plane is streamed sequentially by consecutive blocks.
//
// Cost: the number of threads is now N (rows) instead of N*G/32, so small-N
// tensors (ffn_gate N=16384) need split-K to fill the GPU.  KSPLIT/gchunk are
// runtime parameters; gsplit == 1 writes the result directly.
template <int NWARPS, int VAR>
__launch_bounds__(NWARPS * 32, 1)
static __global__ void rq4t_mmvq(const uint4 * __restrict__ qsT, const uint32_t * __restrict__ sbT,
                                 const uint4 * __restrict__ x4, const float * __restrict__ sx,
                                 float * __restrict__ dst, const uint32_t G, const uint32_t N,
                                 const uint32_t gsplit, const uint32_t gchunk) {
    const uint32_t lane = threadIdx.x;
    const uint32_t warp = threadIdx.y;
    const uint32_t row = (uint32_t) NWARPS * 32u * blockIdx.x + warp * 32u + lane;
    if (row >= N) return;
    const uint32_t g0 = (uint32_t) blockIdx.y * gchunk;
    const uint32_t g1 = min(g0 + gchunk, G);

    float a0 = 0.0f, a1 = 0.0f;
    for (uint32_t g = g0; g < g1; ++g) {
        uint4 xd[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) xd[i] = x4[4 * g + i];
        const size_t off = (size_t) g * N + row;
        const uint4 qv = qsT[off];
        const uint32_t sd = sbT[off];
        const float sq = dot_group<VAR>(qv, xd);
        const half2 hsb = *(const half2 *) &sd;
        a0 = fmaf(h2low(hsb), sq, a0);
        a1 = fmaf(h2high(hsb), sx[g], a1);
    }
    const float v = a0 + a1;
    if (gsplit == 1) dst[row] = v;
    else             dst[(size_t) blockIdx.y * N + row] = v;
}

// Read-only probe over the same transposed bytes/addressing (bandwidth ceiling).
template <int NWARPS>
__launch_bounds__(NWARPS * 32, 1)
static __global__ void rq4tp_mmvq(const uint4 * __restrict__ qsT, const uint32_t * __restrict__ sbT,
                                  float * __restrict__ dst, const uint32_t G, const uint32_t N,
                                  const uint32_t gsplit, const uint32_t gchunk) {
    const uint32_t lane = threadIdx.x;
    const uint32_t warp = threadIdx.y;
    const uint32_t row = (uint32_t) NWARPS * 32u * blockIdx.x + warp * 32u + lane;
    if (row >= N) return;
    const uint32_t g0 = (uint32_t) blockIdx.y * gchunk;
    const uint32_t g1 = min(g0 + gchunk, G);
    uint32_t acc = 0u;
    for (uint32_t g = g0; g < g1; ++g) {
        const size_t off = (size_t) g * N + row;
        const uint4 qv = qsT[off];
        acc ^= (qv.x ^ qv.y) ^ (qv.z ^ qv.w) ^ sbT[off];
    }
    if (gsplit == 1) dst[row] = __uint_as_float(acc);
    else             dst[(size_t) blockIdx.y * N + row] = __uint_as_float(acc);
}

// Q4_K byte-layout probes: exactly 144 B per 256 weights, no decode.
// Row-major (shipped) layout: each lane reads one 16 B group of one row.
template <int NWARPS, int ROWS>
__launch_bounds__(NWARPS * 32, 1)
static __global__ void q4kp_mmvq(const uint4 * __restrict__ q4k, float * __restrict__ dst,
                                 const uint32_t G, const uint32_t N) {
    const uint32_t tid = threadIdx.y * 32u + threadIdx.x;
    const uint32_t row0 = (uint32_t) ROWS * blockIdx.x;
    uint32_t acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0u;
    // 9 uint4 per superblock of 8 groups: 1 header + 8 qs.  A lane owns one group,
    // so per row it reads 16 B of qs and, on is==0, the 16 B header => exactly 144 B/256.
    for (uint32_t g = tid; g < G; g += NWARPS * 32u) {
        const size_t sbIdx = g / 8;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const size_t base = ((size_t) (row0 + r) * (G / 8) + sbIdx) * 9;
            const uint4 qv = q4k[base + 1 + (g % 8)];
            uint32_t hdr = 0u;
            if ((g % 8) == 0) {
                const uint4 h = q4k[base];
                hdr = (h.x ^ h.y) ^ (h.z ^ h.w);
            }
            acc[r] ^= (qv.x ^ qv.y) ^ (qv.z ^ qv.w) ^ hdr;
        }
    }
    __shared__ uint32_t sm[NWARPS][ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        uint32_t v = acc[r];
        for (int off = 16; off > 0; off >>= 1) v ^= __shfl_xor_sync(0xffffffffffffffffull, v, off, 32);
        if (threadIdx.x == 0) sm[threadIdx.y][r] = v;
    }
    __syncthreads();
    if (tid < ROWS) {
        uint32_t v = 0u;
        for (int wi = 0; wi < NWARPS; ++wi) v ^= sm[wi][tid];
        if (row0 + tid < N) dst[row0 + tid] = __uint_as_float(v);
    }
}

// Transposed Q4_K byte layout: [group][row] 16 B qs + [superblock][row] 16 B header.
template <int NWARPS>
__launch_bounds__(NWARPS * 32, 1)
static __global__ void q4ktp_mmvq(const uint4 * __restrict__ qsT, const uint4 * __restrict__ metaT,
                                  float * __restrict__ dst, const uint32_t G, const uint32_t N,
                                  const uint32_t gsplit, const uint32_t gchunk) {
    const uint32_t lane = threadIdx.x;
    const uint32_t warp = threadIdx.y;
    const uint32_t row = (uint32_t) NWARPS * 32u * blockIdx.x + warp * 32u + lane;
    if (row >= N) return;
    const uint32_t g0 = (uint32_t) blockIdx.y * gchunk;
    const uint32_t g1 = min(g0 + gchunk, G);
    uint32_t acc = 0u;
    for (uint32_t g = g0; g < g1; ++g) {
        const uint4 qv = qsT[(size_t) g * N + row];
        uint32_t h = 0u;
        if ((g & 7u) == 0u) {
            const uint4 m = metaT[(size_t) (g >> 3) * N + row];
            h = (m.x ^ m.y) ^ (m.z ^ m.w);
        }
        acc ^= (qv.x ^ qv.y) ^ (qv.z ^ qv.w) ^ h;
    }
    if (gsplit == 1) dst[row] = __uint_as_float(acc);
    else             dst[(size_t) blockIdx.y * N + row] = __uint_as_float(acc);
}

// split-K combine
__global__ void reduce_add(float * __restrict__ dst, const float * __restrict__ src,
                           const uint32_t n, const uint32_t nsplit) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = 0.0f;
    for (uint32_t s = 0; s < nsplit; ++s) v += src[(size_t) s * n + i];
    dst[i] = v;
}

// row-major -> [group][row] one-time layout transform (uint4 elements)
template <int BS>
__global__ void transpose_u4(const uint4 * __restrict__ src, uint4 * __restrict__ dst,
                             const uint32_t G, const uint32_t N) {
    __shared__ uint4 tile[BS][BS + 1];
    const uint32_t r0 = blockIdx.y * BS, g0 = blockIdx.x * BS;
    const uint32_t r = r0 + threadIdx.y, g = g0 + threadIdx.x;
    if (r < N && g < G) tile[threadIdx.y][threadIdx.x] = src[(size_t) r * G + g];
    __syncthreads();
    const uint32_t r2 = r0 + threadIdx.x, g2 = g0 + threadIdx.y;
    if (r2 < N && g2 < G) dst[(size_t) g2 * N + r2] = tile[threadIdx.x][threadIdx.y];
}

// row-major -> [group][row] for the 4 B metadata plane
template <int BS>
__global__ void transpose_u32(const uint32_t * __restrict__ src, uint32_t * __restrict__ dst,
                              const uint32_t G, const uint32_t N) {
    __shared__ uint32_t tile[BS][BS + 1];
    const uint32_t r0 = blockIdx.y * BS, g0 = blockIdx.x * BS;
    const uint32_t r = r0 + threadIdx.y, g = g0 + threadIdx.x;
    if (r < N && g < G) tile[threadIdx.y][threadIdx.x] = src[(size_t) r * G + g];
    __syncthreads();
    const uint32_t r2 = r0 + threadIdx.x, g2 = g0 + threadIdx.y;
    if (r2 < N && g2 < G) dst[(size_t) g2 * N + r2] = tile[threadIdx.x][threadIdx.y];
}

// Q4_K block bytes -> transposed planes: qs[group][row] and header[sb][row]
__global__ void q4k_transpose(const uint8_t * __restrict__ src, uint8_t * __restrict__ qsT,
                              uint8_t * __restrict__ metaT, const uint32_t N, const uint32_t SB) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t tot = (size_t) N * SB;
    if (i >= tot) return;
    const uint32_t r = (uint32_t) (i / SB), sb = (uint32_t) (i % SB);
    const uint8_t * blk = src + ((size_t) r * SB + sb) * 144;
    uint4 h;
    memcpy(&h, blk, 16);
    ((uint4 *) metaT)[(size_t) sb * N + r] = h;
#pragma unroll
    for (int is = 0; is < 8; ++is) {
        uint4 q;
        memcpy(&q, blk + 16 + 16 * is, 16);
        ((uint4 *) qsT)[(size_t) (sb * 8 + is) * N + r] = q;
    }
}

// ------------------- host helpers: symmetric 4-bit re-quantization -------------
static inline float f16r(float v);
static inline uint16_t f16bits(float v);
// Q4_K group (q[32], s, b) -> symmetric 4-bit (q-8) with its own LSQ scale.
// Same fit as acc_variants.py's fit_sym: 3 starts x 6 LSQ iterations, pick best SSE.
static void fit_sym_host(const uint8_t q[32], float s, float b, uint8_t qout[32], float & s_out) {
    float w[32];
    for (int i = 0; i < 32; ++i) w[i] = s * (float) q[i] + b;
    float amax = 0.f;
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(w[i]));
    if (amax <= 0.f) {
        for (int i = 0; i < 32; ++i) qout[i] = 8;
        s_out = 0.f;
        return;
    }
    float best_s = amax / 7.5f, best_e = 3.4e38f;
    const float starts[3] = {1.0f, 0.94f, 0.88f};
    for (int st = 0; st < 3; ++st) {
        float sc = amax / 7.5f * starts[st];
        int qq[32];
        for (int it = 0; it < 6; ++it) {
            double num = 0.0, den = 0.0;
            for (int i = 0; i < 32; ++i) {
                int v = (int) lrintf(w[i] / sc) + 8;
                v = v < 0 ? 0 : (v > 15 ? 15 : v);
                qq[i] = v;
                const double d = (double) (v - 8);
                num += d * (double) w[i];
                den += d * d;
            }
            if (den > 0.0) sc = (float) (num / den);
            if (!(sc == sc) || fabsf(sc) < 1e-12f) sc = 1e-12f;
        }
        float e = 0.f;
        for (int i = 0; i < 32; ++i) {
            const float r = (float) (qq[i] - 8) * sc;
            e += (w[i] - r) * (w[i] - r);
        }
        if (e < best_e) {
            best_e = e;
            best_s = sc;
            for (int i = 0; i < 32; ++i) qout[i] = (uint8_t) qq[i];
        }
    }
    s_out = f16r(best_s);
}

// --------------------------- read-only layout probe -------------------------
// Same addressing and same bytes as the RQ4 kernel (16 B qs + 4 B sb per
// group, one group per lane, ROWS rows per block) but no decode at all: the
// memory ceiling a 5.0 bpw RQ4 kernel could reach on this access pattern.
template <int NWARPS, int ROWS>
__launch_bounds__(NWARPS * 32, 1)
static __global__ void probe_mmvq(const uint4 * __restrict__ qsg, const uint32_t * __restrict__ sbg,
                                  float * __restrict__ dst, const uint32_t G, const uint32_t N) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;
    const uint32_t row0 = (uint32_t) ROWS * blockIdx.x;

    uint32_t acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0u;

    for (uint32_t g = tid; g < G; g += NWARPS * 32) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const uint4 qv = qsg[(size_t) (row0 + r) * G + g];
            const uint32_t sd = sbg[(size_t) (row0 + r) * G + g];
            acc[r] ^= (qv.x ^ qv.y) ^ (qv.z ^ qv.w) ^ sd;
        }
    }

    __shared__ uint32_t sm[NWARPS][ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        uint32_t v = acc[r];
        for (int off = 16; off > 0; off >>= 1)
            v ^= __shfl_xor_sync(0xffffffffffffffffull, v, off, 32);
        if (lane == 0) sm[warp][r] = v;
    }
    __syncthreads();
    if (tid < ROWS) {
        uint32_t v = 0u;
#pragma unroll
        for (int wi = 0; wi < NWARPS; ++wi) v += sm[wi][tid];
        if (row0 + tid < N) dst[row0 + tid] = __uint_as_float(v);
    }
}

// ------------------------------- GGUF reader --------------------------------
enum gguf_type { GGUF_T_UINT8 = 0, GGUF_T_INT8, GGUF_T_UINT16, GGUF_T_INT16, GGUF_T_UINT32, GGUF_T_INT32,
                 GGUF_T_FLOAT32, GGUF_T_BOOL, GGUF_T_STRING, GGUF_T_ARRAY, GGUF_T_UINT64, GGUF_T_INT64,
                 GGUF_T_FLOAT64 };

#define GGML_TYPE_Q4_K 12

struct GgufTensor {
    std::string name;
    uint32_t type = 0;
    std::vector<uint64_t> ne;
    uint64_t offset = 0;
};

struct Gguf {
    FILE * f = nullptr;
    uint64_t n_kv = 0, n_tensors = 0, data_start = 0, alignment = 32;
    std::vector<GgufTensor> tensors;

    bool open(const char * path) {
        f = fopen(path, "rb");
        if (!f) { printf("cannot open %s\n", path); return false; }
        char magic[4];
        uint32_t version = 0;
        if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GGUF", 4) != 0) { printf("not a gguf\n"); return false; }
        if (fread(&version, 4, 1, f) != 1) return false;
        if (version != 3) { printf("gguf version %u unsupported\n", version); return false; }
        if (fread(&n_tensors, 8, 1, f) != 1 || fread(&n_kv, 8, 1, f) != 1) return false;

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key = rd_str();
            uint32_t t = rd_u32();
            if (key == "general.alignment" && t == GGUF_T_UINT32) alignment = rd_u32();
            else skip_value(t);
        }
        tensors.resize(n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            GgufTensor & tt = tensors[i];
            tt.name = rd_str();
            uint32_t nd = rd_u32();
            tt.ne.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) tt.ne[d] = rd_u64();
            tt.type = rd_u32();
            tt.offset = rd_u64();
        }
        data_start = (uint64_t) ftell(f);
        data_start = (data_start + alignment - 1) / alignment * alignment;
        return true;
    }

    std::string rd_str() {
        uint64_t n = rd_u64();
        std::string s(n, '\0');
        if (n && fread(&s[0], 1, n, f) != n) { printf("eof in string\n"); exit(1); }
        return s;
    }
    uint32_t rd_u32() { uint32_t v = 0; if (fread(&v, 4, 1, f) != 1) { printf("eof\n"); exit(1); } return v; }
    uint64_t rd_u64() { uint64_t v = 0; if (fread(&v, 8, 1, f) != 1) { printf("eof\n"); exit(1); } return v; }

    void skip_value(uint32_t t) {
        switch (t) {
            case GGUF_T_UINT8: case GGUF_T_INT8: case GGUF_T_BOOL:      fseek(f, 1, SEEK_CUR); break;
            case GGUF_T_UINT16: case GGUF_T_INT16:                     fseek(f, 2, SEEK_CUR); break;
            case GGUF_T_UINT32: case GGUF_T_INT32: case GGUF_T_FLOAT32: fseek(f, 4, SEEK_CUR); break;
            case GGUF_T_UINT64: case GGUF_T_INT64: case GGUF_T_FLOAT64: fseek(f, 8, SEEK_CUR); break;
            case GGUF_T_STRING: { uint64_t n = rd_u64(); fseek(f, (long) n, SEEK_CUR); } break;
            case GGUF_T_ARRAY: {
                uint32_t et = rd_u32();
                uint64_t n  = rd_u64();
                for (uint64_t i = 0; i < n; ++i) skip_value(et);
            } break;
            default: printf("bad gguf type %u\n", t); exit(1);
        }
    }

    const GgufTensor * find(const std::string & name) const {
        for (const auto & t : tensors) if (t.name == name) return &t;
        return nullptr;
    }
};

// ------------------------- host helpers: q8_1 quantize ----------------------
static void quantize_row_q8_1(const float * x, block_q8_1 * y, int64_t k) {
    const int nb = (int) (k / QK8_1);
    for (int i = 0; i < nb; i++) {
        float amax = 0.0f;
        for (int j = 0; j < QK8_1; j++) amax = fmaxf(amax, fabsf(x[i * QK8_1 + j]));
        const float d  = amax / 127.0f;
        const float id = d ? 1.0f / d : 0.0f;
        int sum = 0;
        int8_t qs[QK8_1];
        for (int j = 0; j < QK8_1; ++j) {
            const float v = x[i * QK8_1 + j] * id;
            qs[j] = (int8_t) roundf(v);
            sum += qs[j];
        }
        y[i].ds = __floats2half2_rn(d, (float) sum * d);
        memcpy(y[i].qs, qs, QK8_1);
    }
}

// ------------------- host helpers: Q4_K parse + repack ----------------------
struct SbParsed { uint8_t q[8][32]; float s[8]; float b[8]; };

static inline float h2f(uint16_t h) {
    __half x;
    memcpy(&x, &h, 2);
    return __half2float(x);
}

static void parse_sb(const block_q4_K & blk, SbParsed & o) {
    const float d = __half2float(__low2half(blk.dm));
    const float dmin = __half2float(__high2half(blk.dm));
    int sc[8], mn[8];
    for (int j = 0; j < 4; ++j) { sc[j] = blk.scales[j] & 63; mn[j] = blk.scales[j + 4] & 63; }
    for (int j = 0; j < 4; ++j) {
        sc[j + 4] = (blk.scales[8 + j] & 0xF) | ((blk.scales[j] >> 6) << 4);
        mn[j + 4] = (blk.scales[8 + j] >> 4) | ((blk.scales[4 + j] >> 6) << 4);
    }
    for (int j = 0; j < 4; ++j) {
        const uint8_t * qq = blk.qs + 32 * j;
        for (int h = 0; h < 2; ++h) {
            const int is = 2 * j + h;
            for (int l = 0; l < 32; ++l) o.q[is][l] = h ? (uint8_t) (qq[l] >> 4) : (uint8_t) (qq[l] & 0xF);
            o.s[is] = d * (float) sc[is];
            o.b[is] = -dmin * (float) mn[is];
        }
    }
}

static inline float f16r(float v) {   // round to fp16, back to float
    __half h = __float2half_rn(v);
    return __half2float(h);
}

static inline uint16_t f16bits(float v) {
    __half h = __float2half_rn(v);
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

// q[32] -> 16 B, nibble of weight k at p = k/2 + 4*(k%2)
static const int SHIFTS[8] = {0, 16, 4, 20, 8, 24, 12, 28};
static void pack_group(const uint8_t q[32], uint8_t out[16]) {
    for (int d = 0; d < 4; ++d) {
        uint32_t w = 0;
        for (int j = 0; j < 8; ++j) w |= (uint32_t) q[8 * d + j] << SHIFTS[j];
        memcpy(out + 4 * d, &w, 4);
    }
}

// --------- QB-66 / QB-84: 4.5 bpw shared decode model (see bench/qb/*.py) ----
// QB66: per group one 12-bit field = s6 | (b6 << 6); 1.5 B/group packed;
//       per 256 weights one half2(ds, db) with db < 0 (bias is always <= 0 for
//       Q4_K data), so b = db * b6 and s = ds * s6 with s6,b6 in [0,63].
//       Because Q4_K's own scales are 6-bit integers on one fp16 base, this
//       reproduces the source metadata EXACTLY (0 added error) at 4.5 bpw.
// QB84: INT8 scale + INT4 bias, the "simple extraction" idea: one byte per
//       group for s (0..255 on ds = smax/255) and one nibble per group for |b|
//       (0..15 on db = -bmax/15).  Same 4.5 bpw, same 1.5 B/group.
static void qb45_meta(const SbParsed & p, int kind, float s[8], float b[8],
                      int cs[8], int cb[8], uint16_t & ds_bits, uint16_t & db_bits) {
    float smax = 0.f, bmax = 0.f;
    for (int g = 0; g < 8; ++g) {
        smax = std::max(smax, fabsf(p.s[g]));
        bmax = std::max(bmax, fabsf(p.b[g]));
    }
    const int hi = (kind == 0) ? 63 : 255;
    const int hi_b = (kind == 0) ? 63 : 15;
    const float ds = f16r(smax > 0.f ? smax / (float) hi : 0.f);
    const float db = f16r(bmax > 0.f ? -bmax / (float) hi_b : 0.f);
    ds_bits = f16bits(ds);
    db_bits = f16bits(db);
    for (int g = 0; g < 8; ++g) {
        int si = ds > 0.f ? (int) lrintf(p.s[g] / ds) : 0;
        int bi = db < 0.f ? (int) lrintf(p.b[g] / db) : 0;
        si = std::max(0, std::min(hi, si));
        bi = std::max(0, std::min(hi_b, bi));
        cs[g] = si;
        cb[g] = bi;
        s[g] = ds * (float) si;
        b[g] = db * (float) bi;
    }
}

// per-variant row layout, in bytes
static size_t row_q4k(int K) { return (size_t) K / QK_K * sizeof(block_q4_K); }
static size_t row_lite(int K) { return (size_t) K / QK_K * sizeof(block_lite); }
static size_t row_rq4(int K) { return (size_t) K / 2 + (size_t) K / 8; }          // qs + sb plane
static size_t row_qb(int K)  { return (size_t) K / 2 + (size_t) K / 16 + (size_t) K / 64; }

// ------------------------------- variant table ------------------------------
struct VarInfo { const char * name; double bpw; const char * note; int refvar; };
static const VarInfo kVar[17] = {
    {"Q4K",    4.5,   "shipped Q4_K block, packed 6-bit scales, dp4a dots", 0},
    {"LITE",   5.0,   "Q4_K nibbles+dots, metadata = ready half2(s,b)",     1},
    {"RQ4-V0", 5.0,   "RQ4 layout, mask 0x000F000F, sub 1024, v_fma_mix",   2},
    {"RQ4-V2", 5.0,   "RQ4 layout, odd pairs 0x00F000F0 + x/16",            3},
    {"RQ4-Vh", 5.0,   "RQ4 layout, packed half2 FMA accumulation (lossy)",  4},
    {"QB",     4.625, "RQ4 nibbles, int8 s,b + shared fp16 pair per 256",   5},
    {"PROBE",  5.0,   "read-only: same RQ4 addressing, no decode (ceiling)", -1},
    {"RQ4-T",  5.0,   "RQ4 transposed [group][row], one lane per output row", 2},
    {"RQ4-Tp", 5.0,   "read-only probe of the transposed RQ4 layout",       -1},
    {"Q4K-p",  4.5,   "read-only probe of shipped Q4_K bytes, row-major",   -1},
    {"Q4K-Tp", 4.5,   "read-only probe of Q4_K bytes, transposed",          -1},
    {"RQ4-Sp", 4.5,   "RQ4-S planar: qs plane + 2 B scale plane, 2 streams", 11},
    {"RQ4-Si", 4.5,   "RQ4-S interleaved 144 B record (1 stream, 2 loads)",  11},
    {"RQ4-Spp", 4.5,  "read-only probe of the RQ4-S planar layout",         -1},
    {"RQ4-Sip", 4.5,  "read-only probe of the RQ4-S interleaved layout",    -1},
    {"QB66",   4.5,   "12-bit s6|b6 field/group + half2(ds,db)/256, 63-level grid", 15},
    {"QB84",   4.5,   "int8 s byte + int4 |b| nibble + half2(ds,db)/256",   16},
};
static const int kNBpw = 17;
#define VAR_T_RQ4   7
#define VAR_T_PROBE 8
#define VAR_T_Q4KP  9
#define VAR_T_Q4KTP 10
#define VAR_QB      5
#define VAR_PROBE   6
#define VAR_SP      11
#define VAR_SI      12
#define VAR_SPP     13
#define VAR_SIP     14
#define VAR_QB66    15
#define VAR_QB84    16

static const char * kTensor[4] = {
    "token_embd.weight",       // lm_head 256000 x 2048
    "blk.0.ffn_gate.weight",   // ffn_gate/up 16384 x 2048
    "blk.10.ffn_down.weight",  // ffn_down 2048 x 16384
    "blk.0.attn_q.weight",     // attn_q 2048 x 2048
};
static const char * kShapeName[4] = {
    "lm_head   256000x2048", "ffn_gate/up 16384x2048", "ffn_down    2048x16384", "attn_q/out  2048x2048",
};

// ---------------------------------- timing ---------------------------------
struct Stats { double p50, mean; };

static Stats time_iters(const std::function<void()> & fn, int iters, std::vector<hipEvent_t> & pool) {
    for (int i = 0; i <= iters; ++i) HIP_CHECK(hipEventRecord(pool[i], 0));
    for (int i = 0; i < iters; ++i) {
        fn();
        HIP_CHECK(hipEventRecord(pool[i + 1], 0));
    }
    HIP_CHECK(hipDeviceSynchronize());
    float tot = 0.f;
    HIP_CHECK(hipEventElapsedTime(&tot, pool[0], pool[iters]));
    std::vector<double> t(iters);
    for (int i = 0; i < iters; ++i) {
        float ms = 0.f;
        HIP_CHECK(hipEventElapsedTime(&ms, pool[i], pool[i + 1]));
        t[i] = ms;
    }
    std::sort(t.begin(), t.end());
    Stats s;
    s.p50  = t[iters / 2];
    s.mean = tot / (double) iters;
    return s;
}

// --------------------------------- launchers -------------------------------
struct Dev {
    void * q4k = nullptr;
    void * lite = nullptr;
    void * rq4_qs = nullptr;
    void * rq4_sb = nullptr;
    void * qb_qs = nullptr;
    void * qb_s = nullptr;
    void * qb_ds = nullptr;
    void * q45_m = nullptr;    // QB66 metadata plane (12 B per 256)
    void * q45_d = nullptr;    // QB66 half2(ds,db) per 256
    void * q84_m = nullptr;    // QB84 metadata plane (8 s bytes + 4 nibble bytes per 256)
    void * q84_d = nullptr;    // QB84 half2(ds,db) per 256
    void * t_qs = nullptr;    // transposed [group][row] qs
    void * t_sb = nullptr;    // transposed [group][row] sb
    void * kt_qs = nullptr;   // transposed Q4_K qs
    void * kt_meta = nullptr; // transposed Q4_K headers [sb][row]
    void * s_qs = nullptr;    // RQ4-S planar qs
    void * s_sc = nullptr;    // RQ4-S planar fp16 scale plane
    void * s_rec = nullptr;   // RQ4-S interleaved 144 B records
    float * part = nullptr;   // split-K partials (gsplit*N)
    void * x2 = nullptr;     // fp16 x, group-major (4 uint4 per group)
    void * x2v2 = nullptr;   // fp16 x with odd pair slots pre-divided by 16
    float * sx = nullptr;    // per-group sum of x (fp32, computed in double on host)
    float * y = nullptr;
    void * xq = nullptr;     // q8_1 blocks for Q4K/LITE
};
static int g_ksplit = 1;     // split-K factor for the transposed kernels

template <int NWARPS, int ROWS>
static void launch_q4k(const Dev & d, int N, int K) {
    dim3 block(32, NWARPS);
    dim3 grid((N + ROWS - 1) / ROWS);
    mul_mat_vec_q4_K_1<NWARPS, ROWS><<<grid, block>>>(
        d.q4k, d.xq, d.y, (uint32_t) K, (uint32_t) (K / QK_K), (uint32_t) N);
}
template <int NWARPS, int ROWS>
static void launch_lite(const Dev & d, int N, int K) {
    dim3 block(32, NWARPS);
    dim3 grid((N + ROWS - 1) / ROWS);
    mul_mat_vec_lite_1<NWARPS, ROWS><<<grid, block>>>(
        d.lite, d.xq, d.y, (uint32_t) K, (uint32_t) (K / QK_K), (uint32_t) N);
}
template <int NWARPS, int ROWS, int VAR>
static void launch_rq4(const Dev & d, int N, int K) {
    dim3 block(32, NWARPS);
    dim3 grid((N + ROWS - 1) / ROWS);
    const uint4 * x4 = (const uint4 *) (VAR == 3 ? d.x2v2 : d.x2);
    rq4_mmvq<NWARPS, ROWS, VAR><<<grid, block>>>(
        (const uint4 *) d.rq4_qs, (const uint32_t *) d.rq4_sb, x4, d.sx, d.y,
        (uint32_t) (K / 32), (uint32_t) N);
}
template <int NWARPS, int ROWS>
static void launch_qb(const Dev & d, int N, int K) {
    dim3 block(32, NWARPS);
    dim3 grid((N + ROWS - 1) / ROWS);
    qb_mmvq<NWARPS, ROWS><<<grid, block>>>(
        (const uint4 *) d.qb_qs, (const uint16_t *) d.qb_s, (const uint32_t *) d.qb_ds,
        (const uint4 *) d.x2, d.sx, d.y, (uint32_t) (K / 32), (uint32_t) N);
}
template <int NWARPS, int ROWS>
static void launch_qb45(const Dev & d, int N, int K, int kind) {
    dim3 block(32, NWARPS);
    dim3 grid((N + ROWS - 1) / ROWS);
    if (kind == 0)
        qb45_mmvq<NWARPS, ROWS, 0><<<grid, block>>>(
            (const uint4 *) d.qb_qs, (const uint8_t *) d.q45_m, (const uint32_t *) d.q45_d,
            (const uint4 *) d.x2, d.sx, d.y, (uint32_t) (K / 32), (uint32_t) N);
    else
        qb45_mmvq<NWARPS, ROWS, 1><<<grid, block>>>(
            (const uint4 *) d.qb_qs, (const uint8_t *) d.q84_m, (const uint32_t *) d.q84_d,
            (const uint4 *) d.x2, d.sx, d.y, (uint32_t) (K / 32), (uint32_t) N);
}
template <int NWARPS, int ROWS>
static void launch_probe(const Dev & d, int N, int K) {
    dim3 block(32, NWARPS);
    dim3 grid((N + ROWS - 1) / ROWS);
    probe_mmvq<NWARPS, ROWS><<<grid, block>>>(
        (const uint4 *) d.rq4_qs, (const uint32_t *) d.rq4_sb, d.y, (uint32_t) (K / 32), (uint32_t) N);
}

// --- transposed variants: grid.y = split-K, gchunk = groups per split ---
static inline uint32_t tchunk(uint32_t G, int nsplit) {
    return (G + (uint32_t) nsplit - 1) / (uint32_t) nsplit;
}
template <int NWARPS>
static void launch_rq4t(const Dev & d, int N, int K, int var) {
    const uint32_t G = (uint32_t) (K / 32);
    int ns = g_ksplit;
    if (ns <= 0) {   // auto: fill the GPU with ~80k threads, but never split below 4 groups
        const int target = 81920;
        ns = (int) ((target + N - 1) / N);
        if (ns < 1) ns = 1;
        if (ns > (int) G / 4) ns = (int) G / 4;
        if (ns < 1) ns = 1;
    }
    const uint32_t chunk = tchunk(G, ns);
    const int nsplit = (int) ((G + chunk - 1) / chunk);
    float * out = (nsplit == 1) ? d.y : d.part;
    dim3 block(32, NWARPS);
    dim3 grid((uint32_t) ((N + NWARPS * 32 - 1) / (NWARPS * 32)), (uint32_t) nsplit);
    if (var == VAR_T_RQ4)
        rq4t_mmvq<NWARPS, 2><<<grid, block>>>(
            (const uint4 *) d.t_qs, (const uint32_t *) d.t_sb, (const uint4 *) d.x2, d.sx,
            out, G, (uint32_t) N, (uint32_t) nsplit, chunk);
    else if (var == VAR_T_PROBE)
        rq4tp_mmvq<NWARPS><<<grid, block>>>(
            (const uint4 *) d.t_qs, (const uint32_t *) d.t_sb, out, G, (uint32_t) N,
            (uint32_t) nsplit, chunk);
    else if (var == VAR_T_Q4KTP)
        q4ktp_mmvq<NWARPS><<<grid, block>>>(
            (const uint4 *) d.kt_qs, (const uint4 *) d.kt_meta, out, G, (uint32_t) N,
            (uint32_t) nsplit, chunk);
    if (nsplit > 1) {
        const int rb = 256;
        reduce_add<<<(N + rb - 1) / rb, rb>>>(d.y, d.part, (uint32_t) N, (uint32_t) nsplit);
    }
}
template <int NWARPS, int ROWS>
static void launch_q4kp(const Dev & d, int N, int K) {
    dim3 block(32, NWARPS);
    dim3 grid((N + ROWS - 1) / ROWS);
    q4kp_mmvq<NWARPS, ROWS><<<grid, block>>>(
        (const uint4 *) d.q4k, d.y, (uint32_t) (K / 32), (uint32_t) N);
}

template <int NWARPS, int ROWS>
static void launch_rq4s(const Dev & d, int N, int K, int var) {
    dim3 block(32, NWARPS);
    dim3 grid((N + ROWS - 1) / ROWS);
    const uint32_t G = (uint32_t) (K / 32);
    switch (var) {
        case VAR_SP:
            rq4s_p_mmvq<NWARPS, ROWS><<<grid, block>>>(
                (const uint4 *) d.s_qs, (const __half *) d.s_sc, (const uint4 *) d.x2, d.y, G, (uint32_t) N);
            break;
        case VAR_SI:
            rq4s_i_mmvq<NWARPS, ROWS><<<grid, block>>>(
                (const uint4 *) d.s_rec, (const uint4 *) d.x2, d.y, G, (uint32_t) N);
            break;
        case VAR_SPP:
            rq4s_pp_mmvq<NWARPS, ROWS><<<grid, block>>>(
                (const uint4 *) d.s_qs, (const __half *) d.s_sc, d.y, G, (uint32_t) N);
            break;
        case VAR_SIP:
            rq4s_ip_mmvq<NWARPS, ROWS><<<grid, block>>>(
                (const uint4 *) d.s_rec, d.y, G, (uint32_t) N);
            break;
    }
}

#define FOR_CFG(CALL)                                                           \
    do {                                                                        \
        if (nw == 1 && rw == 1) CALL(1, 1);                                      \
        else if (nw == 1 && rw == 2) CALL(1, 2);                                 \
        else if (nw == 1 && rw == 4) CALL(1, 4);                                 \
        else if (nw == 2 && rw == 1) CALL(2, 1);                                 \
        else if (nw == 2 && rw == 2) CALL(2, 2);                                 \
        else if (nw == 2 && rw == 4) CALL(2, 4);                                 \
        else if (nw == 4 && rw == 1) CALL(4, 1);                                 \
        else if (nw == 4 && rw == 2) CALL(4, 2);                                 \
        else if (nw == 4 && rw == 4) CALL(4, 4);                                 \
        else if (nw == 8 && rw == 1) CALL(8, 1);                                 \
        else if (nw == 8 && rw == 2) CALL(8, 2);                                 \
        else if (nw == 8 && rw == 4) CALL(8, 4);                                 \
    } while (0)

template <int NW, int RW>
static void call_var(int var, const Dev & d, int N, int K) {
    switch (var) {
        case 0: launch_q4k<NW, RW>(d, N, K); break;
        case 1: launch_lite<NW, RW>(d, N, K); break;
        case 2: launch_rq4<NW, RW, 2>(d, N, K); break;
        case 3: launch_rq4<NW, RW, 3>(d, N, K); break;
        case 4: launch_rq4<NW, RW, 4>(d, N, K); break;
        case VAR_QB: launch_qb<NW, RW>(d, N, K); break;
        case VAR_QB66: launch_qb45<NW, RW>(d, N, K, 0); break;
        case VAR_QB84: launch_qb45<NW, RW>(d, N, K, 1); break;
        case VAR_PROBE: launch_probe<NW, RW>(d, N, K); break;
        case VAR_T_Q4KP: launch_q4kp<NW, RW>(d, N, K); break;
        case VAR_SP: case VAR_SI: case VAR_SPP: case VAR_SIP:
            launch_rq4s<NW, RW>(d, N, K, var); break;
        default: break;
    }
}

// transposed kernels ignore ROWS; they are launched through this separate path
static void launch_tvar(int var, int nw, const Dev & d, int N, int K) {
    switch (nw) {
        case 1: launch_rq4t<1>(d, N, K, var); break;
        case 2: launch_rq4t<2>(d, N, K, var); break;
        case 4: launch_rq4t<4>(d, N, K, var); break;
        case 8: launch_rq4t<8>(d, N, K, var); break;
        default: break;
    }
}
static inline bool is_tvar(int v) {
    return v == VAR_T_RQ4 || v == VAR_T_PROBE || v == VAR_T_Q4KTP;
}

static void launch_var(int var, int nw, int rw, const Dev & d, int N, int K) {
    if (is_tvar(var)) { launch_tvar(var, nw, d, N, K); return; }
#define CALL_VAR(NW, RW) call_var<NW, RW>(var, d, N, K)
    FOR_CFG(CALL_VAR);
#undef CALL_VAR
}

// ----------------------------------- main ----------------------------------
int main(int argc, char ** argv) {
    std::string gguf_path, tensor_name;
    int N = 2048, K = 2048;
    int iters = 60, rounds = 3, pause_ms = 400, ref_rows = 2048, burst = 0;
    bool do_sweep = false, do_list = false, do_shapes = false;
    std::vector<int> variants;
    std::vector<std::pair<int, std::pair<int, int>>> only;   // (var, nw, rw)

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { return std::string(argv[++i]); };
        if (a == "--gguf") gguf_path = nx();
        else if (a == "--tensor") tensor_name = nx();
        else if (a == "--n") N = atoi(nx().c_str());
        else if (a == "--k") K = atoi(nx().c_str());
        else if (a == "--iters") iters = atoi(nx().c_str());
        else if (a == "--rounds") rounds = atoi(nx().c_str());
        else if (a == "--pause") pause_ms = atoi(nx().c_str());
        else if (a == "--refrows") ref_rows = atoi(nx().c_str());
        else if (a == "--burst") burst = atoi(nx().c_str());
        else if (a == "--ksplit") g_ksplit = std::max(1, atoi(nx().c_str()));
        else if (a == "--sweep") do_sweep = true;
        else if (a == "--list") do_list = true;
        else if (a == "--shapes") do_shapes = true;
        else if (a == "--variants") {
            variants.clear();
            std::string s = nx();
            size_t p = 0;
            while (p < s.size()) {
                size_t q = s.find(',', p);
                if (q == std::string::npos) q = s.size();
                variants.push_back(atoi(s.substr(p, q - p).c_str()));
                p = q + 1;
            }
        } else if (a == "--only") {
            int v = 0, w = 0, r = 0;
            if (sscanf(nx().c_str(), "%d,%d,%d", &v, &w, &r) != 3) { printf("bad --only v,w,r\n"); return 1; }
            only.push_back({v, {w, r}});
        } else { printf("unknown arg %s\n", a.c_str()); return 1; }
    }

    Gguf g;
    if (!gguf_path.empty() && !g.open(gguf_path.c_str())) return 1;

    if (do_list) {
        printf("# gguf %s: %llu tensors, alignment %llu\n", gguf_path.c_str(),
               (unsigned long long) g.n_tensors, (unsigned long long) g.alignment);
        printf("# %-44s %6s %10s %10s %10s\n", "name", "type", "ne0(K)", "ne1(N)", "MB");
        for (const auto & t : g.tensors) {
            if (t.ne.size() < 2) continue;
            const bool q4k = t.type == GGML_TYPE_Q4_K;
            printf("  %-44s %6u %10llu %10llu %10.2f%s\n", t.name.c_str(), t.type,
                   (unsigned long long) t.ne[0], (unsigned long long) t.ne[1],
                   (double) t.ne[0] * t.ne[1] * (q4k ? 4.5 / 8 : 1) / 1048576.0,
                   q4k ? "  Q4_K" : "");
        }
        return 0;
    }

    if (variants.empty()) variants = {0, 1, 2, 5, 6};
    bool need_lite = false, need_qb = false, need_t = false, need_s = false, need_q45 = false;
    for (int v : variants) {
        if (v == 0 || v == 1) need_lite = true;
        if (v == VAR_QB) need_qb = true;
        if (v == VAR_QB66 || v == VAR_QB84) need_q45 = true;
        if (is_tvar(v)) need_t = true;
        if (v >= VAR_SP && v <= VAR_SIP) need_s = true;
    }
    for (auto & o : only) {
        if (o.first == 0 || o.first == 1) need_lite = true;
        if (o.first == VAR_QB) need_qb = true;
        if (o.first == VAR_QB66 || o.first == VAR_QB84) need_q45 = true;
        if (is_tvar(o.first)) need_t = true;
        if (o.first >= VAR_SP && o.first <= VAR_SIP) need_s = true;
    }

    // hip device info
    int devId = 0;
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDevice(&devId));
    HIP_CHECK(hipGetDeviceProperties(&prop, devId));
    const double clk_ghz = prop.clockRate / 1e6;     // kHz -> GHz (max boost)
    const int ncu = prop.multiProcessorCount;
    printf("# device %s | %.2f GHz (props) | %d CU | PEAK=%.0f GB/s\n", prop.name, clk_ghz, ncu, PEAK_GBS);

    std::vector<std::string> tensors;
    if (do_shapes) {
        for (int i = 0; i < 4; ++i) tensors.push_back(kTensor[i]);
    } else if (!tensor_name.empty()) {
        tensors.push_back(tensor_name);
    } else {
        tensors.push_back("blk.0.attn_q.weight");
    }

    for (size_t ti = 0; ti < tensors.size(); ++ti) {
        const GgufTensor * t = g.find(tensors[ti]);
        if (!t) { printf("tensor %s not found\n", tensors[ti].c_str()); continue; }
        if (t->type != GGML_TYPE_Q4_K) { printf("tensor %s is type %u, not Q4_K\n", tensors[ti].c_str(), t->type); continue; }
        K = (int) t->ne[0];
        N = (int) t->ne[1];
        if (K % QK_K) { printf("K=%d not a multiple of %d\n", K, QK_K); continue; }
        const int G = K / 32, SB = K / 256;
        const char * shape_name = do_shapes ? kShapeName[ti] : tensors[ti].c_str();

        // ---------------- device buffers ----------------
        Dev d;
        const size_t b_q4k = (size_t) N * row_q4k(K);
        const size_t b_lite = (size_t) N * row_lite(K);
        const size_t b_qs = (size_t) N * G * 16;
        const size_t b_sb = (size_t) N * G * 4;
        const size_t b_qbs = (size_t) N * G * 2;
        const size_t b_qbds = (size_t) N * SB * 4;
        HIP_CHECK(hipMalloc(&d.q4k, b_q4k));
        if (need_lite) HIP_CHECK(hipMalloc(&d.lite, b_lite));
        HIP_CHECK(hipMalloc(&d.rq4_qs, b_qs));
        HIP_CHECK(hipMalloc(&d.rq4_sb, b_sb));
        if (need_qb || need_q45) HIP_CHECK(hipMalloc(&d.qb_qs, b_qs));   // qs plane is shared
        if (need_qb) {
            HIP_CHECK(hipMalloc(&d.qb_s, b_qbs));
            HIP_CHECK(hipMalloc(&d.qb_ds, b_qbds));
        }
        if (need_q45) {
            HIP_CHECK(hipMalloc(&d.q45_m, (size_t) N * (size_t) (K * 3 / 64)));
            HIP_CHECK(hipMalloc(&d.q45_d, b_qbds));
            HIP_CHECK(hipMalloc(&d.q84_m, (size_t) N * (size_t) (K * 3 / 64)));
            HIP_CHECK(hipMalloc(&d.q84_d, b_qbds));
        }
        if (need_s) {
            HIP_CHECK(hipMalloc(&d.s_qs, b_qs));
            HIP_CHECK(hipMalloc(&d.s_sc, (size_t) N * G * 2));
            HIP_CHECK(hipMalloc(&d.s_rec, (size_t) N * SB * 144));
        }
        if (need_t) {
            int ns_eff = g_ksplit;
            if (ns_eff <= 0) {
                const int target = 81920;
                ns_eff = (int) ((target + N - 1) / N);
                if (ns_eff < 1) ns_eff = 1;
                if (ns_eff > G / 4) ns_eff = G / 4;
                if (ns_eff < 1) ns_eff = 1;
            }
            HIP_CHECK(hipMalloc(&d.t_qs, b_qs));
            HIP_CHECK(hipMalloc(&d.t_sb, b_sb));
            HIP_CHECK(hipMalloc(&d.kt_qs, b_qs));
            HIP_CHECK(hipMalloc(&d.kt_meta, (size_t) N * SB * 16));
            HIP_CHECK(hipMalloc((void **) &d.part, (size_t) N * (size_t) ns_eff * 4));
        }
        HIP_CHECK(hipMalloc(&d.x2, (size_t) K * 2));
        HIP_CHECK(hipMalloc(&d.x2v2, (size_t) K * 2));
        HIP_CHECK(hipMalloc((void **) &d.sx, (size_t) G * 4));
        HIP_CHECK(hipMalloc((void **) &d.y, (size_t) N * 4));
        HIP_CHECK(hipMalloc(&d.xq, (size_t) (K / QK8_1) * sizeof(block_q8_1)));
        HIP_CHECK(hipMemset(d.y, 0, (size_t) N * 4));

        // ---------------- x, q8_1 x, S_x ----------------
        std::vector<float> xf((size_t) K);
        {
            uint32_t s = 999;
            for (int i = 0; i < K; ++i) {
                s = s * 1664525u + 1013904223u;
                xf[i] = 2.0f * (float) ((s >> 8) & 0xFFFF) / 65535.0f - 1.0f;
            }
        }
        std::vector<block_q8_1> xq((size_t) K / QK8_1);
        quantize_row_q8_1(xf.data(), xq.data(), K);
        HIP_CHECK(hipMemcpy(d.xq, xq.data(), xq.size() * sizeof(block_q8_1), hipMemcpyHostToDevice));

        // fp16 activation, group-major layout: per group 4 uint4 = 16 half2
        std::vector<uint16_t> xh((size_t) K);
        std::vector<uint16_t> xh2((size_t) K);
        std::vector<float> sxf((size_t) G);
        for (int i = 0; i < K; ++i) xh[i] = f16bits(xf[i]);
        for (int gI = 0; gI < G; ++gI) {
            double sum = 0.0;
            for (int l = 0; l < 32; ++l) sum += (double) h2f(xh[(size_t) gI * 32 + l]);
            sxf[gI] = (float) sum;
        }
        // V2 activation: odd pair slots (t = 1,3) pre-divided by 16
        for (int i = 0; i < K; ++i) {
            const int t = (i & 7) >> 1;   // pair index within the dword
            if (t & 1) xh2[i] = f16bits(h2f(xh[i]) * 0.0625f);
            else       xh2[i] = xh[i];
        }
        HIP_CHECK(hipMemcpy(d.x2, xh.data(), (size_t) K * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d.x2v2, xh2.data(), (size_t) K * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d.sx, sxf.data(), (size_t) G * 4, hipMemcpyHostToDevice));

        // ---------------- build the six representations, chunked ----------------
        const size_t rowb = (size_t) K / QK_K * sizeof(block_q4_K);
        const int chunk_rows = (int) std::max<size_t>(1, ((size_t) 6 << 20) / rowb);   // ~6 MB of raw per chunk
        std::vector<uint8_t> raw((size_t) chunk_rows * rowb);
        std::vector<block_lite> hl((size_t) chunk_rows * SB);
        std::vector<uint8_t> hqs((size_t) chunk_rows * (size_t) K / 2);
        std::vector<uint32_t> hsb((size_t) chunk_rows * G);
        std::vector<uint8_t> hsq, hrec;
        std::vector<uint16_t> hss;
        if (need_s) {
            hsq.resize((size_t) chunk_rows * (size_t) K / 2);
            hss.resize((size_t) chunk_rows * G);
            hrec.resize((size_t) chunk_rows * SB * 144);
        }
        std::vector<uint16_t> hqbs((size_t) chunk_rows * G);
        std::vector<uint32_t> hqbds((size_t) chunk_rows * SB);
        std::vector<uint8_t> hq45m, hq84m;
        std::vector<uint32_t> hq45d, hq84d;
        if (need_q45) {
            const size_t mb = (size_t) (K * 3 / 64);
            hq45m.resize((size_t) chunk_rows * mb);
            hq84m.resize((size_t) chunk_rows * mb);
            hq45d.resize((size_t) chunk_rows * SB);
            hq84d.resize((size_t) chunk_rows * SB);
        }

        auto t_build0 = std::chrono::steady_clock::now();
        for (int r0 = 0; r0 < N; r0 += chunk_rows) {
            const int rows = std::min(chunk_rows, N - r0);
            if (fseek(g.f, (long) (g.data_start + t->offset + (uint64_t) r0 * rowb), SEEK_SET) != 0) {
                printf("seek failed\n"); return 1;
            }
            if (fread(raw.data(), 1, (size_t) rows * rowb, g.f) != (size_t) rows * rowb) {
                printf("read failed\n"); return 1;
            }
            HIP_CHECK(hipMemcpy((uint8_t *) d.q4k + (size_t) r0 * rowb, raw.data(),
                                (size_t) rows * rowb, hipMemcpyHostToDevice));
            for (int r = 0; r < rows; ++r) {
                const block_q4_K * blk = (const block_q4_K *) (raw.data() + (size_t) r * rowb);
                block_lite * lb = &hl[(size_t) r * SB];
                uint8_t * qrow = &hqs[(size_t) r * (K / 2)];
                uint32_t * srow = &hsb[(size_t) r * G];
                uint16_t * qbs = &hqbs[(size_t) r * G];
                uint32_t * qbds = &hqbds[(size_t) r * SB];
                uint8_t * m45 = need_q45 ? &hq45m[(size_t) r * (size_t) (K * 3 / 64)] : nullptr;
                uint8_t * m84 = need_q45 ? &hq84m[(size_t) r * (size_t) (K * 3 / 64)] : nullptr;
                uint32_t * d45 = need_q45 ? &hq45d[(size_t) r * SB] : nullptr;
                uint32_t * d84 = need_q45 ? &hq84d[(size_t) r * SB] : nullptr;
                uint8_t * sqrow = need_s ? &hsq[(size_t) r * (K / 2)] : nullptr;
                uint16_t * ssrow = need_s ? &hss[(size_t) r * G] : nullptr;
                uint8_t * recrow = need_s ? &hrec[(size_t) r * SB * 144] : nullptr;
                for (int bI = 0; bI < SB; ++bI) {
                    SbParsed p;
                    parse_sb(blk[bI], p);
                    memcpy(lb[bI].qs, blk[bI].qs, 128);
                    // QB shared scales for this superblock
                    float smax = 0.f, bmax = 0.f;
                    for (int gI = 0; gI < 8; ++gI) {
                        smax = std::max(smax, p.s[gI]);
                        bmax = std::max(bmax, fabsf(p.b[gI]));
                    }
                    const float ds = smax > 0.f ? smax / 127.0f : 0.f;
                    const float db = bmax > 0.f ? bmax / 127.0f : 0.f;
                    uint16_t dsb[2] = {f16bits(ds), f16bits(db)};
                    memcpy(&qbds[bI], dsb, 4);
                    // ---- QB66 / QB84 metadata for this superblock
                    int cs66[8], cb66[8], cs84[8], cb84[8];
                    float s66d[8], b66d[8], s84d[8], b84d[8];
                    uint16_t ds66 = 0, db66 = 0, ds84 = 0, db84 = 0;
                    if (need_q45) {
                        qb45_meta(p, 0, s66d, b66d, cs66, cb66, ds66, db66);
                        qb45_meta(p, 1, s84d, b84d, cs84, cb84, ds84, db84);
                        uint16_t pr66[2] = {ds66, db66};
                        memcpy(&d45[bI], pr66, 4);
                        uint16_t pr84[2] = {ds84, db84};
                        memcpy(&d84[bI], pr84, 4);
                        memset(m45 + (size_t) bI * 12, 0, 12);
                        memset(m84 + (size_t) bI * 12, 0, 12);
                    }
                    for (int gI = 0; gI < 8; ++gI) {
                        const float s16 = f16r(p.s[gI]);
                        const float b16 = f16r(p.b[gI]);
                        uint16_t sb2[2] = {f16bits(s16), f16bits(b16)};
                        memcpy(&lb[bI].sb[gI], sb2, 4);
                        memcpy(&srow[(size_t) bI * 8 + gI], sb2, 4);
                        pack_group(p.q[gI], qrow + (size_t) bI * 128 + (size_t) gI * 16);
                        int si = ds > 0.f ? (int) lrintf(p.s[gI] / ds) : 0;
                        int bi = db > 0.f ? (int) lrintf(p.b[gI] / db) : 0;
                        si = std::max(-127, std::min(127, si));
                        bi = std::max(-127, std::min(127, bi));
                        qbs[(size_t) bI * 8 + gI] = (uint16_t) ((uint8_t) (int8_t) si) |
                                                    (uint16_t) ((uint16_t) (uint8_t) (int8_t) bi << 8);
                        if (need_q45) {
                            // QB66: 12-bit field at bit 12*gI of the 12-byte block
                            uint32_t f = (uint32_t) (cs66[gI] & 63) |
                                         ((uint32_t) (cb66[gI] & 63) << 6);
                            uint32_t bit = (uint32_t) gI * 12u;
                            uint32_t byte = bit >> 3, sh = bit & 7u;
                            uint8_t * b66 = m45 + (size_t) bI * 12 + byte;
                            uint32_t v = f << sh;
                            b66[0] |= (uint8_t) (v & 0xFF);
                            b66[1] |= (uint8_t) ((v >> 8) & 0xFF);
                            b66[2] |= (uint8_t) ((v >> 16) & 0xFF);
                            // QB84: s byte at gI, |b| nibble at 8 + gI/2
                            uint8_t * b84 = m84 + (size_t) bI * 12;
                            b84[gI] = (uint8_t) cs84[gI];
                            uint8_t nb = (uint8_t) (cb84[gI] & 0xF);
                            b84[8 + (gI >> 1)] |= (uint8_t) ((gI & 1) ? (nb << 4) : nb);
                        }
                        if (need_s) {
                            uint8_t qsym[32];
                            float ss = 0.f;
                            fit_sym_host(p.q[gI], p.s[gI], p.b[gI], qsym, ss);
                            const uint16_t s16b = f16bits(ss);
                            uint8_t * dstq = sqrow + (size_t) bI * 128 + (size_t) gI * 16;
                            pack_group(qsym, dstq);
                            ssrow[(size_t) bI * 8 + gI] = s16b;
                            uint8_t * rec = recrow + (size_t) bI * 144;
                            memcpy(rec + (size_t) gI * 16, dstq, 16);
                            memcpy(rec + 128 + (size_t) gI * 2, &s16b, 2);
                        }
                    }
                }
            }
            if (need_lite)
                HIP_CHECK(hipMemcpy((uint8_t *) d.lite + (size_t) r0 * row_lite(K), hl.data(),
                                    (size_t) rows * row_lite(K), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy((uint8_t *) d.rq4_qs + (size_t) r0 * G * 16, hqs.data(),
                                (size_t) rows * (K / 2), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy((uint8_t *) d.rq4_sb + (size_t) r0 * G * 4, hsb.data(),
                                (size_t) rows * G * 4, hipMemcpyHostToDevice));
            if (need_s) {
                HIP_CHECK(hipMemcpy((uint8_t *) d.s_qs + (size_t) r0 * G * 16, hsq.data(),
                                    (size_t) rows * (K / 2), hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy((uint8_t *) d.s_sc + (size_t) r0 * G * 2, hss.data(),
                                    (size_t) rows * G * 2, hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy((uint8_t *) d.s_rec + (size_t) r0 * SB * 144, hrec.data(),
                                    (size_t) rows * SB * 144, hipMemcpyHostToDevice));
            }
            if (need_qb || need_q45) {
                HIP_CHECK(hipMemcpy((uint8_t *) d.qb_qs + (size_t) r0 * G * 16, hqs.data(),
                                    (size_t) rows * (K / 2), hipMemcpyHostToDevice));
            }
            if (need_qb) {
                HIP_CHECK(hipMemcpy((uint8_t *) d.qb_s + (size_t) r0 * G * 2, hqbs.data(),
                                    (size_t) rows * G * 2, hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy((uint8_t *) d.qb_ds + (size_t) r0 * SB * 4, hqbds.data(),
                                    (size_t) rows * SB * 4, hipMemcpyHostToDevice));
            }
            if (need_q45) {
                const size_t mb = (size_t) (K * 3 / 64);
                HIP_CHECK(hipMemcpy((uint8_t *) d.q45_m + (size_t) r0 * mb, hq45m.data(),
                                    (size_t) rows * mb, hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy((uint8_t *) d.q45_d + (size_t) r0 * SB * 4, hq45d.data(),
                                    (size_t) rows * SB * 4, hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy((uint8_t *) d.q84_m + (size_t) r0 * mb, hq84m.data(),
                                    (size_t) rows * mb, hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy((uint8_t *) d.q84_d + (size_t) r0 * SB * 4, hq84d.data(),
                                    (size_t) rows * SB * 4, hipMemcpyHostToDevice));
            }
        }
        // one-time physical transposition: [row][group] -> [group][row]
        if (need_t) {
            {
                dim3 blk(32, 32), grd((G + 31) / 32, (N + 31) / 32);
                transpose_u4<32><<<grd, blk>>>((const uint4 *) d.rq4_qs, (uint4 *) d.t_qs,
                                               (uint32_t) G, (uint32_t) N);
                transpose_u32<32><<<grd, blk>>>((const uint32_t *) d.rq4_sb, (uint32_t *) d.t_sb,
                                                (uint32_t) G, (uint32_t) N);
            }
            {
                const size_t tot = (size_t) N * SB;
                const int rb2 = 256;
                q4k_transpose<<<(uint32_t) ((tot + rb2 - 1) / rb2), rb2>>>(
                    (const uint8_t *) d.q4k, (uint8_t *) d.kt_qs, (uint8_t *) d.kt_meta,
                    (uint32_t) N, (uint32_t) SB);
            }
            HIP_CHECK(hipDeviceSynchronize());
        }
        const double t_build = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_build0).count();

        // ---------------- CPU references (double) ----------------
        const int nr_ref = std::min(N, ref_rows);
        std::vector<double> xq_d((size_t) K), xf_d((size_t) K), xv2_d((size_t) K);
        for (int k = 0; k < K; ++k) {
            const int bq = k / QK8_1;
            xq_d[k] = (double) __low2float(xq[bq].ds) * (double) xq[bq].qs[k % QK8_1];
            xf_d[k] = (double) h2f(xh[k]);
            // effective x for the V2 reference: 16 * fl16(x/16) in the odd slots
            const int t = (k & 7) >> 1;
            xv2_d[k] = (t & 1) ? 16.0 * (double) h2f(xh2[k]) : xf_d[k];
        }
        std::vector<uint8_t> rawref((size_t) nr_ref * rowb);
        if (fseek(g.f, (long) (g.data_start + t->offset), SEEK_SET) != 0) { printf("seek failed\n"); return 1; }
        if (fread(rawref.data(), 1, rawref.size(), g.f) != rawref.size()) { printf("ref read failed\n"); return 1; }
        std::vector<double> refs((size_t) kNBpw * nr_ref, 0.0);
        std::vector<double> wbuf((size_t) K);
        for (int r = 0; r < nr_ref; ++r) {
            const block_q4_K * blk = (const block_q4_K *) (rawref.data() + (size_t) r * rowb);
            for (int var : {0, 1, 2, 3, 4, 5, VAR_SP, VAR_QB66, VAR_QB84}) {
                // only the six original representations have their own reference
                if (var >= kNBpw) continue;
                // build the dequantised row for this variant
                for (int bI = 0; bI < SB; ++bI) {
                    SbParsed p;
                    parse_sb(blk[bI], p);
                    float s[8], bb[8];
                    if (var == VAR_SP) {   // symmetric 4-bit re-quantization
                        for (int gI = 0; gI < 8; ++gI) {
                            uint8_t qs[32];
                            float ss = 0.f;
                            fit_sym_host(p.q[gI], p.s[gI], p.b[gI], qs, ss);
                            for (int l = 0; l < 32; ++l)
                                wbuf[(size_t) bI * 256 + gI * 32 + l] =
                                    (double) ((int) qs[l] - 8) * (double) ss;
                        }
                        continue;
                    }
                    if (var == VAR_QB66 || var == VAR_QB84) {
                        int cs[8], cb[8];
                        float sd_[8], bd_[8];
                        uint16_t dsb2 = 0, dbb2 = 0;
                        qb45_meta(p, var == VAR_QB66 ? 0 : 1, sd_, bd_, cs, cb, dsb2, dbb2);
                        for (int gI = 0; gI < 8; ++gI) { s[gI] = sd_[gI]; bb[gI] = bd_[gI]; }
                    } else if (var == 5) {
                        float smax = 0.f, bmax = 0.f;
                        for (int gI = 0; gI < 8; ++gI) {
                            smax = std::max(smax, p.s[gI]);
                            bmax = std::max(bmax, fabsf(p.b[gI]));
                        }
                        const float ds = smax > 0.f ? smax / 127.0f : 0.f;
                        const float db = bmax > 0.f ? bmax / 127.0f : 0.f;
                        for (int gI = 0; gI < 8; ++gI) {
                            int si = ds > 0.f ? (int) lrintf(p.s[gI] / ds) : 0;
                            int bi = db > 0.f ? (int) lrintf(p.b[gI] / db) : 0;
                            si = std::max(-127, std::min(127, si));
                            bi = std::max(-127, std::min(127, bi));
                            s[gI] = f16r(ds) * (float) si;
                            bb[gI] = f16r(db) * (float) bi;
                        }
                    } else if (var == 0) {
                        for (int gI = 0; gI < 8; ++gI) { s[gI] = p.s[gI]; bb[gI] = p.b[gI]; }
                    } else {
                        for (int gI = 0; gI < 8; ++gI) { s[gI] = f16r(p.s[gI]); bb[gI] = f16r(p.b[gI]); }
                    }
                    for (int gI = 0; gI < 8; ++gI)
                        for (int l = 0; l < 32; ++l)
                            wbuf[(size_t) bI * 256 + gI * 32 + l] = (double) s[gI] * p.q[gI][l] + bb[gI];
                }
                const double * xd = (var == 0 || var == 1) ? xq_d.data()
                                    : (var == 3) ? xv2_d.data() : xf_d.data();
                double sum = 0.0;
                for (int k = 0; k < K; ++k) sum += wbuf[k] * xd[k];
                refs[(size_t) var * nr_ref + r] = sum;
            }
        }

        // ---------------- x/16 diagnostics for V2 ----------------
        // V2 dots the odd nibble pairs against x/16, so the H slots are exact
        // only while fl16(x/16) is exact (normal, or subnormal with enough
        // mantissa).  Report both the size of that substitution and how much of
        // x actually falls below the fp16-subnormal threshold (|x| < 2^-10).
        {
            long nsub = 0, nzero = 0, ntot = 0;
            double ex = 0.0, maxrel = 0.0, sumab = 0.0, sumx = 0.0;
            for (int k = 0; k < K; ++k) {
                const double xv = xf_d[k];
                const double xr = xv2_d[k];          // 16*fl16(x/16) on the H slots
                ntot++;
                if (fabs(xv) < 9.765625e-4) ++nsub;       // x/16 would be subnormal
                if (fabs(xv) < 9.5367431640625e-7) ++nzero;   // x/16 would flush to 0
                const double d = fabs(xr - xv);
                ex += d * d;
                sumx += xv * xv;
                sumab += fabs(xv);
                if (fabs(xv) > 0) maxrel = std::max(maxrel, d / fabs(xv));
            }
            double num = 0.0, den = 0.0;
            for (int r = 0; r < nr_ref; ++r) {
                const double d = refs[(size_t) 3 * nr_ref + r] - refs[(size_t) 2 * nr_ref + r];
                num += d * d;
                den += refs[(size_t) 2 * nr_ref + r] * refs[(size_t) 2 * nr_ref + r];
            }
            printf("# x/16: |x|<2^-10: %ld/%ld (%.3f%%)  <2^-20: %ld  max |16*fl16(x/16)-x| = %.3e  "
                   "rel_fro(refV2 vs refV0) = %.3e\n",
                   nsub, ntot, 100.0 * (double) nsub / (double) ntot, nzero, maxrel, sqrt(num / den));
            // representation error of each layout against Q4_K's own weights
            for (int var : {1, 2, 3, 4, 5, VAR_QB66, VAR_QB84}) {
                if (kVar[var].refvar < 0) continue;
                double nn = 0.0, dd = 0.0;
                for (int r = 0; r < nr_ref; ++r) {
                    const double d = refs[(size_t) var * nr_ref + r] - refs[(size_t) 0 * nr_ref + r];
                    nn += d * d;
                    dd += refs[(size_t) 0 * nr_ref + r] * refs[(size_t) 0 * nr_ref + r];
                }
                printf("#   %-7s vs Q4K weights: rel_fro = %.3e\n", kVar[var].name, sqrt(nn / dd));
            }
            fflush(stdout);
        }

        // ---------------- traffic accounting ----------------
        double wb[kNBpw], traffic[kNBpw];
        for (int var = 0; var < kNBpw; ++var) {
            wb[var] = (double) N * K * kVar[var].bpw / 8.0;
            traffic[var] = wb[var] + (double) K * 2.0 + (double) N * 4.0;
        }

        printf("\n### %s  tensor=%s  N=%d K=%d  groups/row=%d  build=%.2fs\n",
               shape_name, tensors[ti].c_str(), N, K, G, t_build);
        printf("# %-7s %3s %3s %9s %9s %7s %9s %10s %10s %9s\n",
               "variant", "nw", "rw", "ms", "GB/s(w)", "%421", "GB/s(tot)", "rel_fro", "max_abs", "ISA/grp*");
        fflush(stdout);

        // per-shape burst: keep one measured iteration >= ~24 us so the host
        // launch latency (~20 us) does not dominate small tensors
        const int burst_sh = burst > 0 ? burst
                            : (int) std::max(1.0, std::min(64.0, 24e6 / std::max(1.0, wb[2])));
        std::vector<hipEvent_t> pool(iters + 1);
        for (auto & e : pool) HIP_CHECK(hipEventCreate(&e));

        for (size_t vi = 0; vi < variants.size(); ++vi) {
            const int var = variants[vi];
            std::vector<std::pair<int, int>> cfgs;
            if (!only.empty()) {
                for (auto & o : only) if (o.first == var) cfgs.push_back(o.second);
            } else {
                for (int nw : {1, 2, 4, 8})
                    for (int rw : {1, 2, 4}) cfgs.push_back({nw, rw});
            }
            for (auto & c : cfgs) {
                const int nw = c.first, rw = c.second;
                if (N % rw) continue;
                if (is_tvar(var) && rw != 1) continue;   // ROWS is meaningless there
                // warmup
                for (int i = 0; i < 8; ++i) { HIP_CHECK(hipMemsetAsync(d.y, 0, (size_t) N * 4, 0)); launch_var(var, nw, rw, d, N, K); }
                HIP_CHECK(hipDeviceSynchronize());
                hipError_t le = hipGetLastError();
                if (le != hipSuccess) {
                    printf("  %-7s %3d %3d  LAUNCH FAILED: %s\n", kVar[var].name, nw, rw, hipGetErrorString(le));
                    continue;
                }
                double best = 1e30, mean_ms = 0.0;
                for (int rd = 0; rd < rounds; ++rd) {
                    auto fn = [&]() {
                        for (int b = 0; b < burst_sh; ++b) launch_var(var, nw, rw, d, N, K);
                    };
                    Stats st = time_iters(fn, iters, pool);
                    best = std::min(best, st.p50);
                    mean_ms = st.mean;
                    if (pause_ms > 0 && rd + 1 < rounds) {
                        HIP_CHECK(hipDeviceSynchronize());
                        std::this_thread::sleep_for(std::chrono::milliseconds(pause_ms));
                    }
                }
                const double ms = best / burst_sh;

                // correctness
                std::vector<float> got((size_t) N);
                HIP_CHECK(hipMemcpy(got.data(), d.y, (size_t) N * 4, hipMemcpyDeviceToHost));
                double max_abs = 0.0, num = 0.0, den = 0.0, rel_fro = -1.0;
                if (kVar[var].refvar >= 0) {
                    const double * rf = &refs[(size_t) kVar[var].refvar * nr_ref];
                    for (int r = 0; r < nr_ref; ++r) {
                        const double dd = fabs((double) got[r] - rf[r]);
                        max_abs = std::max(max_abs, dd);
                        num += dd * dd;
                        den += rf[r] * rf[r];
                    }
                    rel_fro = sqrt(num / den);
                }

                const double gbs_w = wb[var] / 1e9 / (ms / 1000.0);
                const double gbs_t = traffic[var] / 1e9 / (ms / 1000.0);
                // What the measured time would allow if the kernel were purely
                // VALU-throughput bound: lane-instructions per 32-weight group.
                // gfx1010 has 40 CU x 4 SIMD x 32 lanes; HIP reports 20 (WGPs).
                const int kCU = 40;
                const double lane_rate = (double) kCU * 4.0 * 32.0 * clk_ghz * 1e9;
                const double isa_grp = ms / 1000.0 * lane_rate / ((double) N * G);
                printf("  %-7s %3d %3d %9.4f %9.1f %6.1f%% %9.1f %10.3e %10.3e %9.0f\n",
                       kVar[var].name, nw, rw, ms, gbs_w, gbs_w / PEAK_GBS * 100.0, gbs_t,
                       rel_fro, max_abs, isa_grp);
                fflush(stdout);
            }
        }
        for (auto e : pool) HIP_CHECK(hipEventDestroy(e));
        printf("# burst=%d iters=%d rounds=%d pause=%dms ref_rows=%d w(Q4K)=%.1f MB w(RQ4)=%.1f MB\n",
               burst_sh, iters, rounds, pause_ms, nr_ref, wb[0] / 1048576.0, wb[2] / 1048576.0);

        hipFree(d.q4k); if (d.lite) hipFree(d.lite); hipFree(d.rq4_qs); hipFree(d.rq4_sb);
        if (d.qb_qs) hipFree(d.qb_qs);
        if (d.qb_s) hipFree(d.qb_s);
        if (d.qb_ds) hipFree(d.qb_ds);
        if (d.t_qs) hipFree(d.t_qs);
        if (d.t_sb) hipFree(d.t_sb);
        if (d.kt_qs) hipFree(d.kt_qs);
        if (d.kt_meta) hipFree(d.kt_meta);
        if (d.s_qs) hipFree(d.s_qs);
        if (d.s_sc) hipFree(d.s_sc);
        if (d.s_rec) hipFree(d.s_rec);
        if (d.part) hipFree(d.part);
        hipFree(d.x2); hipFree(d.x2v2); hipFree(d.sx); hipFree(d.y); hipFree(d.xq);
        fflush(stdout);
    }
    return 0;
}
