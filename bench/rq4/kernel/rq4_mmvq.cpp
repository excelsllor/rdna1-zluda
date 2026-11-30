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

// per-variant row layout, in bytes
static size_t row_q4k(int K) { return (size_t) K / QK_K * sizeof(block_q4_K); }
static size_t row_lite(int K) { return (size_t) K / QK_K * sizeof(block_lite); }
static size_t row_rq4(int K) { return (size_t) K / 2 + (size_t) K / 8; }          // qs + sb plane
static size_t row_qb(int K)  { return (size_t) K / 2 + (size_t) K / 16 + (size_t) K / 64; }

// ------------------------------- variant table ------------------------------
struct VarInfo { const char * name; double bpw; const char * note; };
static const VarInfo kVar[7] = {
    {"Q4K",    4.5,   "shipped Q4_K block, packed 6-bit scales, dp4a dots"},
    {"LITE",   5.0,   "Q4_K nibbles+dots, metadata = ready half2(s,b)"},
    {"RQ4-V0", 5.0,   "RQ4 layout, mask 0x000F000F, sub 1024, v_fma_mix"},
    {"RQ4-V2", 5.0,   "RQ4 layout, odd pairs 0x00F000F0 + x/16"},
    {"RQ4-Vh", 5.0,   "RQ4 layout, packed half2 FMA accumulation (lossy)"},
    {"QB",     4.625, "RQ4 nibbles, int8 s,b + shared fp16 pair per 256"},
    {"PROBE",  5.0,   "read-only: same RQ4 addressing, no decode (ceiling)"},
};
static const int kNBpw = 7;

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
    void * x2 = nullptr;     // fp16 x, group-major (4 uint4 per group)
    void * x2v2 = nullptr;   // fp16 x with odd pair slots pre-divided by 16
    float * sx = nullptr;    // per-group sum of x (fp32, computed in double on host)
    float * y = nullptr;
    void * xq = nullptr;     // q8_1 blocks for Q4K/LITE
};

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
static void launch_probe(const Dev & d, int N, int K) {
    dim3 block(32, NWARPS);
    dim3 grid((N + ROWS - 1) / ROWS);
    probe_mmvq<NWARPS, ROWS><<<grid, block>>>(
        (const uint4 *) d.rq4_qs, (const uint32_t *) d.rq4_sb, d.y, (uint32_t) (K / 32), (uint32_t) N);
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
        case 5: launch_qb<NW, RW>(d, N, K); break;
        case 6: launch_probe<NW, RW>(d, N, K); break;
        default: break;
    }
}

static void launch_var(int var, int nw, int rw, const Dev & d, int N, int K) {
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

    if (variants.empty()) variants = {0, 1, 2, 3, 4, 5, 6};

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
        HIP_CHECK(hipMalloc(&d.lite, b_lite));
        HIP_CHECK(hipMalloc(&d.rq4_qs, b_qs));
        HIP_CHECK(hipMalloc(&d.rq4_sb, b_sb));
        HIP_CHECK(hipMalloc(&d.qb_qs, b_qs));
        HIP_CHECK(hipMalloc(&d.qb_s, b_qbs));
        HIP_CHECK(hipMalloc(&d.qb_ds, b_qbds));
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
        std::vector<uint16_t> hqbs((size_t) chunk_rows * G);
        std::vector<uint32_t> hqbds((size_t) chunk_rows * SB);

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
                    }
                }
            }
            HIP_CHECK(hipMemcpy((uint8_t *) d.lite + (size_t) r0 * row_lite(K), hl.data(),
                                (size_t) rows * row_lite(K), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy((uint8_t *) d.rq4_qs + (size_t) r0 * G * 16, hqs.data(),
                                (size_t) rows * (K / 2), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy((uint8_t *) d.rq4_sb + (size_t) r0 * G * 4, hsb.data(),
                                (size_t) rows * G * 4, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy((uint8_t *) d.qb_qs + (size_t) r0 * G * 16, hqs.data(),
                                (size_t) rows * (K / 2), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy((uint8_t *) d.qb_s + (size_t) r0 * G * 2, hqbs.data(),
                                (size_t) rows * G * 2, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy((uint8_t *) d.qb_ds + (size_t) r0 * SB * 4, hqbds.data(),
                                (size_t) rows * SB * 4, hipMemcpyHostToDevice));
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
            for (int var = 0; var < kNBpw; ++var) {
                if (var == 6) continue;   // probe: no reference
                // build the dequantised row for this variant
                for (int bI = 0; bI < SB; ++bI) {
                    SbParsed p;
                    parse_sb(blk[bI], p);
                    float s[8], bb[8];
                    if (var == 5) {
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
            for (int var = 1; var < kNBpw; ++var) {
                if (var == 6) continue;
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
                if (var != 6) {
                    const double * rf = &refs[(size_t) var * nr_ref];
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

        hipFree(d.q4k); hipFree(d.lite); hipFree(d.rq4_qs); hipFree(d.rq4_sb);
        hipFree(d.qb_qs); hipFree(d.qb_s); hipFree(d.qb_ds);
        hipFree(d.x2); hipFree(d.x2v2); hipFree(d.sx); hipFree(d.y); hipFree(d.xq);
        fflush(stdout);
    }
    return 0;
}
