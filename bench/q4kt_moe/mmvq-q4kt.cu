// Q4_K_T: Q4_K weights stored in a transposed physical layout ([k-block][row]).
//
// Why: in the shipped row-major layout one warp reads 32 consecutive K-groups of
// ONE output row (512 B) and a block covering ROWS rows runs ROWS independent
// streams ~1-2 KB apart.  Storing the 16-byte qs granules as [group][row] and the
// 16-byte headers as [k-block][row] makes the 32 rows of a warp one contiguous
// 512-byte read per group, and one lane owns one output row: no cross-lane
// reduction.  Values are untouched - this is the same 144-byte block, permuted.
//
// Cost: the number of threads is now nrows, so small-nrows tensors (ffn_down
// 2048 rows) cannot fill the GPU without split-K.  ksplit is picked per shape by
// ggml_cuda_q4kt_ksplit() and reduced deterministically in a second pass.
//
//   [ qs plane: 16 B per (group, row) ][ meta plane: 16 B per (k-block, row) ]
//   group  g = kb*8 + (byte/16)  : 16 low nibbles + 16 high nibbles of half of a
//                                  64-value chunk (the shipped 16-byte granule)
//   meta                       : { fp16 d, fp16 dmin, uint8 scales[12] }

#include "common.cuh"
#include "quantize.cuh"
#include "mmvq.cuh"
#include "mmvq-q4kt.cuh"

#include <cstdint>
#include <cstdlib>

#define Q4KT_NWARPS     4
#define Q4KT_MEMBAR()   asm volatile("" ::: "memory")
#define Q4KT_MAX_KSPLIT 8

// --------------------------------------------------------------------------
// block decoding helpers (identical math to dequantize_row_q4_K)
// --------------------------------------------------------------------------

static __device__ __forceinline__ void q4kt_scale_min(int j, const uint8_t * GGML_RESTRICT q,
        int & sc, int & mn) {
    if (j < 4) {
        sc = q[j]     & 0x3f;
        mn = q[j + 4] & 0x3f;
    } else {
        sc = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        mn = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

// d/dmin of one k-block, given its 16-byte meta entry (first half2: d, dmin).
static __device__ __forceinline__ float2 q4kt_dm(const uint32_t hx) {
    union { uint32_t u; __half2 h; } cvt;
    cvt.u = hx;
    return __half22float2(cvt.h);
}

static __device__ __forceinline__ void q4kt_scales(const uint4 h, uint8_t * GGML_RESTRICT sc) {
    sc[0] =  h.y        & 0xff; sc[ 1] = (h.y >> 8)  & 0xff;
    sc[2] = (h.y >> 16) & 0xff; sc[ 3] = (h.y >> 24) & 0xff;
    sc[4] =  h.z        & 0xff; sc[ 5] = (h.z >> 8)  & 0xff;
    sc[6] = (h.z >> 16) & 0xff; sc[ 7] = (h.z >> 24) & 0xff;
    sc[8] =  h.w        & 0xff; sc[ 9] = (h.w >> 8)  & 0xff;
    sc[10] = (h.w >> 16) & 0xff; sc[11] = (h.w >> 24) & 0xff;
}

// byte `bi` (0..15) of a 16-byte qs granule: word bi/4, byte bi%4
static __device__ __forceinline__ uint32_t q4kt_byte(const uint4 qv, const int bi) {
    const uint32_t w = (bi >> 2) == 0 ? qv.x : (bi >> 2) == 1 ? qv.y :
                       (bi >> 2) == 2 ? qv.z : qv.w;
    return (w >> (8*(bi & 3))) & 0xff;
}

// --------------------------------------------------------------------------
// mul_mat_vec: one lane per output row, grid.z = src1 column
// --------------------------------------------------------------------------

template <int NWARPS>
__launch_bounds__(32*NWARPS, 1)
static __global__ void mul_mat_vec_q4kt_kernel(
        const uint4 * __restrict__ qsT, const uint4 * __restrict__ metaT,
        const block_q8_1 * __restrict__ y,
        float * __restrict__ dst, float * __restrict__ partials,
        const int nrows, const int nkb, const int64_t y_stride, const int64_t dst_stride,
        const int kb_per_split, const int ksplit) {
    const int lane = threadIdx.x & 31;
    const int row  = (int) (blockIdx.x*(32*NWARPS) + threadIdx.y*32 + lane);
    const int j    = (int) blockIdx.z;
    const int kb0  = (int) blockIdx.y * kb_per_split;
    const int kb1  = min(kb0 + kb_per_split, nkb);
    if (row >= nrows || kb0 >= nkb) {
        return;
    }

    const block_q8_1 * yj = y + (int64_t) j * y_stride;

    float acc = 0.0f;
    for (int kb = kb0; kb < kb1; ++kb) {
        uint4 qg[8];
        qg[0] = qsT[(int64_t) (kb*8 + 0) * nrows + row];
        qg[1] = qsT[(int64_t) (kb*8 + 1) * nrows + row];
        qg[2] = qsT[(int64_t) (kb*8 + 2) * nrows + row];
        qg[3] = qsT[(int64_t) (kb*8 + 3) * nrows + row];
        qg[4] = qsT[(int64_t) (kb*8 + 4) * nrows + row];
        qg[5] = qsT[(int64_t) (kb*8 + 5) * nrows + row];
        qg[6] = qsT[(int64_t) (kb*8 + 6) * nrows + row];
        qg[7] = qsT[(int64_t) (kb*8 + 7) * nrows + row];

        const uint4 h = metaT[(int64_t) kb * nrows + row];
        const float2 dm = q4kt_dm(h.x);
        uint8_t sc[12];
        q4kt_scales(h, sc);

#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int c    = g >> 1;          // 64-value chunk
            const int off4 = (g & 1) * 4;     // int offset inside the q8_1 block
            const block_q8_1 * yA = yj + kb*8 + 2*c;
            const block_q8_1 * yB = yA + 1;
            const uint32_t * yqA = (const uint32_t *) yA->qs;
            const uint32_t * yqB = (const uint32_t *) yB->qs;

            const uint4 qv = qg[g];
            const uint32_t qw[4] = { qv.x, qv.y, qv.z, qv.w };
            int dotA = 0;
            int dotB = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dotA = ggml_cuda_dp4a(qw[i] & 0x0f0f0f0f,        yqA[off4 + i], dotA);
                dotB = ggml_cuda_dp4a((qw[i] >> 4) & 0x0f0f0f0f, yqB[off4 + i], dotB);
            }

            int scA, mA, scB, mB;
            q4kt_scale_min(2*c + 0, sc, scA, mA);
            q4kt_scale_min(2*c + 1, sc, scB, mB);

            const float2 dsA = __half22float2(yA->ds);
            const float2 dsB = __half22float2(yB->ds);

            acc += (dm.x * scA * dsA.x) * (float) dotA;
            acc += (dm.x * scB * dsB.x) * (float) dotB;
            // The min term belongs to a 32-value sub-block, which spans the two
            // 16-byte qs granules g = 2c and g = 2c+1: subtract it only once.
            if ((g & 1) == 0) {
                acc -= (dm.y * mA) * dsA.y;
                acc -= (dm.y * mB) * dsB.y;
            }
        }
    }

    if (ksplit == 1) {
        dst[(int64_t) j*dst_stride + row] = acc;
    } else {
        partials[((int64_t) blockIdx.y * gridDim.z + j) * nrows + row] = acc;
    }
}

// --------------------------------------------------------------------------
// MUL_MAT_ID (MoE): one CUDA block per (token, expert-slot) column
//
// The MMV kernel above is reused verbatim; the only differences are
//   * the expert is looked up in `ids` instead of being fixed by the launch,
//   * the weight pointers get that expert's base offset (layout "variant A":
//     every expert is an independent 2D Q4_K_T matrix, expert stride = nb[2]),
//   * the activation column is it*ne11 + iex % ne11 (src1 may broadcast the
//     expert slots, ids->ne[0] % src1->ne[1] == 0),
//   * the output column is dst[.., iex, it], i.e. flat it*nb2 + iex*nb1.
//
// grid = (row blocks, ncols = n_tokens*n_eu, ksplit); one expert per block, as
// in mul_mat_vec_q_moe().  An id of -1 writes zeros (ggml_mul_mat_id contract).
// --------------------------------------------------------------------------

template <int NWARPS>
__launch_bounds__(32*NWARPS, 1)
static __global__ void mul_mat_vec_q4kt_moe_kernel(
        const uint4 * __restrict__ qsT, const uint4 * __restrict__ metaT,
        const block_q8_1 * __restrict__ y, const int32_t * __restrict__ ids,
        float * __restrict__ dst, float * __restrict__ partials,
        const int nrows, const int nkb, const int n_eu, const int ne11,
        const int64_t ids_s1, const int64_t expert_u4, const int64_t y_stride,
        const int64_t dst_tok_stride, const int64_t dst_eu_stride,
        const int kb_per_split, const int ksplit, const int ncols) {
    const int lane = threadIdx.x & 31;
    const int row  = (int) (blockIdx.x*(32*NWARPS) + threadIdx.y*32 + lane);
    const int col  = (int) blockIdx.y;              // it*n_eu + iex
    const int kb0  = (int) blockIdx.z * kb_per_split;
    if (row >= nrows || col >= ncols || kb0 >= nkb) {
        return;
    }
    const int kb1 = min(kb0 + kb_per_split, nkb);

    const int it  = col / n_eu;
    const int iex = col - it*n_eu;
    // uniform per block: keep the expert index in a scalar register so all the
    // address arithmetic below is scalar, not one copy per lane
    const int e   = __builtin_amdgcn_readfirstlane(ids[it*(int) ids_s1 + iex]);

    if (e < 0) {                                    // skipped slot: zero output
        if (ksplit == 1) {
            dst[it*dst_tok_stride + iex*dst_eu_stride + row] = 0.0f;
        } else {
            partials[((int64_t) blockIdx.z*ncols + col)*nrows + row] = 0.0f;
        }
        return;
    }

    const uint4 * qsE   = qsT   + (int64_t) e*expert_u4;
    const uint4 * metaE = metaT + (int64_t) e*expert_u4;
    const int ycol = it*ne11 + iex % ne11;
    const block_q8_1 * yj = y + (int64_t) ycol * y_stride;

    float acc = 0.0f;
    for (int kb = kb0; kb < kb1; ++kb) {
        uint4 qg[8];
        qg[0] = qsE[(int64_t) (kb*8 + 0) * nrows + row];
        qg[1] = qsE[(int64_t) (kb*8 + 1) * nrows + row];
        qg[2] = qsE[(int64_t) (kb*8 + 2) * nrows + row];
        qg[3] = qsE[(int64_t) (kb*8 + 3) * nrows + row];
        qg[4] = qsE[(int64_t) (kb*8 + 4) * nrows + row];
        qg[5] = qsE[(int64_t) (kb*8 + 5) * nrows + row];
        qg[6] = qsE[(int64_t) (kb*8 + 6) * nrows + row];
        qg[7] = qsE[(int64_t) (kb*8 + 7) * nrows + row];

        const uint4 h = metaE[(int64_t) kb * nrows + row];
        const float2 dm = q4kt_dm(h.x);
        uint8_t sc[12];
        q4kt_scales(h, sc);

#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int c    = g >> 1;
            const int off4 = (g & 1) * 4;
            const block_q8_1 * yA = yj + kb*8 + 2*c;
            const block_q8_1 * yB = yA + 1;
            const uint32_t * yqA = (const uint32_t *) yA->qs;
            const uint32_t * yqB = (const uint32_t *) yB->qs;

            const uint4 qv = qg[g];
            const uint32_t qw[4] = { qv.x, qv.y, qv.z, qv.w };
            int dotA = 0;
            int dotB = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dotA = ggml_cuda_dp4a(qw[i] & 0x0f0f0f0f,        yqA[off4 + i], dotA);
                dotB = ggml_cuda_dp4a((qw[i] >> 4) & 0x0f0f0f0f, yqB[off4 + i], dotB);
            }

            int scA, mA, scB, mB;
            q4kt_scale_min(2*c + 0, sc, scA, mA);
            q4kt_scale_min(2*c + 1, sc, scB, mB);

            const float2 dsA = __half22float2(yA->ds);
            const float2 dsB = __half22float2(yB->ds);

            acc += (dm.x * scA * dsA.x) * (float) dotA;
            acc += (dm.x * scB * dsB.x) * (float) dotB;
            if ((g & 1) == 0) {
                acc -= (dm.y * mA) * dsA.y;
                acc -= (dm.y * mB) * dsB.y;
            }
        }
    }

    if (ksplit == 1) {
        dst[it*dst_tok_stride + iex*dst_eu_stride + row] = acc;
    } else {
        partials[((int64_t) blockIdx.z*ncols + col)*nrows + row] = acc;
    }
}

static __global__ void reduce_q4kt_moe_kernel(
        float * __restrict__ dst, const float * __restrict__ partials,
        const int nrows, const int ncols, const int ks, const int n_eu,
        const int64_t dst_tok_stride, const int64_t dst_eu_stride) {
    const int row = blockIdx.x*blockDim.x + threadIdx.x;
    const int col = blockIdx.y;
    if (row >= nrows || col >= ncols) {
        return;
    }
    float v = 0.0f;
    for (int s = 0; s < ks; ++s) {
        v += partials[((int64_t) s*ncols + col)*nrows + row];
    }
    const int it  = col / n_eu;
    const int iex = col - it*n_eu;
    dst[it*dst_tok_stride + iex*dst_eu_stride + row] = v;
}

// Same MoE contract as mul_mat_vec_q4kt_moe_kernel, but through the MMV body
// (fp32 activations staged in LDS, deferred dequantisation) instead of the
// q8_1 GEMV body.  One column per block, i.e. T = R = 1: the deferred-dequant
// inner loop is the one that fits 64 VGPR / 16 waves, twice the occupancy of
// the q8_1 GEMV body (48 VGPR / 9 waves, SGPR-file limited).  Select with
// GGML_Q4KT_MOE_MMV=1; the GEMV variant is the default because it is the
// measured winner for a single output column.
template <int NW>
__launch_bounds__(32*NW, 16)
static __global__ void mul_mat_vec_q4kt_moe_mmv_kernel(
        const uint4 * __restrict__ qsT, const uint4 * __restrict__ metaT,
        const float * __restrict__ x, const int32_t * __restrict__ ids,
        float * __restrict__ dst, float * __restrict__ partials,
        const int nrows, const int nkb, const int n_eu, const int ne11,
        const int64_t x_s1, const int64_t ids_s1, const int64_t expert_u4,
        const int64_t dst_tok_stride, const int64_t dst_eu_stride,
        const int kb_per_split, const int ksplit, const int ncols) {
    // the launcher uses the same 2D block as the GEMV kernel: x = lane, y = warp
    const int lane = threadIdx.x & 31;
    const int row  = (int) (blockIdx.x*(32*NW) + threadIdx.y*32 + lane);
    const int tid  = (int) (threadIdx.y*32 + lane);   // 0 .. 32*NW-1
    const int col  = (int) blockIdx.y;
    const int kb0  = (int) blockIdx.z * kb_per_split;
    if (col >= ncols || kb0 >= nkb) {               // block-uniform, no barrier yet
        return;
    }
    // The excess rows of the last block must NOT return: they have to reach the
    // __syncthreads() of the k-block loop.  Clamp them to a valid row for the
    // loads and skip only the store (same trick as the 2D MMV kernel's act[]).
    const bool row_ok = row < nrows;
    const int  r      = row_ok ? row : (nrows - 1);
    const int kb1 = min(kb0 + kb_per_split, nkb);

    const int it  = col / n_eu;
    const int iex = col - it*n_eu;
    const int e   = __builtin_amdgcn_readfirstlane(ids[it*(int) ids_s1 + iex]);

    if (e < 0) {                                    // block-uniform, no barrier yet
        if (row_ok) {
            if (ksplit == 1) {
                dst[it*dst_tok_stride + iex*dst_eu_stride + r] = 0.0f;
            } else {
                partials[((int64_t) blockIdx.z*ncols + col)*nrows + r] = 0.0f;
            }
        }
        return;
    }

    extern __shared__ __align__(16) char q4kt_moe_smem[];
    half  * const X = (half *) q4kt_moe_smem;       // [1][QK_K], permuted 8-value blocks
    float * const S = (float *) (X + QK_K);         // [1][8]

    const int ycol = it*ne11 + iex % ne11;
    const float * xcol = x + (int64_t) ycol * x_s1;

    const uint4 * qsE   = qsT   + (int64_t) e*expert_u4;
    const uint4 * metaE = metaT + (int64_t) e*expert_u4;

    float acc[1][1] = {{0.0f}};
    int rowv[1] = {r};

    for (int kb = kb0; kb < kb1; ++kb) {
        __syncthreads();
        q4kt_fill<1, NW>(xcol, X, S, kb, 0, 1, x_s1, tid);
        __syncthreads();

        uint4  h[1];
        float2 dm[1];
        h[0]  = metaE[(int64_t) kb*nrows + r];
        dm[0] = q4kt_dm(h[0].x);

#pragma unroll
        for (int C = 0; C < 4; ++C) {
            // T = 1, so STEP = 1: q4kt_mmv_c_rt's STEP-wide activation batch
            // would read the next token's LDS slot and index acc[t+1] out of bounds.
            q4kt_mmv_c_rt<1, 1, 1>(qsE, h, dm, X, S, C, kb, nrows, rowv, acc);
        }
    }

    if (!row_ok) {
        return;
    }
    if (ksplit == 1) {
        dst[it*dst_tok_stride + iex*dst_eu_stride + r] = acc[0][0];
    } else {
        partials[((int64_t) blockIdx.z*ncols + col)*nrows + r] = acc[0][0];
    }
}


static __global__ void reduce_q4kt_kernel(
        float * __restrict__ dst, const float * __restrict__ partials,
        const int nrows, const int ncols, const int ksplit, const int64_t dst_stride) {
    const int row = blockIdx.x*blockDim.x + threadIdx.x;
    const int j   = blockIdx.y;
    if (row >= nrows) {
        return;
    }
    float v = 0.0f;
    for (int s = 0; s < ksplit; ++s) {
        v += partials[((int64_t) s*ncols + j) * nrows + row];
    }
    dst[(int64_t) j*dst_stride + row] = v;
}

// --------------------------------------------------------------------------
// whole-tensor dequantization (prompt-processing fallback, offline checks)
// --------------------------------------------------------------------------

// One lane per (row, granule) so that the 16-byte qs reads of a warp are one
// contiguous 512-byte line; each lane then writes the 32 values it decodes.
template <typename dst_t, int NWARPS>
__launch_bounds__(32*NWARPS, 1)
static __global__ void dequant_q4kt_kernel(
        const uint8_t * __restrict__ qsT, const uint8_t * __restrict__ metaT,
        dst_t * __restrict__ dst, const int nrows, const int nkb) {
    const int lane = threadIdx.x & 31;
    const int g    = threadIdx.y;                       // 16-byte granule, 0..7
    const int row  = (int) (blockIdx.x*32 + lane);   // 8 warps share 32 rows, one per granule
    if (row >= nrows) {
        return;
    }
    const int c = g >> 1;
    const int h = g & 1;

    for (int kb = 0; kb < nkb; ++kb) {
        const uint4 qv = *((const uint4 *) (qsT + ((int64_t) (kb*8 + g) * nrows + row) * 16));
        const uint4 hd = *((const uint4 *) (metaT + ((int64_t) kb * nrows + row) * 16));
        const float2 dm = q4kt_dm(hd.x);
        uint8_t sc[12];
        q4kt_scales(hd, sc);
        int s0, m0, s1, m1;
        q4kt_scale_min(2*c + 0, sc, s0, m0);
        q4kt_scale_min(2*c + 1, sc, s1, m1);
        const float d0 = dm.x * s0, n0 = dm.y * m0;
        const float d1 = dm.x * s1, n1 = dm.y * m1;

        dst_t * out = dst + ((int64_t) row * nkb + kb) * QK_K + 64*c + 16*h;
        const uint32_t qw[4] = { qv.x, qv.y, qv.z, qv.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t w = qw[i];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                out[4*i + j]       = (dst_t) (d0*(int) ((w >> (8*j))     & 0x0f) - n0);
                out[32 + 4*i + j]  = (dst_t) (d1*(int) ((w >> (8*j + 4)) & 0x0f) - n1);
            }
        }
    }
}

// --------------------------------------------------------------------------
// GET_ROWS (dequantizing) — needs the transposed stride, hence its own kernel
// --------------------------------------------------------------------------

template <typename dst_t>
static __global__ void get_rows_q4kt_kernel(
        const uint8_t * __restrict__ qsT, const uint8_t * __restrict__ metaT,
        const int32_t * __restrict__ ids, dst_t * __restrict__ dst,
        const int nrows, const int nkb, const int64_t ncols_dst_id, const int64_t dst_stride) {
    const int64_t j = blockIdx.x;                     // dst row
    const int row   = ids[j];                         // source row of src0
    const int kb    = (int) blockIdx.y;
    const int t     = threadIdx.x;

    if (row < 0 || row >= nrows) {
        return;
    }

    const int c = t >> 6;
    const int w = t & 63;
    const int b = 32*c + (w & 31);
    const int g = b >> 4;
    const int bi = b & 15;

    const uint4 qv = *((const uint4 *) (qsT + ((int64_t) (kb*8 + g) * nrows + row) * 16));
    const int nib = (int) ((q4kt_byte(qv, bi) >> (w >= 32 ? 4 : 0)) & 0x0f);

    const uint4 h = *((const uint4 *) (metaT + ((int64_t) kb * nrows + row) * 16));
    const float2 dm = q4kt_dm(h.x);
    uint8_t sc[12];
    q4kt_scales(h, sc);

    int s, m;
    q4kt_scale_min(2*c + (w >= 32 ? 1 : 0), sc, s, m);

    dst[(int64_t) j*dst_stride + kb*QK_K + t] = (dst_t) (dm.x * s * nib - dm.y * m);
}

// --------------------------------------------------------------------------
// MMV: T tokens per lane, deferred dequantization
//
// y_t = sum over 32-value subblocks s of  a_s * A_{s,t} + b_s * S_{s,t}
//   A_{s,t} = sum q_i x_{i,t}   (int4 unpacked to fp16, fp32 accumulator)
//   S_{s,t} = sum x_{i,t}       (token-only, computed once per block in LDS)
//   a_s = d*sc_s,  b_s = -dmin*m_s
// The metadata is applied once per 32 values instead of once per value, and the
// constant 1024 of the int4->fp16 exponent trick is removed in fp16 (keeping the
// fp32 accumulator small: otherwise the bias dominates its rounding error).
//
// LDS holds the activations permuted inside every 8-value block as
// [0,2,4,6,1,3,5,7] so that one 128-bit LDS read feeds the four half2 pairs a
// qs word produces with the (byte0,byte2) mask trick.
// --------------------------------------------------------------------------

static __device__ __forceinline__ uint32_t q4kt_unbias(uint32_t h) {
    uint32_t r;
    asm("v_pk_add_f16 %0, %1, %2" : "=v"(r) : "v"(h), "v"(0xE400E400u));
    return r;
}

// four nibble pairs of one qs word: (p,p+2) (p+1,p+3) (p+32,p+34) (p+33,p+35)
static __device__ __forceinline__ uint32_t q4kt_h2(uint32_t w, int sh) {
    uint32_t r;
    asm("v_and_or_b32 %0, %1, %2, %3"
        : "=v"(r) : "v"(sh == 0 ? w : (w >> sh)), "v"(0x000F000Fu), "v"(0x64006400u));
    return q4kt_unbias(r);
}

// acc += w.lo*x.lo + w.hi*x.hi, both operands fp16 pairs, accumulator fp32
static __device__ __forceinline__ float q4kt_dot_h2(float acc, uint32_t w, uint32_t x) {
    asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,1,0]"
        : "+v"(acc) : "v"(w), "v"(x));
    asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[1,1,0] op_sel_hi:[1,1,0]"
        : "+v"(acc) : "v"(w), "v"(x));
    return acc;
}

// scale/min of subblock J of the 16-byte meta entry.  J may be a compile-time
// constant (unrolled chunk loop, folds to immediate shifts) or a runtime loop
// variable (rolled chunk loop).  dm = {d, dmin} of the k-block is passed in so
// the rolled loop does not redo the half2 conversion of h.x every iteration.
static __device__ __forceinline__ void q4kt_sm_rt(const uint4 h, const float2 dm, const int J,
                                                  float & a, float & b) {
    const int i = J & 3;
    int sc, mn;
    if (J < 4) {
        sc = (int) ((h.y >> (8*i)) & 0x3f);
        mn = (int) ((h.z >> (8*i)) & 0x3f);
    } else {
        sc = (int) (((h.w >> (8*i)) & 0x0f) | (((h.y >> (8*i + 6)) & 0x03) << 4));
        mn = (int) (((h.w >> (8*i + 4)) & 0x0f) | (((h.z >> (8*i + 6)) & 0x03) << 4));
    }
    a =   dm.x * (float) sc;
    b = - dm.y * (float) mn;
}

// One 64-value chunk C of a k-block: its two granules carry the low halves of
// subblock 2C and the high halves of subblock 2C+1, so both accumulators are
// finished (scaled by a_s / b_s and added to y) inside this call.
//
// C is a *runtime* argument on purpose: with C inline (four copies of this body)
// the scheduler overlaps chunk k's scaling tail with chunk k+1's loads and ends
// up holding two chunks' Alo/Ahi sets live at once, which is what pushed T=8 to
// 128-168 VGPR / 6-8 waves.  Called from a `#pragma unroll 1` loop it costs ~3%
// more instructions and halves the live set.
template <int T, int R, int STEP>
static __device__ __forceinline__ void q4kt_mmv_c_rt(
        const uint4 * __restrict__ qsT, const uint4 (&h)[R], const float2 (&dm)[R],
        const half * __restrict__ X, const float * __restrict__ S,
        const int C, const int kb, const int nrows, const int (&row)[R], float (&acc)[R][T]) {
    float Alo[R][T], Ahi[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) { Alo[r][t] = 0.0f; Ahi[r][t] = 0.0f; }
    }
    const int g = kb*8 + 2*C;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        uint4 qv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            qv[r] = qsT[(int64_t) (g + hh)*nrows + row[r]];
        }
        // words 0+1 and 2+3 of the granule; low plane at 64C+16hh, high at +32
        const int base = 64*C + 16*hh;
#pragma unroll
        for (int wp = 0; wp < 2; ++wp) {
            uint32_t l0[R], l1[R], l2[R], l3[R], e0[R], e1[R], e2[R], e3[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint4 q = qv[r];
                const uint32_t w0 = wp == 0 ? q.x : q.z;
                const uint32_t w1 = wp == 0 ? q.y : q.w;
                l0[r] = q4kt_h2(w0,  0); l1[r] = q4kt_h2(w1,  0);
                l2[r] = q4kt_h2(w0,  8); l3[r] = q4kt_h2(w1,  8);
                e0[r] = q4kt_h2(w0,  4); e1[r] = q4kt_h2(w1,  4);
                e2[r] = q4kt_h2(w0, 12); e3[r] = q4kt_h2(w1, 12);
            }
            const int lo = base + 8*wp;
            const int hi = lo + 32;
            // STEP tokens per step: STEP 128-bit LDS reads issued together, then
            // 8*STEP FMAs.  One s_waitcnt per STEP reads instead of per two.
#pragma unroll
            for (int t = 0; t < T; t += STEP) {
                uint4 xl[STEP], xh[STEP];
#pragma unroll
                for (int s = 0; s < STEP; ++s) {
                    xl[s] = *(const uint4 *) (X + (t + s)*QK_K + lo);
                    xh[s] = *(const uint4 *) (X + (t + s)*QK_K + hi);
                }
#pragma unroll
                for (int s = 0; s < STEP; ++s) {
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float al = Alo[r][t + s];
                        al = q4kt_dot_h2(al, l0[r], xl[s].x);
                        al = q4kt_dot_h2(al, l1[r], xl[s].y);
                        al = q4kt_dot_h2(al, l2[r], xl[s].z);
                        al = q4kt_dot_h2(al, l3[r], xl[s].w);
                        Alo[r][t + s] = al;
                        float ah = Ahi[r][t + s];
                        ah = q4kt_dot_h2(ah, e0[r], xh[s].x);
                        ah = q4kt_dot_h2(ah, e1[r], xh[s].y);
                        ah = q4kt_dot_h2(ah, e2[r], xh[s].z);
                        ah = q4kt_dot_h2(ah, e3[r], xh[s].w);
                        Ahi[r][t + s] = ah;
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float alo, blo, ahi, bhi;
        q4kt_sm_rt(h[r], dm[r], 2*C + 0, alo, blo);
        q4kt_sm_rt(h[r], dm[r], 2*C + 1, ahi, bhi);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[r][t] += alo*Alo[r][t] + blo*S[t*8 + 2*C + 0];
            acc[r][t] += ahi*Ahi[r][t] + bhi*S[t*8 + 2*C + 1];
        }
    }
}

// Compile-time C: the four calls below fold g / base / the scale shifts back to
// immediates.  Kept for T <= 4 and T = 16, whose register pressure is fine.
template <int C, int T, int R>
static __device__ __forceinline__ void q4kt_mmv_c(
        const uint4 * __restrict__ qsT, const uint4 (&h)[R], const float2 (&dm)[R],
        const half * __restrict__ X, const float * __restrict__ S,
        const int kb, const int nrows, const int (&row)[R], float (&acc)[R][T]) {
    q4kt_mmv_c_rt<T, R, 2>(qsT, h, dm, X, S, C, kb, nrows, row, acc);
}

// Stage T x 256 activations of one k-block into LDS: every aligned 8-value
// block is stored as [0,2,4,6,1,3,5,7] so that one 128-bit LDS read delivers the
// four half2 pairs a qs word produces, plus the eight 32-value sums S.
template <int T, int NW>
static __device__ __forceinline__ void q4kt_fill(
        const float * __restrict__ x, half * __restrict__ X, float * __restrict__ S,
        const int kb, const int j0, const int ncols, const int64_t x_s1, const int tid) {
#pragma unroll 1
    for (int s = tid; s < T*32; s += 32*NW) {
        const int t = s >> 5;
        const int q = s & 31;
        const int j = j0 + t;
        uint4 v;
        float sum = 0.0f;
        if (j < ncols) {
            const float * xp = x + (int64_t) j*x_s1 + kb*QK_K + q*8;
            const float4 p0 = *(const float4 *) xp;
            const float4 p1 = *(const float4 *) (xp + 4);
            __half2 h0 = __floats2half2_rn(p0.x, p0.z);   // v0,v2
            __half2 h1 = __floats2half2_rn(p1.x, p1.z);   // v4,v6
            __half2 h2 = __floats2half2_rn(p0.y, p0.w);   // v1,v3
            __half2 h3 = __floats2half2_rn(p1.y, p1.w);   // v5,v7
            uint4 u;
            u.x = *((const uint32_t *) &h0);
            u.y = *((const uint32_t *) &h1);
            u.z = *((const uint32_t *) &h2);
            u.w = *((const uint32_t *) &h3);
            v = u;
            sum = ((p0.x + p0.y) + (p0.z + p0.w)) + ((p1.x + p1.y) + (p1.z + p1.w));
        } else {
            v = make_uint4(0, 0, 0, 0);
        }
        *(uint4 *) (X + t*QK_K + q*8) = v;
        sum += __shfl_xor(sum, 1);
        sum += __shfl_xor(sum, 2);
        if ((q & 3) == 0) {
            S[t*8 + (q >> 2)] = sum;
        }
    }
}

// MINW = waves per SIMD requested from the register allocator.  Few tokens keep
// the grid small, so they want occupancy (more waves); a long ncols has enough
// blocks to fill the machine and prefers the ILP of a bigger register budget.
//
// CSTEP = how many of the four 64-value chunks are inlined.  4 keeps the scale
// shifts immediate but needs two chunks' accumulators live at once; 1 keeps only
// one chunk's (T x 2 floats) live, which is what lets T=8 fit in 64 VGPR.
template <int T, int R, int NW, int MINW, int CSTEP>
__launch_bounds__(32*NW, MINW)
static __global__ void mul_mat_vec_q4kt_multi_kernel(
        const uint4 * __restrict__ qsT, const uint4 * __restrict__ metaT,
        const float * __restrict__ x,
        float * __restrict__ dst, float * __restrict__ partials,
        const int nrows, const int nkb, const int64_t x_s1, const int64_t dst_stride,
        const int kb_per_split, const int ksplit, const int ncols,
        const int ncols_pad) {
    const int j0 = (int) blockIdx.z * T;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int kb0  = (int) blockIdx.y * kb_per_split;
    if (kb0 >= nkb) {
        return;
    }
    const int kb1 = min(kb0 + kb_per_split, nkb);

    extern __shared__ __align__(16) char q4kt_smem[];
    half  * const X = (half *) q4kt_smem;          // [T][QK_K], permuted 8-value blocks
    float * const S = (float *) (X + T*QK_K);      // [T][8]

    int  row[R];
    bool act[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = blockIdx.x*(32*NW*R) + (warp*R + r)*32 + lane;
        act[r] = rr < nrows;
        row[r] = act[r] ? rr : (nrows - 1);
    }

    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[r][t] = 0.0f;
        }
    }

    for (int kb = kb0; kb < kb1; ++kb) {
        __syncthreads();
        q4kt_fill<T, NW>(x, X, S, kb, j0, ncols, x_s1, tid);
        __syncthreads();

        // ---- compute ----
        uint4   h[R];
        float2 dm[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            h[r]  = metaT[(int64_t) kb*nrows + row[r]];
            dm[r] = q4kt_dm(h[r].x);
        }

        if (CSTEP == 4) {
            q4kt_mmv_c<0, T, R>(qsT, h, dm, X, S, kb, nrows, row, acc);
            q4kt_mmv_c<1, T, R>(qsT, h, dm, X, S, kb, nrows, row, acc);
            q4kt_mmv_c<2, T, R>(qsT, h, dm, X, S, kb, nrows, row, acc);
            q4kt_mmv_c<3, T, R>(qsT, h, dm, X, S, kb, nrows, row, acc);
        } else {
#pragma unroll 1
            for (int C = 0; C < 4; C += CSTEP) {
#pragma unroll
                for (int c = 0; c < CSTEP; ++c) {
                    q4kt_mmv_c_rt<T, R, 2>(qsT, h, dm, X, S, C + c, kb, nrows, row, acc);
                }
            }
        }
    }
    if (ksplit == 1) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int j = j0 + t;
                if (act[r] && j < ncols) {
                    dst[(int64_t) j*dst_stride + row[r]] = acc[r][t];
                }
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int j = j0 + t;
                if (act[r] && j < ncols) {
                    partials[((int64_t) blockIdx.y*ncols_pad + (j0 + t))*nrows + row[r]] = acc[r][t];
                }
            }
        }
    }
}

// --------------------------------------------------------------------------
static __global__ void reduce_q4kt_multi_kernel(
        float * __restrict__ dst, const float * __restrict__ partials,
        const int nrows, const int ncols, const int ncols_pad, const int ksplit,
        const int64_t dst_stride) {
    const int row = blockIdx.x*blockDim.x + threadIdx.x;
    const int j   = blockIdx.y;
    if (row >= nrows || j >= ncols) {
        return;
    }
    float v = 0.0f;
    for (int s = 0; s < ksplit; ++s) {
        v += partials[((int64_t) s*ncols_pad + j)*nrows + row];
    }
    dst[(int64_t) j*dst_stride + row] = v;
}

// --------------------------------------------------------------------------
// host side
// --------------------------------------------------------------------------

static int q4kt_env_int(const char * name, int def) {
    const char * e = getenv(name);
    return e ? atoi(e) : def;
}

static int q4kt_env_ksplit() {
    static int v = -1;
    if (v == -1) {
        const char * e = getenv("GGML_Q4KT_KSPLIT");
        v = e ? atoi(e) : 0;
        if (v < 0) {
            v = 0;
        }
    }
    return v;
}

int ggml_cuda_q4kt_ksplit(int64_t nrows, int64_t nkb) {
    static int dbg = -1;
    if (dbg < 0) {
        dbg = getenv("GGML_Q4KT_DEBUG") ? 1 : 0;
    }
    const int fixed = q4kt_env_ksplit();
    if (fixed > 0) {
        return MIN(fixed, (int) nkb);
    }
    const int64_t rows_per_block = 32*Q4KT_NWARPS;
    const int64_t bx = (nrows + rows_per_block - 1) / rows_per_block;
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    int64_t target = 8ll * nsm;
    int ks = (int) ((target + bx - 1) / bx);
    ks = MIN(ks, (int) nkb);
    ks = MIN(ks, Q4KT_MAX_KSPLIT);
    ks = MAX(ks, 1);
    if (dbg) {
        fprintf(stderr, "q4_K_T: nrows=%d nkb=%d nblocks=%d nsm=%d ksplit=%d\n",
                (int) nrows, (int) nkb, (int) bx, nsm, ks);
    }
    return ks;
}

void ggml_cuda_mul_mat_vec_q_q4kt(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(src0->type == GGML_TYPE_Q4_K_T);
    GGML_ASSERT(src0->ne[2] == 1 && src0->ne[3] == 1);
    GGML_ASSERT(src0->ne[0] % QK_K == 0);

    cudaStream_t stream = ctx.stream();

    const int64_t ne00 = src0->ne[0];
    const int64_t nrows = src0->ne[1];
    const int64_t nkb   = ne00 / QK_K;
    const int64_t ncols = src1->ne[1];

    const uint8_t * qsT   = (const uint8_t *) src0->data;
    const uint8_t * metaT = qsT + 8 * nkb * nrows * 16;

    // quantize src1 to q8_1 (same layout as the generic MMVQ path)
    const int64_t ne10_padded = GGML_PAD(ne00, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), ncols * ne10_padded * sizeof(block_q8_1)/QK8_1);
    {
        const int64_t s11 = src1->nb[1] / sizeof(float);
        const int64_t s12 = src1->nb[2] / sizeof(float);
        const int64_t s13 = src1->nb[3] / sizeof(float);
        quantize_row_q8_1_cuda((const float *) src1->data, src1_q8_1.get(), ne00, s11, s12, s13,
                ne10_padded, ncols, src1->ne[2], src1->ne[3], stream);
    }

    const int64_t y_stride = ne10_padded / QK8_1;
    const int64_t dst_stride = dst->nb[1] / sizeof(float);

    int ks = ggml_cuda_q4kt_ksplit(nrows, nkb);
    if (ncols > 1 && ks > 1) {
        ks = 1; // a second pass over the partials is not worth it for many columns
    }
    const int kb_per_split = (int) ((nkb + ks - 1) / ks);
    ks = (int) ((nkb + kb_per_split - 1) / kb_per_split);   // no empty slices

    ggml_cuda_pool_alloc<float> partials;
    if (ks > 1) {
        partials.alloc(ctx.pool(), ks * ncols * nrows);
    }

    const dim3 block(32, Q4KT_NWARPS, 1);
    const dim3 grid((unsigned) ((nrows + 32*Q4KT_NWARPS - 1) / (32*Q4KT_NWARPS)), (unsigned) ks, (unsigned) ncols);

    // GGML_Q4KT_DEBUG=2: per-op GPU timing (synchronizes, debug only)
    static int dbg2 = -1;
    if (dbg2 < 0) {
        const char * e = getenv("GGML_Q4KT_DEBUG");
        dbg2 = e && atoi(e) >= 2 ? 1 : 0;
    }
    int64_t t_start_us = 0;
    if (dbg2) { CUDA_CHECK(cudaStreamSynchronize(stream)); t_start_us = ggml_time_us(); }

    mul_mat_vec_q4kt_kernel<Q4KT_NWARPS><<<grid, block, 0, stream>>>(
            (const uint4 *) qsT, (const uint4 *) metaT,
            (const block_q8_1 *) src1_q8_1.get(), (float *) dst->data,
            ks > 1 ? partials.get() : nullptr,
            (int) nrows, (int) nkb, y_stride, dst_stride, kb_per_split, ks);
    CUDA_CHECK(cudaGetLastError());

    if (ks > 1) {
        const int threads = 256;
        const dim3 rblock(threads, 1, 1);
        const dim3 rgrid((unsigned) ((nrows + threads - 1) / threads), (unsigned) ncols, 1);
        reduce_q4kt_kernel<<<rgrid, rblock, 0, stream>>>(
                (float *) dst->data, partials.get(), (int) nrows, (int) ncols, ks, dst_stride);
        CUDA_CHECK(cudaGetLastError());
    }

    if (dbg2) {
        static double acc_us = 0.0;
        static int n = 0;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const double us = (double) (ggml_time_us() - t_start_us);
        acc_us += us;
        n++;
        fprintf(stderr, "q4kt op: nrows=%7d nkb=%2d ks=%d ncols=%2d  %8.1f us  %6.1f GB/s | ops=%d sum=%.1f us\n",
                (int) nrows, (int) nkb, ks, (int) ncols, us,
                (double) nrows*nkb*144/(us*1e3), n, acc_us);
        if (n % 109 == 0) {
            acc_us = 0.0;
            n = 0;
        }
    }
}

void ggml_cuda_dequant_q4kt_f16(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, void * dst) {
    GGML_ASSERT(src0->type == GGML_TYPE_Q4_K_T);

    cudaStream_t stream = ctx.stream();
    const int64_t nrows = src0->ne[1];
    const int64_t nkb   = src0->ne[0] / QK_K;

    const dim3 dblock(32, 8, 1);
    const dim3 dgrid((unsigned) ((nrows + 31) / 32), 1, 1);
    // 3D [K,N,E] experts are independent 2D matrices (layout variant A), so the
    // whole-tensor dequant is one launch per expert and dst stays [E][N][K].
    for (int64_t i3 = 0; i3 < src0->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < src0->ne[2]; ++i2) {
            const int64_t ich = i2 + src0->ne[2]*i3;
            const uint8_t * qsT   = (const uint8_t *) src0->data + i2*src0->nb[2] + i3*src0->nb[3];
            const uint8_t * metaT = qsT + 8 * nkb * nrows * 16;
            half * out = (half *) dst + ich * nrows * nkb * QK_K;
            dequant_q4kt_kernel<half, 8><<<dgrid, dblock, 0, stream>>>(
                    qsT, metaT, out, (int) nrows, (int) nkb);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_get_rows_q4kt(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0->type == GGML_TYPE_Q4_K_T);
    GGML_ASSERT(src1->type == GGML_TYPE_I32);
    GGML_ASSERT(src0->ne[2] == 1 && src0->ne[3] == 1);
    GGML_ASSERT(src1->ne[1] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1);

    cudaStream_t stream = ctx.stream();
    const int64_t nrows = src0->ne[1];
    const int64_t nkb   = src0->ne[0] / QK_K;
    const int64_t n     = src1->ne[0];

    const uint8_t * qsT   = (const uint8_t *) src0->data;
    const uint8_t * metaT = qsT + 8 * nkb * nrows * 16;
    const int64_t dst_stride = dst->nb[1] / ggml_element_size(dst);


    const dim3 block(256, 1, 1);
    const dim3 grid((unsigned) n, (unsigned) nkb, 1);
    static int dbg2g = -1;
    if (dbg2g < 0) {
        const char * e = getenv("GGML_Q4KT_DEBUG");
        dbg2g = e && atoi(e) >= 2 ? 1 : 0;
    }
    const int64_t t0 = dbg2g ? ggml_time_us() : 0;
    if (dst->type == GGML_TYPE_F32) {
        get_rows_q4kt_kernel<float><<<grid, block, 0, stream>>>(
                qsT, metaT, (const int32_t *) src1->data, (float *) dst->data,
                (int) nrows, (int) nkb, 0, dst_stride);
    } else if (dst->type == GGML_TYPE_F16) {
        get_rows_q4kt_kernel<half><<<grid, block, 0, stream>>>(
                qsT, metaT, (const int32_t *) src1->data, (half *) dst->data,
                (int) nrows, (int) nkb, 0, dst_stride);
    } else {
        GGML_ABORT("q4_K_T: unsupported GET_ROWS dst type %d", (int) dst->type);
    }
    CUDA_CHECK(cudaGetLastError());
    if (dbg2g) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        fprintf(stderr, "q4kt GET_ROWS: n=%d nrows=%d nkb=%d dst=%s %.1f us\n",
                (int) n, (int) nrows, (int) nkb, ggml_type_name(dst->type), (double) (ggml_time_us() - t0));
    }
}

// --------------------------------------------------------------------------
// MUL_MAT_ID (MoE) launcher
//
// Dispatch contract (also used by ggml_cuda_mul_mat_id_needs_sync, so both
// must agree bit for bit):
//   * src0 is a 3D Q4_K_T expert tensor in layout "variant A": each expert is
//     an independent 2D Q4_K_T matrix and src0->nb[2] is its byte stride;
//   * at most Q4KT_MOE_MAX_TOKENS prompt tokens -- longer prompts keep the
//     sorted per-expert fallback, which reads each expert once instead of once
//     per (token, slot);
//   * F32 activations/output, I32 ids, no broadcast of ids->ne[2].
// --------------------------------------------------------------------------

#define Q4KT_MOE_MAX_TOKENS 16

bool ggml_cuda_q4kt_moe_can_run(const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, const ggml_tensor * dst) {
    if (src0->type != GGML_TYPE_Q4_K_T || !ids || ids->type != GGML_TYPE_I32) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[2] <= 1 || src0->ne[3] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (src0->ne[0] % QK_K != 0 || src0->nb[0] != ggml_type_size(GGML_TYPE_Q4_K_T)) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
        ids->nb[0] != sizeof(int32_t) || ids->ne[2] != 1 || ids->ne[3] != 1) {
        return false;
    }
    // layout variant A: per-expert self-contained 2D matrices, back to back
    const int64_t nkb = src0->ne[0] / QK_K;
    if (src0->nb[1] != (size_t) (nkb*144)) {
        return false;
    }
    if (src0->nb[2] != src0->nb[1]*src0->ne[1]) {
        return false;
    }
    // ggml_mul_mat_id contract: dst = [N, ids->ne[0], ids->ne[1]]
    if (ids->ne[0] != dst->ne[1] || ids->ne[1] != dst->ne[2] || ids->ne[0] <= 0) {
        return false;
    }
    if (src1->ne[0] != src0->ne[0] || src1->ne[2] != ids->ne[1] || src1->ne[1] <= 0) {
        return false;
    }
    if (ids->ne[0] % src1->ne[1] != 0) {
        return false;
    }
    // columns are addressed by it*ne11 + iex%ne11 in the kernels
    if (src1->nb[2] != src1->nb[1]*src1->ne[1]) {
        return false;
    }
    const int64_t n_tokens = ids->ne[1];
    const int64_t ncols    = n_tokens * ids->ne[0];
    return n_tokens <= Q4KT_MOE_MAX_TOKENS && ncols <= 65535 && n_tokens > 0;
}

void ggml_cuda_mul_mat_vec_q_q4kt_moe(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_q4kt_moe_can_run(src0, src1, ids, dst));

    cudaStream_t stream = ctx.stream();

    const int64_t ne00    = src0->ne[0];
    const int64_t nrows   = src0->ne[1];
    const int64_t nkb     = ne00 / QK_K;
    const int64_t n_eu    = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];
    const int64_t ne11    = src1->ne[1];
    const int64_t ncols   = n_tokens * n_eu;

    const int64_t ids_s1          = ids->nb[1] / sizeof(int32_t);
    const int64_t expert_u4       = src0->nb[2] / 16;   // 144 B per row-block -> uint4 units
    const int64_t dst_tok_stride  = dst->nb[2] / sizeof(float);
    const int64_t dst_eu_stride   = dst->nb[1] / sizeof(float);

    // MMV (default) stages fp32 activations itself; the GEMV variant needs the
    // activations quantized to q8_1, once per (token, slot) column.
    static int use_mmv = -1;
    if (use_mmv < 0) {
        const char * e = getenv("GGML_Q4KT_MOE_MMV");
        use_mmv = e && atoi(e) == 0 ? 0 : 1;
    }

    const int64_t ne10_padded = GGML_PAD(ne00, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1;
    int64_t y_stride = 0;
    if (!use_mmv) {
        src1_q8_1.alloc(ctx.pool(), n_tokens*ne11 * ne10_padded * sizeof(block_q8_1)/QK8_1);
        const int64_t s11 = src1->nb[1] / sizeof(float);
        const int64_t s12 = src1->nb[2] / sizeof(float);
        const int64_t s13 = src1->nb[3] / sizeof(float);
        quantize_row_q8_1_cuda((const float *) src1->data, src1_q8_1.get(), ne00, s11, s12, s13,
                ne10_padded, ne11, n_tokens, 1, stream);
        y_stride = ne10_padded / QK8_1;
    }

    const uint8_t * qsT   = (const uint8_t *) src0->data;
    const uint8_t * metaT = qsT + 8 * nkb * nrows * 16;

    // Split-K only to fill an under-occupied grid, as in the 2D MMV launcher.
    // A MoE column is a full expert matrix, and for the small expert shapes
    // (Qwen4-35B-A3B: N=512 rows, K=2048) nrows/128 * ncols = 4*8 = 32 blocks
    // would leave the 40 CUs of this card half idle, so unlike the 2D GEMV the
    // split must count the ncols that are actually launched.
    const int64_t nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int64_t bx = (nrows + 32*Q4KT_NWARPS - 1) / (32*Q4KT_NWARPS);
    int ks = (int) MIN((int64_t) Q4KT_MAX_KSPLIT,
                       MAX((int64_t) 1, (4*nsm + bx*ncols - 1) / (bx*ncols)));
    ks = MIN(ks, (int) nkb);
    if (ks > 1 && bx*ncols > 2*nsm) {
        ks = 1;
    }
    const int kb_per_split = (int) ((nkb + ks - 1) / ks);
    ks = (int) ((nkb + kb_per_split - 1) / kb_per_split);

    ggml_cuda_pool_alloc<float> partials;
    if (ks > 1) {
        partials.alloc(ctx.pool(), (size_t) ks * ncols * nrows);
    }

    const dim3 block(32, Q4KT_NWARPS, 1);
    const dim3 grid((unsigned) ((nrows + 32*Q4KT_NWARPS - 1) / (32*Q4KT_NWARPS)),
                    (unsigned) ncols, (unsigned) ks);

    static int dbg2 = -1;
    if (dbg2 < 0) {
        const char * e = getenv("GGML_Q4KT_DEBUG");
        dbg2 = e && atoi(e) >= 2 ? 1 : 0;
    }
    int64_t t_start_us = 0;
    if (dbg2) { CUDA_CHECK(cudaStreamSynchronize(stream)); t_start_us = ggml_time_us(); }

    if (use_mmv) {
        const size_t shmem = (size_t) QK_K*sizeof(half) + 8*sizeof(float);
        mul_mat_vec_q4kt_moe_mmv_kernel<Q4KT_NWARPS><<<grid, block, shmem, stream>>>(
                (const uint4 *) qsT, (const uint4 *) metaT,
                (const float *) src1->data, (const int32_t *) ids->data,
                (float *) dst->data, ks > 1 ? partials.get() : nullptr,
                (int) nrows, (int) nkb, (int) n_eu, (int) ne11,
                src1->nb[1] / sizeof(float), ids_s1, expert_u4,
                dst_tok_stride, dst_eu_stride, kb_per_split, ks, (int) ncols);
    } else {
        mul_mat_vec_q4kt_moe_kernel<Q4KT_NWARPS><<<grid, block, 0, stream>>>(
                (const uint4 *) qsT, (const uint4 *) metaT,
                (const block_q8_1 *) src1_q8_1.get(), (const int32_t *) ids->data,
                (float *) dst->data, ks > 1 ? partials.get() : nullptr,
                (int) nrows, (int) nkb, (int) n_eu, (int) ne11,
                ids_s1, expert_u4, y_stride, dst_tok_stride, dst_eu_stride,
                kb_per_split, ks, (int) ncols);
    }
    CUDA_CHECK(cudaGetLastError());
    if (ks > 1) {
        const int threads = 256;
        const dim3 rblock(threads, 1, 1);
        const dim3 rgrid((unsigned) ((nrows + threads - 1) / threads), (unsigned) ncols, 1);
        reduce_q4kt_moe_kernel<<<rgrid, rblock, 0, stream>>>(
                (float *) dst->data, partials.get(), (int) nrows, (int) ncols, ks,
                (int) n_eu, dst_tok_stride, dst_eu_stride);
        CUDA_CHECK(cudaGetLastError());
    }

    if (dbg2) {
        static double acc_us = 0.0;
        static int n = 0;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const double us = (double) (ggml_time_us() - t_start_us);
        acc_us += us;
        n++;
        fprintf(stderr, "q4kt MoE: nrows=%7d nkb=%2d ks=%d tokens=%3d n_eu=%2d cols=%4d  %8.1f us  %6.1f GB/s | ops=%d sum=%.1f us\n",
                (int) nrows, (int) nkb, ks, (int) n_tokens, (int) n_eu, (int) ncols, us,
                (double) nrows*nkb*144*ncols/(us*1e3), n, acc_us);
        if (n % 109 == 0) {
            acc_us = 0.0;
            n = 0;
        }
    }
}
// --------------------------------------------------------------------------
// MMV launcher
// --------------------------------------------------------------------------

// 0 = MMV disabled, 2/4/8/16 = forced, -1 = auto (T=2 for few tokens, T=8 for a
// long prompt: at small ncols the grid is limited by nrows alone, so the higher
// occupancy of T=2 beats the smaller weight traffic of T=8, and above ~32
// tokens the trade-off flips).
int ggml_cuda_q4kt_mmv_t() {
    static int v = -2;
    if (v == -2) {
        v = q4kt_env_int("GGML_Q4KT_MMV_T", -1);
        if (v != 0 && v != 2 && v != 4 && v != 8 && v != 16) {
            v = -1;
        }
    }
    return v;
}

int ggml_cuda_q4kt_mmv_max_m() {
    static int v = -1;
    if (v == -1) {
        v = q4kt_env_int("GGML_Q4KT_MMV_MAX_M", 1 << 30);
    }
    return v;
}

int ggml_cuda_q4kt_mmv_r() {
    static int v = -1;
    if (v == -1) {
        v = q4kt_env_int("GGML_Q4KT_MMV_R", 1);
        if (v != 1 && v != 2) {
            v = 1;
        }
    }
    return v;
}

#define Q4KT_LAUNCH_MULTI(T_, R_, W_, CS_)                                                 \
    do {                                                                                   \
        const dim3 block(32*Q4KT_NWARPS, 1, 1);                                            \
        const size_t shmem = (size_t) (T_)*QK_K*sizeof(half) + (size_t) (T_)*8*sizeof(float); \
        mul_mat_vec_q4kt_multi_kernel<T_, R_, Q4KT_NWARPS, W_, CS_><<<grid, block, shmem, stream>>>( \
                (const uint4 *) qsT, (const uint4 *) metaT, (const float *) src1->data,    \
                (float *) dst->data, ks > 1 ? partials.get() : nullptr,                    \
                (int) nrows, (int) nkb, x_s1, dst_stride, kb_per_split, ks, (int) ncols, ncols_pad); \
    } while (0)

void ggml_cuda_mul_mat_vec_q_q4kt_multi(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(src0->type == GGML_TYPE_Q4_K_T);
    GGML_ASSERT(src0->ne[2] == 1 && src0->ne[3] == 1);
    GGML_ASSERT(src0->ne[0] % QK_K == 0);
    GGML_ASSERT(src1->nb[0] == sizeof(float));

    cudaStream_t stream = ctx.stream();

    const int64_t ne00  = src0->ne[0];
    const int64_t nrows = src0->ne[1];
    const int64_t nkb   = ne00 / QK_K;
    const int64_t ncols = src1->ne[1];
    const int     ncols_log = (int) ncols;
    const int64_t x_s1  = src1->nb[1] / sizeof(float);
    const int64_t dst_stride = dst->nb[1] / sizeof(float);

    const int Tsel = ggml_cuda_q4kt_mmv_t();
    const int T = Tsel > 0 ? Tsel : (ncols <= 4 ? 2 : 8);
    const int R = ggml_cuda_q4kt_mmv_r();
    const int nchunks = (int) ((ncols + T - 1) / T);
    const int ncols_pad = nchunks * T;

    const uint8_t * qsT   = (const uint8_t *) src0->data;
    const uint8_t * metaT = qsT + 8 * nkb * nrows * 16;

    const int64_t nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int64_t bx = (nrows + 32*Q4KT_NWARPS*R - 1) / (32*Q4KT_NWARPS*R);
    // Split-K only to fill an under-occupied grid: it multiplies the weight
    // traffic by ks, so it must never trigger for a large ncols.
    const int64_t target = 4*nsm;
    int ks = (int) MIN((int64_t) 8, MAX((int64_t) 1, (target + bx*nchunks - 1) / (bx*nchunks)));
    ks = MIN(ks, (int) nkb);
    if (ks > 1 && bx*nchunks > 2*nsm) {
        ks = 1;
    }
    const int kb_per_split = (int) ((nkb + ks - 1) / ks);
    // ceil(nkb/ks)*ks can exceed nkb; the slices beyond that would be empty and
    // would never write their partials, so the reduce pass would add
    // uninitialised memory.  Keep only the slices that carry work.
    ks = (int) ((nkb + kb_per_split - 1) / kb_per_split);

    ggml_cuda_pool_alloc<float> partials;
    if (ks > 1) {
        partials.alloc(ctx.pool(), (size_t) ks * ncols_pad * nrows);
    }

    // GGML_Q4KT_DEBUG=2: per-op GPU timing (synchronizes, debug only)
    static int dbg2 = -1;
    if (dbg2 < 0) {
        const char * e = getenv("GGML_Q4KT_DEBUG");
        dbg2 = e && atoi(e) >= 2 ? 1 : 0;
    }
    int64_t t_start_us = 0;
    if (dbg2) { CUDA_CHECK(cudaStreamSynchronize(stream)); t_start_us = ggml_time_us(); }

    // One launch for all token chunks: with the chunk in gridDim.z the GPU sees
    // nchunks*bx*ks blocks instead of bx, which is what keeps the SMs fed.
    const dim3 grid((unsigned) bx, (unsigned) ks, (unsigned) nchunks);
    const bool wide = ncols > T;     // more than one token chunk: prefer ILP over occupancy
    // CSTEP: 4 = the four 64-value chunks inlined (lowest instruction count, but
    // two chunks' accumulators end up live at once); 1 = rolled chunk loop.
    // T=8 is where that difference decides the wave count: 128-168 VGPR / 6-8
    // waves at CSTEP 4 versus 64 VGPR / 16 waves at CSTEP 1 (kd_parse on the
    // gfx1010 code object).  T<=4 and T=16 keep the inlined body.
    if (R == 1) {
        switch (T) {
            case  2: if (wide) { Q4KT_LAUNCH_MULTI( 2, 1, 16, 4); } else { Q4KT_LAUNCH_MULTI( 2, 1, 16, 4); } break;
            case  4: if (wide) { Q4KT_LAUNCH_MULTI( 4, 1, 12, 4); } else { Q4KT_LAUNCH_MULTI( 4, 1, 12, 4); } break;
            case  8: if (wide) { Q4KT_LAUNCH_MULTI( 8, 1, 16, 1); } else { Q4KT_LAUNCH_MULTI( 8, 1, 16, 1); } break;
            case 16: if (wide) { Q4KT_LAUNCH_MULTI(16, 1,  5, 4); } else { Q4KT_LAUNCH_MULTI(16, 1,  6, 4); } break;
            default: GGML_ABORT("q4_K_T MMV: bad T");
        }
    } else {
        switch (T) {
            case  2: Q4KT_LAUNCH_MULTI( 2, 2, 16, 4); break;
            case  4: Q4KT_LAUNCH_MULTI( 4, 2, 12, 4); break;
            case  8: Q4KT_LAUNCH_MULTI( 8, 2,  6, 4); break;
            case 16: Q4KT_LAUNCH_MULTI(16, 2,  5, 4); break;
            default: GGML_ABORT("q4_K_T MMV: bad T");
        }
    }
    CUDA_CHECK(cudaGetLastError());

    if (ks > 1) {
        const int threads = 256;
        const dim3 rblock(threads, 1, 1);
        const dim3 rgrid((unsigned) ((nrows + threads - 1) / threads), (unsigned) ncols, 1);
        reduce_q4kt_multi_kernel<<<rgrid, rblock, 0, stream>>>(
                (float *) dst->data, partials.get(), (int) nrows, ncols_log, ncols_pad, ks, dst_stride);
        CUDA_CHECK(cudaGetLastError());
    }

    if (dbg2) {
        static double acc_us = 0.0;
        static int n = 0;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const double us = (double) (ggml_time_us() - t_start_us);
        acc_us += us;
        n++;
        fprintf(stderr, "q4kt MMV: nrows=%7d nkb=%2d ks=%d ncols=%3d T=%d R=%d chunks=%d  %8.1f us  %6.1f GB/s | ops=%d sum=%.1f us\n",
                (int) nrows, (int) nkb, ks, ncols_log, T, R, nchunks, us,
                (double) nrows*nkb*144*nchunks/(us*1e3), n, acc_us);
    }
}