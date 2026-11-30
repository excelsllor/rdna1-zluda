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
// host side
// --------------------------------------------------------------------------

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
    GGML_ASSERT(src0->ne[2] == 1 && src0->ne[3] == 1);

    cudaStream_t stream = ctx.stream();
    const int64_t nrows = src0->ne[1];
    const int64_t nkb   = src0->ne[0] / QK_K;

    const uint8_t * qsT   = (const uint8_t *) src0->data;
    const uint8_t * metaT = qsT + 8 * nkb * nrows * 16;

    const dim3 dblock(32, 8, 1);
    const dim3 dgrid((unsigned) ((nrows + 31) / 32), 1, 1);
    dequant_q4kt_kernel<half, 8><<<dgrid, dblock, 0, stream>>>(
            qsT, metaT, (half *) dst, (int) nrows, (int) nkb);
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
