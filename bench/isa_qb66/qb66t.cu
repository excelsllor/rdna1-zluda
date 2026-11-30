// QB-66u-T : QB-66u weights in the transposed physical layout
//            ([group][row] 16-byte qs granules + [k-block][row] 16-byte metadata).
//
// Why this file exists: QB-66u (int8 pair s,b -> 6+6 bits, one shared fp16 base
// pair per 256 weights, 63-level grid, db < 0) is lossless at 4.5 bpw but its
// row-major kernel is 41% slower than Q4_K on ffn_down (223.0 vs 315.4 GB/s at
// identical bytes).  The question was whether that is memory (fixable by the
// transposed layout that took Q4_K to +8.7%) or instructions (not fixable by any
// layout).  These kernels are the transposed QB-66u, written after
// mmvq-q4kt.cu, so that the two layouts can be counted instead of argued about.
//
// Layout, per row and per 256 weights = 144 B, exactly like row-major QB-66u:
//   qsT   : uint4, index (kb*8 + g)*nrows + row      128 B  (8 granules of 16 B)
//   metaT : uint4, index kb*nrows + row               16 B  <-- ONE load / 256 w
//           .x   = half2(ds, db), db < 0
//           .yzw = 96 bits, field g at bit 12*g:  f = s6 | (b6 << 6)
//   value of weight k:   w = (ds*s6)*q + (db*b6),   q = 0..15, s6,b6 = 0..63
//   -> 1.5 B of metadata per 32 weights, no separate min stream, no 6-bit unpack.
//
// Two qs nibble orders are provided, both 4.5 bpw and both value-preserving:
//
//   qb66t_mmvq        "c32" granule = 32 CONSECUTIVE values: byte b holds
//                     value b (low) and value b+16 (high), i.e. granule g is
//                     row[32g .. 32g+31] = exactly ONE q8_1 block.  Then
//                         dot  = one int8 dp4a stream over that block,
//                         b*sum(x) = b * ds.y   (already computed by the
//                                              q8_1 quantiser, for free),
//                     so this kernel needs no per-group sum table at all.
//
//   qb66t_mmvq_q4korder  granule = the shipped Q4_K order (16 low nibbles + 16
//                     high nibbles of half of a 64-value chunk), byte-identical
//                     to the Q4_K-T repack: granule g sits in chunk c = g/2,
//                     half h = g&1, low nibbles pair with q8_1 block
//                     yA = y + kb*8 + 2c, high nibbles with yB = yA+1.  A granule
//                     then spans TWO q8_1 blocks (16+16 values), so the bias term
//                     needs sum(x) over its own 32 values -> sx[g] table (O(K)
//                     floats per matvec, which row-major QB-66u needs anyway).
//                     This variant exists for the case where the format must
//                     keep Q4_K's qs bytes untouched.
//
//   qb66t_mmvq_f16    the same c32 layout with row-major QB-66u's own arithmetic
//                     (magic-mask unpack + v_fma_mix_f32 + fp16 activations),
//                     so "layout" and "dot path" can be attributed separately.
//
// Build (device-only, GPU not needed, no GPU lock):
//   hipcc --offload-arch=gfx1010 -O3 --cuda-device-only -S qb66t.cu -o qb66t.s
//   hipcc --offload-arch=gfx1010 -O3 --cuda-device-only -c qb66t.cu -o qb66t.o
//   clang-offload-bundler --unbundle --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx1010 \
//       --input=qb66t.o --output=qb66t.hsaco
//   python ../rga_study/kd_parse.py qb66t.hsaco --block 256

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstdint>

#define QK_K    256
#define QK8_1   32
#define QB66T_NWARPS     4
#define QB66T_MAX_KSPLIT 8

typedef struct { half2 ds; int8_t qs[QK8_1]; } block_q8_1;

// --------------------------------------------------------------------------
// ggml_cuda_dp4a, RDNA1 branch (gfx1010 has no sdot4 builtin: 6 instructions)
// --------------------------------------------------------------------------
static __device__ __forceinline__ int qb66_dp4a(const int a, const int b, int c) {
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

// 12-bit field g of the 96-bit metadata word (bit 12*g, little endian across
// {w0,w1,w2}); w3 is the ds/db half2 and is only read as dead high bits, the
// 0xFFF mask removes them (g = 7 ends exactly at bit 96).
static __device__ __forceinline__ uint32_t qb66t_field(const uint4 w, const int g) {
    const uint32_t P[4] = { w.y, w.z, w.w, w.x };
    const int bit = 12 * g;
    const int dw  = bit >> 5;          // dword index 0..2
    const int sh  = bit & 31;          // bit offset inside the dword
    const uint32_t v = (sh == 0) ? P[dw] : ((P[dw] >> sh) | (P[dw + 1] << (32 - sh)));
    return v & 0xFFFu;
}

// --------------------------------------------------------------------------
// c32 variant: granule = 32 consecutive values = exactly one q8_1 block
// --------------------------------------------------------------------------
template <int NWARPS>
__launch_bounds__(32*NWARPS, 1)
static __global__ void qb66t_mmvq(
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

        const uint4 m = metaT[(int64_t) kb * nrows + row];   // 1 load / 256 weights
        union { uint32_t u; __half2 h; } cvt;
        cvt.u = m.x;
        const float2 dm = __half22float2(cvt.h);             // {ds, db<0}

#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const block_q8_1 * yg = yj + kb*8 + g;           // one block per granule
            const uint32_t * yq = (const uint32_t *) yg->qs;
            const uint4 qv = qg[g];
            const uint32_t qw[4] = { qv.x, qv.y, qv.z, qv.w };
            int dot = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dot = qb66_dp4a(qw[i] & 0x0f0f0f0f,        yq[i],     dot);
                dot = qb66_dp4a((qw[i] >> 4) & 0x0f0f0f0f, yq[4 + i], dot);
            }

            const uint32_t f = qb66t_field(m, g);                 // s6 | b6<<6
            const float s = dm.x * (float) (int) (f & 63u);       // ds * s6
            const float b = dm.y * (float) (int) (f >> 6);        // db * b6  (db<0)
            const float2 ds8 = __half22float2(yg->ds);            // {d, d*sum(x)}
            acc += (s * ds8.x) * (float) dot;                     // s * (q.x)
            acc += b * ds8.y;                                     // b * sum(x)
        }
    }

    if (ksplit == 1) {
        dst[(int64_t) j*dst_stride + row] = acc;
    } else {
        partials[((int64_t) blockIdx.y * gridDim.z + j) * nrows + row] = acc;
    }
}

// --------------------------------------------------------------------------
// Q4_K-order variant: granule = 16 low + 16 high nibbles of half a 64-value
// chunk, byte-identical qs to Q4_K-T/Q4_K; bias term needs sx[g]
// --------------------------------------------------------------------------
template <int NWARPS>
__launch_bounds__(32*NWARPS, 1)
static __global__ void qb66t_mmvq_q4korder(
        const uint4 * __restrict__ qsT, const uint4 * __restrict__ metaT,
        const block_q8_1 * __restrict__ y, const float * __restrict__ sx,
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

        const uint4 m = metaT[(int64_t) kb * nrows + row];
        union { uint32_t u; __half2 h; } cvt;
        cvt.u = m.x;
        const float2 dm = __half22float2(cvt.h);
        const float * sxg = sx + kb*8;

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
                dotA = qb66_dp4a(qw[i] & 0x0f0f0f0f,        yqA[off4 + i], dotA);
                dotB = qb66_dp4a((qw[i] >> 4) & 0x0f0f0f0f, yqB[off4 + i], dotB);
            }

            const uint32_t f = qb66t_field(m, g);
            const float s = dm.x * (float) (int) (f & 63u);
            const float b = dm.y * (float) (int) (f >> 6);
            const float2 dsA = __half22float2(yA->ds);
            const float2 dsB = __half22float2(yB->ds);

            acc += (s * dsA.x) * (float) dotA;
            acc += (s * dsB.x) * (float) dotB;
            acc += b * sxg[g];                                    // + b * sum(x)
        }
    }

    if (ksplit == 1) {
        dst[(int64_t) j*dst_stride + row] = acc;
    } else {
        partials[((int64_t) blockIdx.y * gridDim.z + j) * nrows + row] = acc;
    }
}

// --------------------------------------------------------------------------
// fp16 / v_fma_mix dot path (row-major QB-66u's own arithmetic, c32 granule)
// --------------------------------------------------------------------------
static __device__ __forceinline__ float qb66t_h2low(__half2 h) { return __low2float(h); }
static __device__ __forceinline__ float qb66t_h2high(__half2 h) { return __high2float(h); }

static __device__ __forceinline__ float qb66t_dot_dword(const uint32_t w, const uint4 xv) {
    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
    const half2 h1024 = __float2half2_rn(1024.0f);
    float a = 0.0f;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint32_t v = ((w >> (4 * t)) & 0x000F000Fu) | 0x64006400u;
        half2 q2 = *(const half2 *) &v;
        q2 = __hsub2(q2, h1024);                       // exact integer pair 0..15
        half2 x2v = *(const half2 *) &xw[t];
        a = fmaf(qb66t_h2low(q2), qb66t_h2low(x2v), a);
        a = fmaf(qb66t_h2high(q2), qb66t_h2high(x2v), a);
    }
    return a;
}

static __device__ __forceinline__ float qb66t_dot_group(const uint4 qv, const uint4 xd[4]) {
    const float a0 = qb66t_dot_dword(qv.x, xd[0]);
    const float a1 = qb66t_dot_dword(qv.y, xd[1]);
    const float a2 = qb66t_dot_dword(qv.z, xd[2]);
    const float a3 = qb66t_dot_dword(qv.w, xd[3]);
    return (a0 + a1) + (a2 + a3);
}

template <int NWARPS>
__launch_bounds__(32*NWARPS, 1)
static __global__ void qb66t_mmvq_f16(
        const uint4 * __restrict__ qsT, const uint4 * __restrict__ metaT,
        const uint4 * __restrict__ x4, const float * __restrict__ sx,
        float * __restrict__ dst, float * __restrict__ partials,
        const int nrows, const int nkb, const int64_t dst_stride,
        const int kb_per_split, const int ksplit) {
    const int lane = threadIdx.x & 31;
    const int row  = (int) (blockIdx.x*(32*NWARPS) + threadIdx.y*32 + lane);
    const int kb0  = (int) blockIdx.y * kb_per_split;
    const int kb1  = min(kb0 + kb_per_split, nkb);
    if (row >= nrows || kb0 >= nkb) {
        return;
    }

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

        const uint4 m = metaT[(int64_t) kb * nrows + row];
        union { uint32_t u; __half2 h; } cvt;
        cvt.u = m.x;
        const float2 dm = __half22float2(cvt.h);

#pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint4 xd[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) xd[i] = x4[4*(kb*8 + g) + i];
            const uint32_t f = qb66t_field(m, g);
            const float s = dm.x * (float) (int) (f & 63u);
            const float b = dm.y * (float) (int) (f >> 6);
            acc += s * qb66t_dot_group(qg[g], xd);
            acc += b * sx[kb*8 + g];      // sum(x) over this granule (table)
        }
    }

    if (ksplit == 1) {
        dst[row] = acc;
    } else {
        partials[(int64_t) blockIdx.y * nrows + row] = acc;
    }
}

// --------------------------------------------------------------------------
// metadata packer (host side) -- the exact bytes the kernels above read
//   s6[g], b6[g] in [0,63]; ds_bits/db_bits are the fp16 patterns of the shared
//   base pair (db < 0).  Field g lives at bit 12*g of the 96-bit {y,z,w} word.
// --------------------------------------------------------------------------
static inline void qb66t_pack_meta(const int s6[8], const int b6[8],
                                   uint16_t ds_bits, uint16_t db_bits, uint4 * out) {
    out->x = (uint32_t) ds_bits | ((uint32_t) db_bits << 16);
    uint32_t w[3] = {0, 0, 0};
    for (int g = 0; g < 8; ++g) {
        const uint32_t f = ((uint32_t) s6[g] & 63u) | (((uint32_t) b6[g] & 63u) << 6);
        const int bit = 12 * g;
        const int dw = bit >> 5, sh = bit & 31;
        w[dw] |= f << sh;
        if (sh > 20) {
            w[dw + 1] |= f >> (32 - sh);
        }
    }
    out->y = w[0];
    out->z = w[1];
    out->w = w[2];
}

// qs granule packer, c32 order: byte b = value b (low nibble) | value b+16 (high)
static inline void qb66t_pack_granule_c32(const uint8_t q[32], uint8_t out[16]) {
    for (int b = 0; b < 16; ++b) {
        out[b] = (uint8_t) ((q[b] & 0xF) | ((q[b + 16] & 0xF) << 4));
    }
}

// qs granule packer, Q4_K order: 16-byte granule of a 64-value chunk,
// byte l = value l (low) | value l+32 (high)
static inline void qb66t_pack_granule_q4k(const uint8_t q64[64], int half, uint8_t out[16]) {
    for (int l = 0; l < 16; ++l) {
        const int v = 16*half + l;
        out[l] = (uint8_t) ((q64[v] & 0xF) | ((q64[v + 32] & 0xF) << 4));
    }
}

// --------------------------------------------------------------------------
// host side: ksplit + launches (src1 must already be quantised to q8_1 with
// quantize_row_q8_1, y_stride = blocks per column)
// --------------------------------------------------------------------------
int qb66t_ksplit(int64_t nrows, int64_t nkb, int nsm) {
    const int64_t rows_per_block = 32*QB66T_NWARPS;
    const int64_t bx = (nrows + rows_per_block - 1) / rows_per_block;
    int64_t target = 8ll * nsm;
    int ks = (int) ((target + bx - 1) / bx);
    ks = (int) (ks < nkb ? ks : nkb);
    ks = (int) (ks < QB66T_MAX_KSPLIT ? ks : QB66T_MAX_KSPLIT);
    return ks > 1 ? ks : 1;
}

void qb66t_mul_mat_vec(hipStream_t stream,
        const void * qsT, const void * metaT, const void * src1_q8_1,
        float * dst, float * partials,
        int nrows, int nkb, int ncols, int64_t y_stride, int64_t dst_stride, int ksplit) {
    const int kb_per_split = (nkb + ksplit - 1) / ksplit;
    const dim3 block(32, QB66T_NWARPS, 1);
    const dim3 grid((unsigned) ((nrows + 32*QB66T_NWARPS - 1) / (32*QB66T_NWARPS)),
                    (unsigned) ksplit, (unsigned) ncols);
    qb66t_mmvq<QB66T_NWARPS><<<grid, block, 0, stream>>>(
            (const uint4 *) qsT, (const uint4 *) metaT, (const block_q8_1 *) src1_q8_1,
            dst, partials, nrows, nkb, y_stride, dst_stride, kb_per_split, ksplit);
}

void qb66t_mul_mat_vec_q4korder(hipStream_t stream,
        const void * qsT, const void * metaT, const void * src1_q8_1, const void * sx,
        float * dst, float * partials,
        int nrows, int nkb, int ncols, int64_t y_stride, int64_t dst_stride, int ksplit) {
    const int kb_per_split = (nkb + ksplit - 1) / ksplit;
    const dim3 block(32, QB66T_NWARPS, 1);
    const dim3 grid((unsigned) ((nrows + 32*QB66T_NWARPS - 1) / (32*QB66T_NWARPS)),
                    (unsigned) ksplit, (unsigned) ncols);
    qb66t_mmvq_q4korder<QB66T_NWARPS><<<grid, block, 0, stream>>>(
            (const uint4 *) qsT, (const uint4 *) metaT, (const block_q8_1 *) src1_q8_1,
            (const float *) sx, dst, partials, nrows, nkb, y_stride, dst_stride,
            kb_per_split, ksplit);
}

void qb66t_mul_mat_vec_f16(hipStream_t stream,
        const void * qsT, const void * metaT, const void * x2_f16, const void * sx,
        float * dst, float * partials,
        int nrows, int nkb, int ksplit) {
    const int kb_per_split = (nkb + ksplit - 1) / ksplit;
    const dim3 block(32, QB66T_NWARPS, 1);
    const dim3 grid((unsigned) ((nrows + 32*QB66T_NWARPS - 1) / (32*QB66T_NWARPS)),
                    (unsigned) ksplit, 1);
    qb66t_mmvq_f16<QB66T_NWARPS><<<grid, block, 0, stream>>>(
            (const uint4 *) qsT, (const uint4 *) metaT, (const uint4 *) x2_f16,
            (const float *) sx, dst, partials, nrows, nkb, 0, kb_per_split, ksplit);
}
