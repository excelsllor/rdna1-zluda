import io, sys

path = r"D:\Ai_Progs\llama.cpp\ggml\src\ggml-cuda\mmvq-q4kt.cu"
src = open(path, encoding="utf-8", newline="").read().replace("\r\n", "\n")

start_marker = "template <int NWARPS>\n__launch_bounds__(32*NWARPS, 1)\nQ4KT_STATIC __global__ void mul_mat_vec_q4kt_kernel("
end_marker = "\nQ4KT_STATIC __global__ void reduce_q4kt_kernel("

i = src.index(start_marker)
j = src.index(end_marker)
old = src[i:j]
assert "q4kt_scale_min(2*c + 0, sc, scA, mA);" in old, "unexpected old body"

new = r'''// The eight granules of one k-block sit in eight independent [group][row]
// planes, i.e. each `global_load_dwordx4` is its own 512-B-per-warp request, so
// a lane can have all eight in flight at once.  Two compile-time knobs decide
// how many and how early:
//
//   Q4KT_PF  0 = one k-block at a time (shipped): issue the 8 granule loads of
//                block kb, then consume them.
//            1 = double buffer: the 8 loads (+ meta) of block kb+1 are issued
//                before block kb is consumed, so the warp always has 9 requests
//                in flight while it runs the 768-instruction dot chain.
//   Q4KT_YST 0 = stage the whole 288-B q8_1 activation block in SGPR up front
//                (shipped; costs ~56 SGPR, and SGPR is what limits this kernel
//                to 9 waves/SIMD).
//            1 = stage 72 B per 64-value chunk, immediately before its use, so
//                at most ~18 SGPR of activation are live (target: 12-16 waves).
//
// The launcher selects the combination from GGML_Q4KT_PF / GGML_Q4KT_YST, so all
// four put the *same* arithmetic in a different schedule and can be A/B-ed
// inside one binary.
#define Q4KT_PF_LOAD(qg, h, k)                                                     \
    do {                                                                           \
        const int64_t _base = (int64_t) (k) * 8 * nrows + row;                     \
        _Pragma("unroll")                                                          \
        for (int _g = 0; _g < 8; ++_g) {                                           \
            (qg)[_g] = qsT[_base + (int64_t) _g * nrows];                          \
        }                                                                          \
        (h) = metaT[(int64_t) (k) * nrows + row];                                   \
    } while (0)

template <int YST>
static __device__ __forceinline__ float q4kt_gemv_block(
        const uint4 (&qg)[8], const uint4 h, const block_q8_1 * GGML_RESTRICT ykb,
        float acc) {
    const float2 dm = q4kt_dm(h.x);
    uint8_t sc[12];
    q4kt_scales(h, sc);

#pragma unroll
    for (int g = 0; g < 8; ++g) {
        if (YST != 0 && (g & 1) == 0) {
            // Compiler barrier between chunks: keeps chunk c's activation load
            // next to the chunk that uses it instead of hoisting all four.
            asm volatile("" ::: "memory");
        }
        const int c    = g >> 1;          // 64-value chunk
        const int off4 = (g & 1) * 4;     // int offset inside the q8_1 block
        const block_q8_1 * yA = ykb + 2*c;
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
    return acc;
}

template <int NWARPS, int PF, int YST>
__launch_bounds__(32*NWARPS, 1)
Q4KT_STATIC __global__ void mul_mat_vec_q4kt_kernel(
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
    if (PF == 0) {
        for (int kb = kb0; kb < kb1; ++kb) {
            uint4 qg[8];
            uint4 h;
            Q4KT_PF_LOAD(qg, h, kb);
            acc = q4kt_gemv_block<YST>(qg, h, yj + kb*8, acc);
        }
    } else {
        uint4 qa[8], qb[8], ha, hb;
        Q4KT_PF_LOAD(qa, ha, kb0);
        int kb = kb0;
        while (kb + 1 < kb1) {
            Q4KT_PF_LOAD(qb, hb, kb + 1);
            acc = q4kt_gemv_block<YST>(qa, ha, yj + kb*8, acc);
            // clamp instead of branch: a repeated load costs 4.6 KB once, a
            // conditional would sit on the critical path of every iteration.
            Q4KT_PF_LOAD(qa, ha, min(kb + 2, kb1 - 1));
            acc = q4kt_gemv_block<YST>(qb, hb, yj + (kb + 1)*8, acc);
            kb += 2;
        }
        if (kb < kb1) {
            acc = q4kt_gemv_block<YST>(qa, ha, yj + kb*8, acc);
        }
    }

    if (ksplit == 1) {
        dst[(int64_t) j*dst_stride + row] = acc;
    } else {
        partials[((int64_t) blockIdx.y * gridDim.z + j) * nrows + row] = acc;
    }
}
'''

src = src[:i] + new + src[j:]
open(path, "w", encoding="utf-8", newline="\r\n").write(src)
print("spliced ok; file now %d bytes" % len(src))
