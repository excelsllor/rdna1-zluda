import sys

path = r"D:\Ai_Progs\llama.cpp\ggml\src\ggml-cuda\mmvq-q4kt.cu"
src = open(path, encoding="utf-8", newline="").read().replace("\r\n", "\n")

start_marker = "template <int NWARPS>\n__launch_bounds__(32*NWARPS, 1)\nQ4KT_STATIC __global__ void mul_mat_vec_q4kt_kernel("
end_marker = "\nQ4KT_STATIC __global__ void reduce_q4kt_kernel("
i = src.index(start_marker)
j = src.index(end_marker)

new = r'''// The eight granules of one k-block sit in eight independent [group][row]
// planes, so each `global_load_dwordx4` is its own fully coalesced 512-B-per-warp
// request and a lane can have all eight in flight at once.  Two compile-time
// knobs decide how many and how early:
//
//   Q4KT_PF  0 = one k-block at a time (shipped): issue the 8 granule loads of
//                block kb, then consume them.
//            1 = double buffer: the 8 loads (+ meta) of block kb+1 are issued
//                before block kb is consumed, so 9 requests stay in flight while
//                the warp runs the ~768-instruction dot chain (Little's law).
//   Q4KT_YST 0 = stage the whole 288-B q8_1 activation block in SGPR up front
//                (shipped; peak ~7 x s_load_dwordx8 live, and SGPR is what
//                limits this kernel to 9 waves/SIMD).
//            1 = stage 72 B per 64-value chunk, immediately before its use, so
//                at most two chunks of activation are live (~16 SGPR).
//
// Both are template parameters; the launcher picks the combination from
// GGML_Q4KT_PF / GGML_Q4KT_YST so all four schedules live in one binary and can
// be A/B-ed.  The body is a macro, not a __device__ function, so that the
// default 0/0 expansion is textually the shipped loop and its code generation is
// unchanged (a function boundary alone cost 25 SGPR).
#define Q4KT_GEMV_BODY(QG, H, YB, YST)                                            \
    do {                                                                           \
        const float2 dm_ = q4kt_dm((H).x);                                         \
        uint8_t sc[12];                                                            \
        q4kt_scales((H), sc);                                                      \
        _Pragma("unroll")                                                          \
        for (int g = 0; g < 8; ++g) {                                              \
            if ((YST) != 0 && (g & 1) == 0) {                                      \
                asm volatile("" ::: "memory");                                     \
            }                                                                      \
            const int c    = g >> 1;          /* 64-value chunk */                 \
            const int off4 = (g & 1) * 4;     /* int offset inside the q8_1 block */\
            const block_q8_1 * yA = (YB) + 2*c;                                    \
            const block_q8_1 * yB = yA + 1;                                        \
            const uint32_t * yqA = (const uint32_t *) yA->qs;                      \
            const uint32_t * yqB = (const uint32_t *) yB->qs;                      \
                                                                                   \
            const uint4 qv = (QG)[g];                                              \
            const uint32_t qw[4] = { qv.x, qv.y, qv.z, qv.w };                     \
            int dotA = 0;                                                          \
            int dotB = 0;                                                          \
            _Pragma("unroll")                                                      \
            for (int i = 0; i < 4; ++i) {                                          \
                dotA = ggml_cuda_dp4a(qw[i] & 0x0f0f0f0f,        yqA[off4 + i], dotA);\
                dotB = ggml_cuda_dp4a((qw[i] >> 4) & 0x0f0f0f0f, yqB[off4 + i], dotB);\
            }                                                                      \
                                                                                   \
            int scA, mA, scB, mB;                                                  \
            q4kt_scale_min(2*c + 0, sc, scA, mA);                                   \
            q4kt_scale_min(2*c + 1, sc, scB, mB);                                   \
                                                                                   \
            const float2 dsA = __half22float2(yA->ds);                             \
            const float2 dsB = __half22float2(yB->ds);                             \
                                                                                   \
            acc += (dm_.x * scA * dsA.x) * (float) dotA;                           \
            acc += (dm_.x * scB * dsB.x) * (float) dotB;                           \
            /* The min term belongs to a 32-value sub-block, which spans the two   \
               16-byte qs granules g = 2c and g = 2c+1: subtract it only once. */  \
            if ((g & 1) == 0) {                                                    \
                acc -= (dm_.y * mA) * dsA.y;                                       \
                acc -= (dm_.y * mB) * dsB.y;                                       \
            }                                                                      \
        }                                                                          \
    } while (0)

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
            qg[0] = qsT[(int64_t) (kb*8 + 0) * nrows + row];
            qg[1] = qsT[(int64_t) (kb*8 + 1) * nrows + row];
            qg[2] = qsT[(int64_t) (kb*8 + 2) * nrows + row];
            qg[3] = qsT[(int64_t) (kb*8 + 3) * nrows + row];
            qg[4] = qsT[(int64_t) (kb*8 + 4) * nrows + row];
            qg[5] = qsT[(int64_t) (kb*8 + 5) * nrows + row];
            qg[6] = qsT[(int64_t) (kb*8 + 6) * nrows + row];
            qg[7] = qsT[(int64_t) (kb*8 + 7) * nrows + row];

            const uint4 h = metaT[(int64_t) kb * nrows + row];
            Q4KT_GEMV_BODY(qg, h, yj + kb*8, YST);
        }
    } else {
        uint4 qa[8], qb[8];
        uint4 ha, hb;
#define Q4KT_LOAD8(QG, H, K)                                                       \
        _Pragma("unroll")                                                          \
        for (int _g = 0; _g < 8; ++_g) {                                           \
            (QG)[_g] = qsT[(int64_t) ((K)*8 + _g) * nrows + row];                  \
        }                                                                          \
        (H) = metaT[(int64_t) (K) * nrows + row]

        Q4KT_LOAD8(qa, ha, kb0);
        int kb = kb0;
        while (kb + 1 < kb1) {
            Q4KT_LOAD8(qb, hb, kb + 1);
            Q4KT_GEMV_BODY(qa, ha, yj + kb*8, YST);
            // Clamp instead of branching: a repeated load costs 4.6 KB once,
            // a conditional would sit on the critical path of every iteration.
            Q4KT_LOAD8(qa, ha, min(kb + 2, kb1 - 1));
            Q4KT_GEMV_BODY(qb, hb, yj + (kb + 1)*8, YST);
            kb += 2;
        }
        if (kb < kb1) {
            Q4KT_GEMV_BODY(qa, ha, yj + kb*8, YST);
        }
#undef Q4KT_LOAD8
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
print("spliced ok")
