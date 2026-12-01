// cost.c - the Q4_K_T group body, written once, compiled by the same clang
// front-end to two ISAs:
//   * PTX / sm_86        -> what a CUDA port has to pay
//   * AMDGCN / gfx1010   -> what ZLUDA's LLVM back-end does with the same IR
// (ZLUDA feeds exactly this IR shape to the AMDGPU back-end, see
//  zluda_fma_mix.md: ptx cvt.f32.f16 -> fpext, ptx fma.rn.f32 -> llvm.fma)
//
// Freestanding on purpose: no headers, no CUDA/HIP runtime, only builtins.
//
// One iteration = one 32-weight group (one qs granule + one Q4_K sub-block):
//   16 half2 unpack (4 dwords x 4 nibble pairs) + one (a_s, b_s) epilogue.
// Half2 layout: a half2 holds nibbles (p, p+2) of the qs dword so that one
// 16-byte activation read feeds the four half2 the dword produces
// (bench/q4kt/mmvq-q4kt-mmv.cu, "LDS holds the activations permuted").

typedef _Float16 f16;
typedef f16 h2 __attribute__((ext_vector_type(2)));

// ((w >> 4t) & 0x000F000F) | 0x64006400 == half2(1024+q0, 1024+q1), then one
// packed fp16 subtract of 1024 gives the exact integers.
static inline h2 unpack(const unsigned w, const int sh) {
    const unsigned v = ((w >> sh) & 0x000F000Fu) | 0x64006400u;
    h2 q;
    __builtin_memcpy(&q, &v, 4);
    const h2 k = {1024.0f, 1024.0f};
    return q - k;                      // add.rn.f16x2 / v_pk_add_f16(-1024)
}

static inline float as_f16_lo(const h2 v) { return (float) v[0]; }   // cvt.f32.f16
static inline float as_f16_hi(const h2 v) { return (float) v[1]; }   // cvt.f32.f16 .hi

// ---------------------------------------------------------------------------
// A: naive -- both operands half2, widened per pair (what plain CUDA does)
// ---------------------------------------------------------------------------
float __attribute__((noinline))
group_a(const unsigned *qs, const h2 *x, const float a, const float b,
        const float sx, float acc) {
    float A = 0.0f;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const h2 q = unpack(qs[d], 4 * t);
            const h2 xv = x[4 * d + t];
            A = __builtin_fmaf(as_f16_lo(q), as_f16_lo(xv), A);
            A = __builtin_fmaf(as_f16_hi(q), as_f16_hi(xv), A);
        }
    }
    acc = __builtin_fmaf(a, A, acc);       // y += a_s * A
    acc = __builtin_fmaf(b, sx, acc);      // y += b_s * S
    return acc;
}

// ---------------------------------------------------------------------------
// B: activations pre-converted to fp32 (x cvt hoisted out of the row loop;
//    costs 2x the bytes for x in LDS)
// ---------------------------------------------------------------------------
float __attribute__((noinline))
group_b(const unsigned *qs, const float *x, const float a, const float b,
        const float sx, float acc) {
    float A = 0.0f;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const h2 q = unpack(qs[d], 4 * t);
            const float *xv = x + 2 * (4 * d + t);
            A = __builtin_fmaf(as_f16_lo(q), xv[0], A);
            A = __builtin_fmaf(as_f16_hi(q), xv[1], A);
        }
    }
    acc = __builtin_fmaf(a, A, acc);
    acc = __builtin_fmaf(b, sx, acc);
    return acc;
}

// ---------------------------------------------------------------------------
// C: fp16 accumulator (HIP "Vh"): one packed fp16 FMA per pair, no widening
// ---------------------------------------------------------------------------
float __attribute__((noinline))
group_c(const unsigned *qs, const h2 *x, const float a, const float b,
        const float sx, float acc) {
    h2 hacc = {0.0f, 0.0f};
#pragma unroll
    for (int d = 0; d < 4; ++d) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const h2 q = unpack(qs[d], 4 * t);
            hacc = __builtin_elementwise_fma(q, x[4 * d + t], hacc);
        }
    }
    const float A = (float) hacc[0] + (float) hacc[1];
    acc = __builtin_fmaf(a, A, acc);
    acc = __builtin_fmaf(b, sx, acc);
    return acc;
}

// ---------------------------------------------------------------------------
// loop forms: the real kernels run one of these per group in a g loop, and the
// HIP 96.0/group figure was counted on such a loop body (incl. addressing).
// ---------------------------------------------------------------------------
// The bodies are written out again inside the loops (not calls) so the counted
// loop body is one point of comparison with the HIP 96.0, which was measured on
// a loop body that also contains the address increments.
void __attribute__((noinline))
mmv_a(const unsigned *qs, const h2 *x, const float *ab, const float *S,
      float *dst, const int ng) {
    float acc = 0.0f;
#pragma unroll 1
    for (int g = 0; g < ng; ++g) {
        const unsigned *q = qs + 4 * g;
        const h2 *xv = x + 16 * g;
        float A = 0.0f;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const h2 qq = unpack(q[d], 4 * t);
                const h2 xx = xv[4 * d + t];
                A = __builtin_fmaf(as_f16_lo(qq), as_f16_lo(xx), A);
                A = __builtin_fmaf(as_f16_hi(qq), as_f16_hi(xx), A);
            }
        }
        acc = __builtin_fmaf(ab[2 * g], A, acc);
        acc = __builtin_fmaf(ab[2 * g + 1], S[g], acc);
    }
    dst[0] = acc;
}

void __attribute__((noinline))
mmv_b(const unsigned *qs, const float *x, const float *ab, const float *S,
      float *dst, const int ng) {
    float acc = 0.0f;
#pragma unroll 1
    for (int g = 0; g < ng; ++g) {
        const unsigned *q = qs + 4 * g;
        const float *xv = x + 32 * g;
        float A = 0.0f;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const h2 qq = unpack(q[d], 4 * t);
                const float *xx = xv + 2 * (4 * d + t);
                A = __builtin_fmaf(as_f16_lo(qq), xx[0], A);
                A = __builtin_fmaf(as_f16_hi(qq), xx[1], A);
            }
        }
        acc = __builtin_fmaf(ab[2 * g], A, acc);
        acc = __builtin_fmaf(ab[2 * g + 1], S[g], acc);
    }
    dst[0] = acc;
}

void __attribute__((noinline))
mmv_c(const unsigned *qs, const h2 *x, const float *ab, const float *S,
      float *dst, const int ng) {
    float acc = 0.0f;
#pragma unroll 1
    for (int g = 0; g < ng; ++g) {
        const unsigned *q = qs + 4 * g;
        const h2 *xv = x + 16 * g;
        h2 hacc = {0.0f, 0.0f};
#pragma unroll
        for (int d = 0; d < 4; ++d) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                hacc = __builtin_elementwise_fma(unpack(q[d], 4 * t), xv[4 * d + t], hacc);
            }
        }
        const float A = (float) hacc[0] + (float) hacc[1];
        acc = __builtin_fmaf(ab[2 * g], A, acc);
        acc = __builtin_fmaf(ab[2 * g + 1], S[g], acc);
    }
    dst[0] = acc;
}
