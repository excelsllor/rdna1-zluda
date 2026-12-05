// ===========================================================================
// Q4_K_T MMQ -- shared core (device kernel + CPU model of the same code).
//
// The whole block body (mmq_block) lives in this header and is compiled twice:
//   * by hipcc/nvcc for gfx1010 (MMQ_HOST_MODEL not defined) -> shipped kernel
//   * by the host compiler      (MMQ_HOST_MODEL defined)     -> bench cpu_check
// so the CPU proof replays the *same* address arithmetic, the *same* LDS
// layout and the *same* packed-fp16 dot, not a transcription of it.
//
// Only three things differ between the two builds, and all three are primitives
// with a bit-exact software equivalent:
//   mmq_and_or / mmq_pk_add_f16 / mmq_dot_h2   (VALU asm vs C++)
//   mmq_pack_h2                                (__floats2half2_rn vs soft fp16)
//   the 4-lane butterfly in mmq_stage_thread   (__shfl_xor vs precomputed sums,
//                                               see mmq_stage_sums -- the
//                                               butterfly itself is unit-tested
//                                               in cpu_check.cpp)
//
// In-tree copy of bench/q4kt_mmq_impl/mmq_q4kt_common.h: the code below is that
// file unchanged, byte for byte, except for the two include lines and the
// AMD/CUDA split of the four VALU primitives (the same split, for the same
// reason, that bench/cuda_port_fix/llama-cpp-q4kt-cuda.patch does for the MMV
// kernel: one source file, two back ends, HIP untouched).
//
// Weight layout (Q4_K_T, q4kt/tools/q4kt_pack.py), identical to mmvq-q4kt.cu:
//   qs plane   : qsT[(kb*8 + g)*N + row] = uint4, 16 B = granule g of row `row`
//   meta plane : metaT[kb*N + row]       = uint4 { half d, half dmin, u8 sc[12] }
//   granule g, c = g>>1, h = g&1:
//       low  nibbles of bytes 0..15 -> weights 64c + 16h +  0..15   (plane p=0)
//       high nibbles of bytes 0..15 -> weights 64c + 16h + 32..47  (plane p=1)
//   subblock s = k/32 owns (sc_s, m_s) from the 12 packed bytes.
//
// Deferred dequantisation (as in MMV):
//   y_t += a_s * A_{s,t} + b_s * S_{s,t},   a_s = d*sc_s,  b_s = -dmin*m_s
//   A_{s,t} = sum of 32 int4 weights * x   (fp32 accumulator, fp16 operands)
//   S_{s,t} = sum of the 32 activations    (fp32, computed once per k-tile)
// ===========================================================================
#ifndef MMQ_Q4KT_COMMON_H
#define MMQ_Q4KT_COMMON_H

#include <cstdint>

#ifndef QK_K
#define QK_K 256
#endif

// ---------------------------------------------------------------------------
// build mode
// ---------------------------------------------------------------------------
#if defined(MMQ_HOST_MODEL)

#include <cmath>
#include <cstring>

typedef std::uint16_t mmq_half;

struct alignas(16) mmq_uint4   { unsigned x, y, z, w; };
struct alignas(16) mmq_float4  { float x, y, z, w; };

#define MMQ_INLINE   static inline
#define MMQ_MEMBER   inline
#define MMQ_RESTRICT
#define MMQ_BARRIER() do { } while (0)

#else

#include "common.cuh"   // ggml-cuda: brings cuda_fp16.h / hip_fp16.h, half, uint4

typedef half  mmq_half;
typedef uint4 mmq_uint4;
typedef float4 mmq_float4;

#define MMQ_INLINE   static __device__ __forceinline__
#define MMQ_MEMBER   __device__ __forceinline__
#define MMQ_RESTRICT __restrict__
#define MMQ_BARRIER() __syncthreads()

// hipcc defines __HIP_PLATFORM_AMD__ for gfx* targets, nvcc never does.  On the
// AMD path the four int4->fp16 primitives below are VOP3P asm (that is the
// instruction count the static analysis measured); the CUDA path writes the
// same math with intrinsics, and ZLUDA's LLVM AMDGPU back end folds each
// (fpext, fma) pair back into one v_fma_mix_f32 (VOP3PInstructions.td
// MadFmaMixFP32Pats) - the same trick bench/cuda_port_fix relies on for MMV.
#if defined(__HIP_PLATFORM_AMD__)
#define MMQ_AMD_ASM 1
#else
#define MMQ_AMD_ASM 0
#endif

// __launch_bounds__ second argument is "waves per SIMD" on gfx10 but "blocks per
// SM" on NVIDIA, where a 128-thread block cannot hold 16 of them (2048 threads)
// and asking for it only starves the allocator.  The HIP hint stays exactly as
// measured (16 waves / 64 VGPR / 155 spill slots); only the CUDA build caps it.
#if defined(__HIP_PLATFORM_AMD__)
#define MMQ_MINW(nt, w) (w)
#else
#define MMQ_MINW(nt, w) ((w) <= 4 ? (w) : 4)
#endif

// HIP's __shfl_xor takes a 32-bit mask; nvcc 13 only accepts the _sync form.
#if defined(__HIP_PLATFORM_AMD__)
#define MMQ_SHFL_XOR(v, l) __shfl_xor((v), (l))
#else
#define MMQ_SHFL_XOR(v, l) __shfl_xor_sync(0xffffffffu, (v), (l))
#endif

#endif

// ---------------------------------------------------------------------------
// inner-product instruction selection: GGML_Q4KT_MMQ_DOT (see mmq-q4kt.cu)
//
//   0  v_fma_mix_f32, fp32 accumulator, one MAC per instruction -- shipped
//   1  v_pk_fma_f16, fp16 accumulator in packed half2, two MAC per instruction
//
// MMQ_Q4KT_DOT is only the *default* argument (host model, callers that do not
// name the mode); the kernel body takes the mode as a template parameter, so
// the launcher can pick it from the environment at run time and both variants
// live in one translation unit.  Mode 0 must stay bit-for-bit the code this
// file had before mode 1 existed: it is the measured default.
// ---------------------------------------------------------------------------
#ifndef MMQ_Q4KT_DOT
#define MMQ_Q4KT_DOT 0
#endif

// ---------------------------------------------------------------------------
// portable fp16 helpers (host build only; the device uses HIP intrinsics)
// ---------------------------------------------------------------------------
#if defined(MMQ_HOST_MODEL)
MMQ_INLINE float mmq_h16_to_f32(unsigned short b) {
    const unsigned s = (unsigned) (b & 0x8000u) << 16;
    unsigned e = (b >> 10) & 0x1fu;
    unsigned m = b & 0x3ffu;
    unsigned f;
    if (e == 0) {
        if (m == 0) {
            f = s;                                   // +-0
        } else {                                     // subnormal half -> normal float
            e = 127 - 15 + 1;
            while (!(m & 0x400u)) { m <<= 1; --e; }
            m &= 0x3ffu;
            f = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7f800000u | (m << 13);             // inf / nan
    } else {
        f = s | ((e + 127 - 15) << 23) | (m << 13);
    }
    float r;
    std::memcpy(&r, &f, 4);
    return r;
}

// float -> half, round to nearest even.  Every value this model produces is an
// integer in [0, 2048] or such an integer +-1024, i.e. exact in fp16, so the
// rounding mode only has to be *correct*, not subtle.
MMQ_INLINE unsigned short mmq_f32_to_h16(float v) {
    unsigned f;
    std::memcpy(&f, &v, 4);
    const unsigned s = (f >> 16) & 0x8000u;
    const unsigned ebits = (f >> 23) & 0xffu;
    int e = (int) ebits - 127 + 15;
    unsigned m = f & 0x7fffffu;
    if (ebits == 0xffu) {
        return (unsigned short) (s | 0x7c00u | (m ? 0x200u : 0u));
    }
    if (e >= 31) {
        return (unsigned short) (s | 0x7bffu);
    }
    if (e <= 0) {                                    // subnormal / underflow
        if (e < -10) {
            return (unsigned short) s;
        }
        m |= 0x800000u;
        const int sh = 14 - e;
        unsigned hm = m >> sh;
        const unsigned rem  = m & ((1u << sh) - 1u);
        const unsigned half = 1u << (sh - 1);
        if (rem > half || (rem == half && (hm & 1u))) {
            ++hm;
        }
        return (unsigned short) (s | hm);
    }
    unsigned hm = m >> 13;
    const unsigned rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
        ++hm;
        if (hm == 0x400u) { hm = 0; ++e; }
        if (e >= 31) {
            return (unsigned short) (s | 0x7bffu);
        }
    }
    return (unsigned short) (s | ((unsigned) e << 10) | hm);
}
#endif // MMQ_HOST_MODEL

// ---------------------------------------------------------------------------
// the three VALU primitives, bit-identical between device and CPU
// ---------------------------------------------------------------------------

// v_and_or_b32
MMQ_INLINE unsigned mmq_and_or(unsigned a, unsigned b, unsigned c) {
#if defined(MMQ_HOST_MODEL) || !MMQ_AMD_ASM
    return (a & b) | c;                      // CUDA: plain and+or, no asm
#else
    unsigned r;
    asm("v_and_or_b32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
#endif
}

// v_pk_add_f16 on two half2 lanes
MMQ_INLINE unsigned mmq_pk_add_f16(unsigned a, unsigned b) {
#if defined(MMQ_HOST_MODEL)
    const float lo = mmq_h16_to_f32((unsigned short) (a & 0xffffu)) +
                     mmq_h16_to_f32((unsigned short) (b & 0xffffu));
    const float hi = mmq_h16_to_f32((unsigned short) (a >> 16)) +
                     mmq_h16_to_f32((unsigned short) (b >> 16));
    return (unsigned) mmq_f32_to_h16(lo) | ((unsigned) mmq_f32_to_h16(hi) << 16);
#elif !MMQ_AMD_ASM
    // CUDA: add.rn.f16x2.  Same rounding as v_pk_add_f16; the values here are
    // integers in [1024, 2047] and -1024, i.e. exact in fp16 either way.
    union { unsigned u; __half2 h; } in, k, out;
    in.u = a; k.u = b;
    out.h = __hadd2(in.h, k.h);
    return out.u;
#else
    unsigned r;
    asm("v_pk_add_f16 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
#endif
}

// two floats -> packed half2 (low half = lo)
MMQ_INLINE unsigned mmq_pack_h2(float lo, float hi) {
#if defined(MMQ_HOST_MODEL)
    return (unsigned) mmq_f32_to_h16(lo) | ((unsigned) mmq_f32_to_h16(hi) << 16);
#elif !MMQ_AMD_ASM
    union { __half2 h2; unsigned u; } cvt;   // nvcc has no __builtin_memcpy
    cvt.h2 = __floats2half2_rn(lo, hi);
    return cvt.u;
#else
    __half2 h = __floats2half2_rn(lo, hi);
    unsigned r;
    __builtin_memcpy(&r, &h, 4);
    return r;
#endif
}

// the int4 -> fp16 exponent trick: nibbles of bytes (0,2) of `w>>sh`, biased by
// 0x6400 (+1024), then unbiased in fp16 by adding -1024.  The nibble values
// 0..15 are exactly representable in fp16 both ways, so the int4 values come
// out exact.
MMQ_INLINE unsigned mmq_h2(unsigned w, int sh) {
    return mmq_pk_add_f16(mmq_and_or(sh == 0 ? w : (w >> sh), 0x000F000Fu, 0x64006400u),
                          0xE400E400u);
}

// acc += w.lo*x.lo + w.hi*x.hi   (fp16 operands, fp32 accumulator, one MAC per
// v_fma_mix_f32 -- op_sel picks the half, op_sel_hi:[1,1,0] the fp32 acc)
MMQ_INLINE float mmq_dot_h2(float acc, unsigned w, unsigned x) {
#if defined(MMQ_HOST_MODEL)
    acc = std::fma((float) mmq_h16_to_f32((unsigned short) (w & 0xffffu)),
                   (float) mmq_h16_to_f32((unsigned short) (x & 0xffffu)), acc);
    acc = std::fma((float) mmq_h16_to_f32((unsigned short) (w >> 16)),
                   (float) mmq_h16_to_f32((unsigned short) (x >> 16)), acc);
    return acc;
#elif !MMQ_AMD_ASM
    // CUDA: PTX has no half2 x half2 -> fp32 FMA, so this is two
    // cvt.f32.f16 + two fma.rn.f32.  fp32 accumulator on purpose: it keeps the
    // +1024 bias out of the sum and it is what makes the fold into
    // v_fma_mix_f32 fire.  No fp16 accumulator here.
    union { unsigned u; __half2 h; } wv, xv;
    wv.u = w;
    xv.u = x;
    acc = __fmaf_rn(__low2float (wv.h), __low2float (xv.h), acc);
    acc = __fmaf_rn(__high2float(wv.h), __high2float(xv.h), acc);
    return acc;
#else
    asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,1,0]"
        : "+v"(acc) : "v"(w), "v"(x));
    asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[1,1,0] op_sel_hi:[1,1,0]"
        : "+v"(acc) : "v"(w), "v"(x));
    return acc;
#endif
}

// one LDS 128-bit read (8 activations, permuted [0,2,4,6,1,3,5,7]) against the
// four half2 pairs one qs word produced -> 8 MAC
MMQ_INLINE float mmq_dot4(float acc, unsigned u0, unsigned u1, unsigned u2, unsigned u3,
                          const mmq_uint4 & xv) {
    acc = mmq_dot_h2(acc, u0, xv.x);
    acc = mmq_dot_h2(acc, u1, xv.y);
    acc = mmq_dot_h2(acc, u2, xv.z);
    acc = mmq_dot_h2(acc, u3, xv.w);
    return acc;
}

// ---------------------------------------------------------------------------
// mode 1: fp16 accumulate in packed half2 (v_pk_fma_f16)
//
// acc2 += (w.lo*x.lo, w.hi*x.hi) in ONE VOP3P instruction, 2 MAC per
// instruction instead of 1.  Both operands are already fp16: the weights are
// produced by mmq_h2() (which subtracts the +1024 bias per weight, so the +1024
// never enters any sum) and the activations were packed to half2 by
// mmq_stage_thread().
//
// WIDENING INTERVAL AND OVERFLOW BOUND
//   The half2 partial is widened into the fp32 accumulator once per 32-value
//   plane (one `p`), i.e. after at most 32 MAC.  With |w| <= 15 and |x| <= X the
//   partial is bounded by 15*X*32 = 480*X, so fp16's 65504 limit is hit for
//   X > 136.  Real activations are O(1..10), but this is the hard limit: a
//   32-term plane of activations all near 200 would overflow to +inf.  Widening
//   every 16 terms (after each `hh`) would double that bound at the price of a
//   second zero+widening per plane (~+16 % body instructions); it is not
//   implemented, see bench/mmq_dot16/REPORT.md section 7.
//
// ROUNDING
//   Each v_pk_fma_f16 rounds the exact product+accumulator sum to fp16 (11-bit
//   significand, RNE), so above 2048 the spacing is 2, above 4096 it is 4, ...
//   The partial sums here are O(10..60), where the spacing is 0.008..0.06; 32
//   adds random-walk to O(0.01..0.03) on a result of O(20..50), i.e. ~6e-4
//   end-to-end (measured, bench/mmq_dot16/REPORT.md section 4), against ~1e-7
//   for the fp32 accumulator.  The one-hot case (one product per partial) is
//   still bit-exact.
// ---------------------------------------------------------------------------

// d.lo = a.lo*b.lo + c.lo, d.hi = a.hi*b.hi + c.hi  (fp16 in, fp16 out)
MMQ_INLINE unsigned mmq_fma_h2(unsigned c, unsigned a, unsigned b) {
#if defined(MMQ_HOST_MODEL)
    const double xl = (double) mmq_h16_to_f32((unsigned short) (a & 0xffffu));
    const double yl = (double) mmq_h16_to_f32((unsigned short) (b & 0xffffu));
    const double xh = (double) mmq_h16_to_f32((unsigned short) (a >> 16));
    const double yh = (double) mmq_h16_to_f32((unsigned short) (b >> 16));
    const double cl = (double) mmq_h16_to_f32((unsigned short) (c & 0xffffu));
    const double ch = (double) mmq_h16_to_f32((unsigned short) (c >> 16));
    return (unsigned) mmq_f32_to_h16((float) (xl*yl + cl)) |
           ((unsigned) mmq_f32_to_h16((float) (xh*yh + ch)) << 16);
#elif !MMQ_AMD_ASM
    // CUDA: fma.rn.f16x2 -- same arithmetic as v_pk_fma_f16 (one rounding per
    // lane, RNE), so the CUDA build and the HIP build agree.
    union { unsigned u; __half2 h; } av, bv, cv, out;
    av.u = a;
    bv.u = b;
    cv.u = c;
    out.h = __hfma2(av.h, bv.h, cv.h);
    return out.u;
#else
    unsigned r = c;
    asm("v_pk_fma_f16 %0, %1, %2, %0" : "+v"(r) : "v"(a), "v"(b));
    return r;
#endif
}

// acc2 = 8 MAC (4 half2 pairs) of one LDS read
MMQ_INLINE unsigned mmq_dot4_h2(unsigned acc2, unsigned u0, unsigned u1, unsigned u2, unsigned u3,
                                const mmq_uint4 & xv) {
    acc2 = mmq_fma_h2(acc2, u0, xv.x);
    acc2 = mmq_fma_h2(acc2, u1, xv.y);
    acc2 = mmq_fma_h2(acc2, u2, xv.z);
    acc2 = mmq_fma_h2(acc2, u3, xv.w);
    return acc2;
}

// acc += coef * <one fp16 lane of a2>   (fp32 fma, fp16 source, 1 instruction)
MMQ_INLINE float mmq_widen_lo(float acc, unsigned a2, float coef) {
#if defined(MMQ_HOST_MODEL)
    return std::fma(coef, mmq_h16_to_f32((unsigned short) (a2 & 0xffffu)), acc);
#elif !MMQ_AMD_ASM
    union { unsigned u; __half2 h; } v;
    v.u = a2;
    return __fmaf_rn(coef, __low2float(v.h), acc);
#else
    asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[0,1,0]"
        : "+v"(acc) : "v"(coef), "v"(a2));
    return acc;
#endif
}

MMQ_INLINE float mmq_widen_hi(float acc, unsigned a2, float coef) {
#if defined(MMQ_HOST_MODEL)
    return std::fma(coef, mmq_h16_to_f32((unsigned short) (a2 >> 16)), acc);
#elif !MMQ_AMD_ASM
    union { unsigned u; __half2 h; } v;
    v.u = a2;
    return __fmaf_rn(coef, __high2float(v.h), acc);
#else
    asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[0,1,0] op_sel_hi:[0,1,0]"
        : "+v"(acc) : "v"(coef), "v"(a2));
    return acc;
#endif
}

// ---------------------------------------------------------------------------
// metadata decoding (identical to q4kt_scale_min / q4kt_dm of mmvq-q4kt.cu)
// ---------------------------------------------------------------------------
MMQ_INLINE void mmq_dm(unsigned hx, float & d, float & dmin) {
#if defined(MMQ_HOST_MODEL)
    d    = mmq_h16_to_f32((unsigned short) (hx & 0xffffu));
    dmin = mmq_h16_to_f32((unsigned short) (hx >> 16));
#else
    union { unsigned u; __half2 h; } cvt;
    cvt.u = hx;
    const float2 f = __half22float2(cvt.h);
    d    = f.x;
    dmin = f.y;
#endif
}

// a = d*sc_J, b = -dmin*m_J for subblock J (0..7) of the 16-byte meta entry.
MMQ_INLINE void mmq_sm(int j, const mmq_uint4 h, float & a, float & b) {
    int sc, mn;
    if (j < 4) {
        sc = (int) ((h.y >> (8*j)) & 0x3f);
        mn = (int) ((h.z >> (8*j)) & 0x3f);
    } else {
        sc = (int) (((h.w >> (8*(j - 4)))    & 0x0f) | (((h.y >> (8*(j - 4) + 6)) & 0x03) << 4));
        mn = (int) (((h.w >> (8*(j - 4) + 4)) & 0x0f) | (((h.z >> (8*(j - 4) + 6)) & 0x03) << 4));
    }
    float d, dmin;
    mmq_dm(h.x, d, dmin);
    a =    d * (float) sc;
    b = -dmin * (float) mn;
}

template <int J>
MMQ_INLINE void mmq_sm_c(const mmq_uint4 h, float & a, float & b) {
    mmq_sm(J, h, a, b);
}

// ---------------------------------------------------------------------------
// addressing of the transposed layout / of the LDS tile -- the single source of
// truth shared by the kernel and the CPU model
// ---------------------------------------------------------------------------

// 16-byte granule (2c+hh) of row `row` for k-block `kb`
MMQ_INLINE const mmq_uint4 * mmq_gran(const mmq_uint4 * MMQ_RESTRICT qsT,
        int kb, int c, int hh, int nrows, int row) {
    return qsT + (long long) (kb*8 + 2*c + hh)*nrows + row;
}

// 16-byte meta record of row `row` for k-block `kb`
MMQ_INLINE const mmq_uint4 * mmq_meta(const mmq_uint4 * MMQ_RESTRICT metaT,
        int kb, int nrows, int row) {
    return metaT + (long long) kb*nrows + row;
}

// local LDS offset (in halves) of the 8-value block that carries k = 64*cl +
// 16*hh + 8*wp + 32*p .. +7.  Every 8-value block is stored permuted
// [0,2,4,6,1,3,5,7], so the four half2 pairs a qs word yields are contiguous.
MMQ_INLINE int mmq_lds_off(int cl, int hh, int wp, int p) {
    return 64*cl + 16*hh + 8*wp + 32*p;
}

// index of the 32-value activation sum that belongs to (cl, p) inside a K-tile
MMQ_INLINE int mmq_sum_idx(int cl, int p) { return 2*cl + p; }

// row owned by (block, wave, r, lane)
MMQ_INLINE int mmq_row(int bx, int warp, int r, int lane, int N_TILE, int R, int N, bool & ok) {
    const int rr = bx*(N_TILE*R) + (warp*R + r)*32 + lane;
    ok = (rr < N);
    return ok ? rr : (N - 1);
}

// element index of (token j, row) in dst or in the split-K partials [ks][M][N]
MMQ_INLINE long long mmq_out_idx(int j, int row, int N, int dst_stride, int bz, int M, int SPLIT) {
    return SPLIT ? ((long long) bz*M + j)*N + row : (long long) j*dst_stride + row;
}

// k-block range owned by one block.  With SPLIT the slice index is the block's
// z id and `kb1` carries kb_per_split (the grid has ks z-slices, and a launch
// cannot pass a different argument to each of them); without it the range is
// the plain (kb0, kb1) the caller gave.  Shared with the CPU model so the
// slicing itself is part of what the CPU proof covers.
MMQ_INLINE void mmq_kb_range(int SPLIT, int bz, int kb_per_split, int nkb,
        int kb0, int kb1, int & k0, int & k1) {
    if (SPLIT) {
        k0 = bz*kb_per_split;
        k1 = k0 + kb_per_split;
        if (k1 > nkb) k1 = nkb;
        if (k0 > nkb) k0 = nkb;
    } else {
        k0 = kb0;
        k1 = kb1;
    }
}

// ---------------------------------------------------------------------------
// compile-time loop helper (same trick as the skeleton's `Toks`)
// ---------------------------------------------------------------------------
template <int V> struct mmq_int { static const int value = V; };

template <int N> struct mmq_rep {
    template <class F> MMQ_MEMBER static void run(F f) {
        mmq_rep<N-1>::run(f);
        f(mmq_int<N-1>());
    }
};
template <> struct mmq_rep<0> {
    template <class F> MMQ_MEMBER static void run(F) { }
};

// ---------------------------------------------------------------------------
// LDS fill: M_TILE x K_TILE activations of one K-tile (sub-tile of a k-block).
// Each 8-value block is stored as [0,2,4,6,1,3,5,7] so that one ds_read_b128
// hands over exactly the four half2 pairs one qs word produces; every read in
// the compute loop is wave-uniform (lane = row) -> hardware broadcast, zero
// bank conflicts by construction.
// ---------------------------------------------------------------------------
template <int M_TILE, int K_TILE, int NT>
MMQ_INLINE void mmq_stage_thread(const float * MMQ_RESTRICT x, mmq_half * X, float * S,
        const int kb, const int sub, const int j0, const int M, const int x_s1, const int tid) {
    const int NBLK = K_TILE/8;
    const int kbase = kb*QK_K + sub*K_TILE;
#if !defined(MMQ_HOST_MODEL)
#pragma unroll 1
#endif
    for (int s = tid; s < M_TILE*NBLK; s += NT) {
        const int t = s / NBLK;
        const int q = s - t*NBLK;
        const int j = j0 + t;
        mmq_uint4 v;
        v.x = v.y = v.z = v.w = 0u;
        float sum = 0.0f;
        if (j < M) {
            const float * xp = x + (long long) j*x_s1 + kbase + q*8;
            const mmq_float4 p0 = *((const mmq_float4 *) xp);
            const mmq_float4 p1 = *((const mmq_float4 *) (xp + 4));
            v.x = mmq_pack_h2(p0.x, p0.z);           // v0,v2
            v.y = mmq_pack_h2(p1.x, p1.z);           // v4,v6
            v.z = mmq_pack_h2(p0.y, p0.w);           // v1,v3
            v.w = mmq_pack_h2(p1.y, p1.w);           // v5,v7
            sum = ((p0.x + p0.y) + (p0.z + p0.w)) + ((p1.x + p1.y) + (p1.z + p1.w));
        }
        *((mmq_uint4 *) (X + t*K_TILE + q*8)) = v;
#if defined(MMQ_HOST_MODEL)
        (void) sum;   // S is produced by mmq_stage_sums() on the host
#else
        sum += MMQ_SHFL_XOR(sum, 1);
        sum += MMQ_SHFL_XOR(sum, 2);
        if ((q & 3) == 0) {
            S[t*(K_TILE/32) + (q >> 2)] = sum;
        }
#endif
    }
}

#if defined(MMQ_HOST_MODEL)
// The device sums four consecutive 8-blocks with a 2-step butterfly:
//   sum += shfl_xor(sum,1);  sum += shfl_xor(sum,2);   -> (b0+b1)+(b2+b3)
// The CPU model has no lanes, so it computes the identical value directly, in
// the identical order.  cpu_check.cpp additionally emulates the butterfly on
// 32 simulated lanes and asserts that both agree, so the two paths are proven
// equivalent rather than assumed.
template <int M_TILE, int K_TILE>
MMQ_INLINE void mmq_stage_sums(const float * MMQ_RESTRICT x, float * S,
        const int kb, const int sub, const int j0, const int M, const int x_s1) {
    const int NS = K_TILE/32;
    const int kbase = kb*QK_K + sub*K_TILE;
    for (int t = 0; t < M_TILE; ++t) {
        const int j = j0 + t;
        for (int sb = 0; sb < NS; ++sb) {
            float b01, b23;
            if (j < M) {
                const float * xp = x + (long long) j*x_s1 + kbase + sb*32;
                const float * p = xp;
                float s0 = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
                p += 8;
                float s1 = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
                p += 8;
                float s2 = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
                p += 8;
                float s3 = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
                b01 = s0 + s1;
                b23 = s2 + s3;
            } else {
                b01 = b23 = 0.0f;
            }
            S[t*NS + sb] = b01 + b23;
        }
    }
}

// host replacement of the "all NT threads stage" step
template <int M_TILE, int K_TILE, int NT>
MMQ_INLINE void mmq_stage_all(const float * MMQ_RESTRICT x, mmq_half * X, float * S,
        const int kb, const int sub, const int j0, const int M, const int x_s1, const int tid) {
    (void) tid;
    for (int tt = 0; tt < NT; ++tt) {
        mmq_stage_thread<M_TILE, K_TILE, NT>(x, X, S, kb, sub, j0, M, x_s1, tt);
    }
    mmq_stage_sums<M_TILE, K_TILE>(x, S, kb, sub, j0, M, x_s1);
}
#else
template <int M_TILE, int K_TILE, int NT>
MMQ_INLINE void mmq_stage_all(const float * MMQ_RESTRICT x, mmq_half * X, float * S,
        const int kb, const int sub, const int j0, const int M, const int x_s1, const int tid) {
    mmq_stage_thread<M_TILE, K_TILE, NT>(x, X, S, kb, sub, j0, M, x_s1, tid);
}
#endif

// How many tokens' 128-bit LDS reads are issued back to back before the FMAs.
// 1 = read/fma interleaved (one s_waitcnt per read, measured 5.0/group), 2 or 4
// = several independent reads in flight (MMV batches 4; see DESIGN.md 4.1).
#ifndef MMQ_TOKSTEP
#define MMQ_TOKSTEP 1
#endif

// accumulator register type per mode: one fp32 per token (mode 0) or one packed
// half2 per token (mode 1).  Selecting the type at compile time keeps a single
// accumulator array in the body, so the mode that is not compiled in does not
// even leave a dead declaration behind (nvcc warns about those).
template <int DOT> struct mmq_acc { typedef float type; };
template <>         struct mmq_acc<1> { typedef unsigned type; };

// ---------------------------------------------------------------------------
// one 64-value chunk (both planes) of one k-block for one lane
//   CL   : chunk index inside the K-tile (compile-time, so that the two
//          subblock scale decodes are constant shifts)
//   CABS : chunk index inside the k-block = sub*NCK + CL
//   DOT  : 0 = fp32 v_fma_mix_f32 (shipped), 1 = fp16 v_pk_fma_f16
// ---------------------------------------------------------------------------
template <int M_TILE, int K_TILE, int R, int CABS, int CL, int DOT>
MMQ_INLINE void mmq_chunk(const mmq_uint4 * MMQ_RESTRICT qsT, const mmq_uint4 (&h)[R],
        const int (&row)[R], const mmq_half * MMQ_RESTRICT X, const float * MMQ_RESTRICT S,
        const int kb, const int nrows, float (&acc)[R][M_TILE]) {
    const int NS = K_TILE/32;
    constexpr int TS = (M_TILE % MMQ_TOKSTEP == 0) ? MMQ_TOKSTEP : 1;
    constexpr bool F16 = (DOT != 0);
    typedef typename mmq_acc<DOT>::type acc_t;

    // One plane at a time: a single M_TILE-sized temporary stays alive, so the
    // live set is 2*R*M_TILE (acc + A) and not 3*R*M_TILE.  The plane loop is
    // rolled as well: the two planes differ only in a nibble shift and an LDS
    // offset, and unrolling them would put a second copy of the whole token
    // body in the instruction stream (the body has to fit in the 32 KB L1I).
#pragma unroll 1
    for (int p = 0; p < 2; ++p) {
        acc_t A[R][M_TILE];
        float a[R], b[R];
        for (int r = 0; r < R; ++r) {
            mmq_sm(2*CABS + p, h[r], a[r], b[r]);       // low nibbles p=0, high p=1
            for (int t = 0; t < M_TILE; ++t) {
                if constexpr (!F16) {
                    A[r][t] = 0.0f;
                } else {
                    A[r][t] = 0u;
                }
            }
        }
#pragma unroll 1
        for (int hh = 0; hh < 2; ++hh) {
            mmq_uint4 qv[R];
            for (int r = 0; r < R; ++r) {
                qv[r] = *mmq_gran(qsT, kb, CABS, hh, nrows, row[r]);
            }
#pragma unroll
            for (int wp = 0; wp < 2; ++wp) {
                const int sh = 4*p;
                const int lx = mmq_lds_off(CL, hh, wp, p);
                for (int r = 0; r < R; ++r) {
                    const unsigned w0 = wp ? qv[r].z : qv[r].x;
                    const unsigned w1 = wp ? qv[r].w : qv[r].y;
                    const unsigned u0 = mmq_h2(w0, sh);         // k+0, k+2
                    const unsigned u1 = mmq_h2(w1, sh);         // k+4, k+6
                    const unsigned u2 = mmq_h2(w0, sh + 8);     // k+1, k+3
                    const unsigned u3 = mmq_h2(w1, sh + 8);     // k+5, k+7
                    // The token loop MUST be compile-time unrolled: with a
                    // rolled loop A[r][t]/acc[r][t] get a dynamic index, and the
                    // gfx10 backend answers that with v_movrels/v_movreld plus a
                    // ~330-slot spill (measured first iteration of this file:
                    // 4164-instruction body, 16 fma/iteration, 968 B private).
                    mmq_rep<M_TILE/TS>::run([&](auto tg) {
                        constexpr int t0 = TS*decltype(tg)::value;
                        mmq_uint4 xv[TS];
                        mmq_rep<TS>::run([&](auto ti) {
                            constexpr int t = t0 + decltype(ti)::value;
                            xv[decltype(ti)::value] = *((const mmq_uint4 *) (X + t*K_TILE + lx));
                        });
                        mmq_rep<TS>::run([&](auto ti) {
                            constexpr int t = t0 + decltype(ti)::value;
                            if constexpr (!F16) {
                                A[r][t] = mmq_dot4(A[r][t], u0, u1, u2, u3, xv[decltype(ti)::value]);
                            } else {
                                A[r][t] = mmq_dot4_h2(A[r][t], u0, u1, u2, u3, xv[decltype(ti)::value]);
                            }
                        });
                    });
                }
            }
        }
        // deferred dequantisation of this subblock: two FMAs straight into the
        // accumulator (no intermediate rounding, and 2 instructions instead of
        // the 3 of  acc += a*A + b*S).  With the fp16 partial the two
        // v_fma_mix_f32 below are that widening: they add a*<lo of A2> and
        // a*<hi of A2> to the fp32 accumulator without ever materialising a
        // half2 -> float2 conversion, so 3 instructions instead of 2.
        const int si = mmq_sum_idx(CL, p);
        for (int r = 0; r < R; ++r) {
            for (int t = 0; t < M_TILE; ++t) {
                float v = acc[r][t];
                if constexpr (!F16) {
                    v = fmaf(a[r], A[r][t], v);
                } else {
                    v = mmq_widen_lo(v, A[r][t], a[r]);
                    v = mmq_widen_hi(v, A[r][t], a[r]);
                }
                v = fmaf(b[r], S[t*NS + si], v);
                acc[r][t] = v;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// the block body -- compiled for the GPU and for the CPU model
//
//   N_TILE : threads per block (lane = output row)
//   M_TILE : tokens per block (and accumulators per lane)
//   K_TILE : activations tile inside a k-block; 256, 128 or 64
//   R      : rows per lane
//   SPLIT  : 0 -> write dst, 1 -> write the split-K partials
//   DOT    : inner-product mode, see mmq_chunk / MMQ_Q4KT_DOT
// ---------------------------------------------------------------------------
template <int N_TILE, int M_TILE, int K_TILE, int R, int SPLIT, int DOT = MMQ_Q4KT_DOT>
MMQ_INLINE void mmq_block(const mmq_uint4 * MMQ_RESTRICT qsT,
        const mmq_uint4 * MMQ_RESTRICT metaT,
        const float * MMQ_RESTRICT x, float * MMQ_RESTRICT out,
        mmq_half * X, float * S,
        const int N, const int nkb, const int M,
        const int kb0, const int kb1, const int x_s1, const int dst_stride,
        const int tid, const int lane, const int warp,
        const int bx, const int by, const int bz) {
    const int NCK  = K_TILE/64;          // 64-value chunks per K-tile
    const int NSUB = QK_K/K_TILE;        // sub-tiles per k-block
    const int j0   = by*M_TILE;

    int  row[R];
    bool ok[R];
    for (int r = 0; r < R; ++r) {
        row[r] = mmq_row(bx, warp, r, lane, N_TILE, R, N, ok[r]);
    }

    float acc[R][M_TILE];
    for (int r = 0; r < R; ++r) {
        for (int t = 0; t < M_TILE; ++t) {
            acc[r][t] = 0.0f;
        }
    }

    for (int kb = kb0; kb < kb1; ++kb) {
        mmq_uint4 h[R];
        for (int r = 0; r < R; ++r) {
            h[r] = *mmq_meta(metaT, kb, N, row[r]);
        }
        mmq_rep<NSUB>::run([&](auto sc) {
            const int SUB = decltype(sc)::value;
            MMQ_BARRIER();                       // previous sub-tile is consumed
            mmq_stage_all<M_TILE, K_TILE, N_TILE>(x, X, S, kb, SUB, j0, M, x_s1, tid);
            MMQ_BARRIER();
            mmq_rep<NCK>::run([&](auto cc) {
                const int CL = decltype(cc)::value;
                mmq_chunk<M_TILE, K_TILE, R, SUB*NCK + CL, CL, DOT>(qsT, h, row, X, S, kb, N, acc);
            });
        });
    }

    for (int r = 0; r < R; ++r) {
        for (int t = 0; t < M_TILE; ++t) {
            const int j = j0 + t;
            if (ok[r] && j < M) {
                out[mmq_out_idx(j, row[r], N, dst_stride, bz, M, SPLIT)] = acc[r][t];
            }
        }
    }
}

#endif // MMQ_Q4KT_COMMON_H
