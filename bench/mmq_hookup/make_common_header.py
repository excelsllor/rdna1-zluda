"""Derives patch-src/mmq-q4kt-common.h from the proven bench/q4kt_mmq_impl header.

The point of doing it as a transform (instead of retyping 584 lines) is that the
generated file must stay *the same code* the CPU proof (cpu_check.cpp) covers:
the diff is exactly the edits listed in EDITS below, nothing else.
"""
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "q4kt_mmq_impl", "mmq_q4kt_common.h")
DST = os.path.join(HERE, "patch-src", "mmq-q4kt-common.h")


def main():
    with io.open(SRC, "r", encoding="utf-8", newline="") as f:
        s = f.read()
    if "\r\n" in s:
        s = s.replace("\r\n", "\n")

    # ---------------------------------------------------------------- EDITS
    EDITS = []

    old = """//   * by hipcc for gfx1010  (MMQ_HOST_MODEL not defined)  -> the shipped kernel
//   * by the host compiler  (MMQ_HOST_MODEL defined)      -> bench cpu_check
"""
    new = """//   * by hipcc/nvcc for gfx1010 (MMQ_HOST_MODEL not defined) -> shipped kernel
//   * by the host compiler      (MMQ_HOST_MODEL defined)     -> bench cpu_check
"""
    EDITS.append((old, new))

    old = """// Weight layout (Q4_K_T, q4kt/tools/q4kt_pack.py), identical to mmvq-q4kt.cu:
"""
    new = """// In-tree copy of bench/q4kt_mmq_impl/mmq_q4kt_common.h: the code below is that
// file unchanged, byte for byte, except for the two include lines and the
// AMD/CUDA split of the four VALU primitives (the same split, for the same
// reason, that bench/cuda_port_fix/llama-cpp-q4kt-cuda.patch does for the MMV
// kernel: one source file, two back ends, HIP untouched).
//
// Weight layout (Q4_K_T, q4kt/tools/q4kt_pack.py), identical to mmvq-q4kt.cu:
"""
    EDITS.append((old, new))

    old = """#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

typedef half  mmq_half;
typedef uint4 mmq_uint4;
typedef float4 mmq_float4;
"""
    new = """#include "common.cuh"   // ggml-cuda: brings cuda_fp16.h / hip_fp16.h, half, uint4

typedef half  mmq_half;
typedef uint4 mmq_uint4;
typedef float4 mmq_float4;
"""
    EDITS.append((old, new))

    # AMD asm vs generic CUDA: the three primitives with ISA encodings.
    old = """#define MMQ_INLINE   static __device__ __forceinline__
#define MMQ_MEMBER   __device__ __forceinline__
#define MMQ_RESTRICT __restrict__
#define MMQ_BARRIER() __syncthreads()
"""
    new = """#define MMQ_INLINE   static __device__ __forceinline__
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
"""
    EDITS.append((old, new))

    old = """MMQ_INLINE unsigned mmq_and_or(unsigned a, unsigned b, unsigned c) {
#if defined(MMQ_HOST_MODEL)
    return (a & b) | c;
#else
    unsigned r;
    asm("v_and_or_b32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
#endif
}
"""
    new = """MMQ_INLINE unsigned mmq_and_or(unsigned a, unsigned b, unsigned c) {
#if defined(MMQ_HOST_MODEL) || !MMQ_AMD_ASM
    return (a & b) | c;                      // CUDA: plain and+or, no asm
#else
    unsigned r;
    asm("v_and_or_b32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
#endif
}
"""
    EDITS.append((old, new))

    old = """MMQ_INLINE unsigned mmq_pk_add_f16(unsigned a, unsigned b) {
#if defined(MMQ_HOST_MODEL)
    const float lo = mmq_h16_to_f32((unsigned short) (a & 0xffffu)) +
                     mmq_h16_to_f32((unsigned short) (b & 0xffffu));
    const float hi = mmq_h16_to_f32((unsigned short) (a >> 16)) +
                     mmq_h16_to_f32((unsigned short) (b >> 16));
    return (unsigned) mmq_f32_to_h16(lo) | ((unsigned) mmq_f32_to_h16(hi) << 16);
#else
    unsigned r;
    asm("v_pk_add_f16 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
#endif
}
"""
    new = """MMQ_INLINE unsigned mmq_pk_add_f16(unsigned a, unsigned b) {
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
"""
    EDITS.append((old, new))

    old = """MMQ_INLINE float mmq_dot_h2(float acc, unsigned w, unsigned x) {
#if defined(MMQ_HOST_MODEL)
    acc = std::fma((float) mmq_h16_to_f32((unsigned short) (w & 0xffffu)),
                   (float) mmq_h16_to_f32((unsigned short) (x & 0xffffu)), acc);
    acc = std::fma((float) mmq_h16_to_f32((unsigned short) (w >> 16)),
                   (float) mmq_h16_to_f32((unsigned short) (x >> 16)), acc);
    return acc;
#else
    asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,1,0]"
        : "+v"(acc) : "v"(w), "v"(x));
    asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[1,1,0] op_sel_hi:[1,1,0]"
        : "+v"(acc) : "v"(w), "v"(x));
    return acc;
#endif
}
"""
    new = """MMQ_INLINE float mmq_dot_h2(float acc, unsigned w, unsigned x) {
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
"""
    EDITS.append((old, new))

    # nvcc has no __builtin_memcpy: the only thing it did here was a bit-cast.
    old = """#if defined(MMQ_HOST_MODEL)
    return (unsigned) mmq_f32_to_h16(lo) | ((unsigned) mmq_f32_to_h16(hi) << 16);
#else
    __half2 h = __floats2half2_rn(lo, hi);
    unsigned r;
    __builtin_memcpy(&r, &h, 4);
    return r;
#endif
"""
    new = """#if defined(MMQ_HOST_MODEL)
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
"""
    EDITS.append((old, new))

    # __shfl_xor butterfly
    old = """        sum += __shfl_xor(sum, 1);
        sum += __shfl_xor(sum, 2);
"""
    new = """        sum += MMQ_SHFL_XOR(sum, 1);
        sum += MMQ_SHFL_XOR(sum, 2);
"""
    EDITS.append((old, new))

    for old, new in EDITS:
        if s.count(old) != 1:
            sys.exit("edit not applicable (%d hits):\n%s" % (s.count(old), old[:120]))
        s = s.replace(old, new)

    os.makedirs(os.path.dirname(DST), exist_ok=True)
    with io.open(DST, "w", encoding="utf-8", newline="\n") as f:
        f.write(s)
    print("wrote %s (%d bytes, %d edits)" % (DST, len(s), len(EDITS)))


if __name__ == "__main__":
    main()
