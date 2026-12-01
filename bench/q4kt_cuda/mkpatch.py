#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mkpatch.py - build the CUDA port of the Q4_K_T kernels out of the HIP kernel.

The CUDA port is deliberately *the same file* as the working HIP kernel, with
only the parts that cannot compile or cannot be expressed on the CUDA backend
replaced:

  1. includes               -> + optional standalone shim (Q4KT_STANDALONE)
  2. Q4KT_STATIC            -> so the standalone ISA harness can instantiate
                               the __global__ templates explicitly
  3. q4kt_unbias/_h2/_dot_h2-> #if __HIP_PLATFORM_AMD__ keeps the gfx1010 asm,
                               #else the CUDA intrinsics (cvt + fma, fp32 acc)
  4. __shfl_xor             -> __shfl_xor_sync (byte-identical semantics, and
                               HIP defines it too; the divergence is warp
                               uniform: j = j0 + (s >> 5) is constant per warp)
  5. host side              -> wrapped in #ifndef Q4KT_STANDALONE
  6. + ggml_cuda_q4kt_use_gemv(): M == 1 must NOT use the dp4a GEMV on the CUDA
                               path (a PTX dp4a is emulated per byte under ZLUDA)

Everything else - layout, block decoding, LDS fill, split-K, launcher - is
untouched, so the two backends run the same arithmetic in the same order.

Outputs
  mmvq-q4kt-cuda.cu                 the ported file (what probe.cu compiles)
  llama-cpp-q4kt-cuda.patch         unified diff against the llama.cpp tree
                                    (mmvq-q4kt.cu, mmvq-q4kt.cuh, ggml-cuda.cu)

Usage:  py -3.11 mkpatch.py [path-to-llama.cpp]
"""
import difflib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = sys.argv[1] if len(sys.argv) > 1 else r"D:\Ai_Progs\llama.cpp"
CUDA_DIR = os.path.join(TREE, "ggml", "src", "ggml-cuda")

REL_CU = "ggml/src/ggml-cuda/mmvq-q4kt.cu"
REL_CUH = "ggml/src/ggml-cuda/mmvq-q4kt.cuh"
REL_DISPATCH = "ggml/src/ggml-cuda/ggml-cuda.cu"


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return f.read()


def sub(text, old, new, what):
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"anchor {what!r}: expected 1 match, got {n}")
    return text.replace(old, new, 1)


# ---------------------------------------------------------------------------
# 1. mmvq-q4kt.cu
# ---------------------------------------------------------------------------
src = read(os.path.join(CUDA_DIR, "mmvq-q4kt.cu"))
E = "\r\n" if "\r\n" in src else "\n"

# 1.1 includes + Q4KT_STATIC
old = (
    '#include "common.cuh"' + E +
    '#include "quantize.cuh"' + E +
    '#include "mmvq.cuh"' + E +
    '#include "mmvq-q4kt.cuh"' + E +
    E +
    '#include <cstdint>' + E +
    '#include <cstdlib>' + E +
    E +
    '#define Q4KT_NWARPS     4' + E
)
new = (
    '// Q4KT_STANDALONE: compile this file on its own (clang, CUDA device pass, no' + E +
    '// llama.cpp tree) so that build.ps1 can count the instructions of the very' + E +
    '// same kernel text that CMake hands to nvcc - see bench/q4kt_cuda/.' + E +
    '#ifdef Q4KT_STANDALONE' + E +
    '#include "q4kt-standalone.cuh"' + E +
    '#else' + E +
    '#include "common.cuh"' + E +
    '#include "quantize.cuh"' + E +
    '#include "mmvq.cuh"' + E +
    '#include "mmvq-q4kt.cuh"' + E +
    E +
    '#include <cstdint>' + E +
    '#include <cstdlib>' + E +
    '#endif' + E +
    E +
    '// `static` inside ggml-cuda (one TU, everything internal); empty when the' + E +
    '// standalone harness instantiates the __global__ templates explicitly.' + E +
    '#ifndef Q4KT_STATIC' + E +
    '#define Q4KT_STATIC static' + E +
    '#endif' + E +
    E +
    '// The second __launch_bounds__ argument is "waves per SIMD" on gfx1010 but' + E +
    '// "blocks per SM" on NVIDIA, and with 128-thread blocks the CUDA limit is 12' + E +
    '// blocks (1536 threads) - asking for more only starves the register' + E +
    '// allocator.  Measured with ptxas 11.8 / sm_86 (probe_minw.ptx):' + E +
    '//   T=8 W=8 -> 64 regs, 260 B spill stores   T=8 W=4 -> 125 regs, 0 spills' + E +
    '//   T=4 W=12 -> 40 regs, 372 B spill stores  T=4 W=8 ->  64 regs, 0 spills' + E +
    '// so the HIP hint (tuned for 16 waves) is capped for the CUDA build only.' + E +
    '#if defined(__HIP_PLATFORM_AMD__)' + E +
    '#define Q4KT_MINW(t, w) (w)' + E +
    '#else' + E +
    '#define Q4KT_MINW(t, w) ((w) <= 4 ? (w) : ((t) >= 8 ? 4 : 8))' + E +
    '#endif' + E +
    E +
    '#define Q4KT_NWARPS     4' + E
)
src = sub(src, old, new, "includes")

# 1.2 the three hot helpers
old = (
    'static __device__ __forceinline__ uint32_t q4kt_unbias(uint32_t h) {' + E +
    '    uint32_t r;' + E +
    '    asm("v_pk_add_f16 %0, %1, %2" : "=v"(r) : "v"(h), "v"(0xE400E400u));' + E +
    '    return r;' + E +
    '}' + E +
    E +
    '// four nibble pairs of one qs word: (p,p+2) (p+1,p+3) (p+32,p+34) (p+33,p+35)' + E +
    'static __device__ __forceinline__ uint32_t q4kt_h2(uint32_t w, int sh) {' + E +
    '    uint32_t r;' + E +
    '    asm("v_and_or_b32 %0, %1, %2, %3"' + E +
    '        : "=v"(r) : "v"(sh == 0 ? w : (w >> sh)), "v"(0x000F000Fu), "v"(0x64006400u));' + E +
    '    return q4kt_unbias(r);' + E +
    '}' + E +
    E +
    '// acc += w.lo*x.lo + w.hi*x.hi, both operands fp16 pairs, accumulator fp32' + E +
    'static __device__ __forceinline__ float q4kt_dot_h2(float acc, uint32_t w, uint32_t x) {' + E +
    '    asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,1,0]"' + E +
    '        : "+v"(acc) : "v"(w), "v"(x));' + E +
    '    asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[1,1,0] op_sel_hi:[1,1,0]"' + E +
    '        : "+v"(acc) : "v"(w), "v"(x));' + E +
    '    return acc;' + E +
    '}' + E
)
new = (
    '// ------------------------------------------------------------------------' + E +
    '// CUDA path: the same four instructions, spelled in PTX.' + E +
    '//' + E +
    '// PTX has no half2 x half2 -> fp32 FMA (ptxas rejects fma.rn.f32.f16x2), so' + E +
    '// the mixed-FMA has to be written as cvt.f32.f16 + fma.rn.f32.  That is not a' + E +
    '// pessimisation on the target: ZLUDA feeds the resulting IR' + E +
    '// (mov.b32{lo,hi} -> extractelement, cvt -> fpext, fma -> llvm.fma) to the' + E +
    '// stock AMDGPU back-end, whose ISel fuses each (fpext, fma) pair back into one' + E +
    '// v_fma_mix_f32 (VOP3PInstructions.td:498 MadFmaMixFP32Pats, ISel' + E +
    '// AMDGPUISelDAGToDAG.cpp:4289 SelectVOP3PMadMixModsImpl).  Nothing here is' + E +
    '// allowed to use an fp16 accumulator: fp32 is what keeps the 1024 bias out of' + E +
    '// the sum and what makes the fusion pattern match.' + E +
    '// ------------------------------------------------------------------------' + E +
    E +
    '#if defined(__HIP_PLATFORM_AMD__) && !defined(Q4KT_FORCE_CUDA_INTRINSICS)' + E +
    E +
    'static __device__ __forceinline__ uint32_t q4kt_unbias(uint32_t h) {' + E +
    '    uint32_t r;' + E +
    '    asm("v_pk_add_f16 %0, %1, %2" : "=v"(r) : "v"(h), "v"(0xE400E400u));' + E +
    '    return r;' + E +
    '}' + E +
    E +
    '// four nibble pairs of one qs word: (p,p+2) (p+1,p+3) (p+32,p+34) (p+33,p+35)' + E +
    'static __device__ __forceinline__ uint32_t q4kt_h2(uint32_t w, int sh) {' + E +
    '    uint32_t r;' + E +
    '    asm("v_and_or_b32 %0, %1, %2, %3"' + E +
    '        : "=v"(r) : "v"(sh == 0 ? w : (w >> sh)), "v"(0x000F000Fu), "v"(0x64006400u));' + E +
    '    return q4kt_unbias(r);' + E +
    '}' + E +
    E +
    '// acc += w.lo*x.lo + w.hi*x.hi, both operands fp16 pairs, accumulator fp32' + E +
    'static __device__ __forceinline__ float q4kt_dot_h2(float acc, uint32_t w, uint32_t x) {' + E +
    '    asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,1,0]"' + E +
    '        : "+v"(acc) : "v"(w), "v"(x));' + E +
    '    asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[1,1,0] op_sel_hi:[1,1,0]"' + E +
    '        : "+v"(acc) : "v"(w), "v"(x));' + E +
    '    return acc;' + E +
    '}' + E +
    E +
    '#else' + E +
    E +
    '// ((w >> 4t) & 0x000F000F) | 0x64006400 is half2(1024+q0, 1024+q1): one packed' + E +
    '// fp16 add of -1024 gives the exact small integers back (add.rn.f16x2, which' + E +
    '// the AMDGPU back-end selects as v_pk_add_f16 - the same instruction HIP uses).' + E +
    'static __device__ __forceinline__ uint32_t q4kt_unbias(uint32_t h) {' + E +
    '    union { uint32_t u; __half2 h; } in, k, out;' + E +
    '    in.u  = h;' + E +
    '    k.u   = 0xE400E400u;            // (-1024.0h, -1024.0h)' + E +
    '    out.h = __hadd2(in.h, k.h);' + E +
    '    return out.u;' + E +
    '}' + E +
    E +
    '// four nibble pairs of one qs word: (p,p+2) (p+1,p+3) (p+32,p+34) (p+33,p+35)' + E +
    'static __device__ __forceinline__ uint32_t q4kt_h2(uint32_t w, int sh) {' + E +
    '    const uint32_t m = ((sh == 0 ? w : (w >> sh)) & 0x000F000Fu) | 0x64006400u;' + E +
    '    return q4kt_unbias(m);         // and + or (+ add.rn.f16x2)' + E +
    '}' + E +
    E +
    '// acc += w.lo*x.lo + w.hi*x.hi, both operands fp16 pairs, accumulator fp32.' + E +
    '// Two cvt.f32.f16 + two fma.rn.f32 per half2 pair; the AMDGPU ISel folds each' + E +
    '// (cvt, fma) pair back into one v_fma_mix_f32 when this runs under ZLUDA.' + E +
    'static __device__ __forceinline__ float q4kt_dot_h2(float acc, uint32_t w, uint32_t x) {' + E +
    '    union { uint32_t u; __half2 h; } wv, xv;' + E +
    '    wv.u = w;' + E +
    '    xv.u = x;' + E +
    '    acc = __fmaf_rn(__low2float (wv.h), __low2float (xv.h), acc);   // .lo' + E +
    '    acc = __fmaf_rn(__high2float(wv.h), __high2float(xv.h), acc);   // .hi' + E +
    '    return acc;' + E +
    '}' + E +
    E +
    '#endif' + E
)
src = sub(src, old, new, "dot helpers")

# 1.3 Q4KT_STATIC on the kernels
old = 'static __global__ void '
n = src.count(old)
if n != 6:
    raise SystemExit(f"expected 6 kernels, got {n}")
src = src.replace(old, 'Q4KT_STATIC __global__ void ')

# 1.4 warp shuffle
src = sub(src, '__shfl_xor(sum, 1)', '__shfl_xor_sync(0xffffffffu, sum, 1)', "shfl 1")
src = sub(src, '__shfl_xor(sum, 2)', '__shfl_xor_sync(0xffffffffu, sum, 2)', "shfl 2")

# 1.4b occupancy hint is a gfx1010 unit, cap it on CUDA.  Anchored on the W_
# position only, so the edit survives extra template arguments (the HIP kernel
# grew a CSTEP parameter while this port was written).
src = sub(src,
          'mul_mat_vec_q4kt_multi_kernel<T_, R_, Q4KT_NWARPS, W_',
          'mul_mat_vec_q4kt_multi_kernel<T_, R_, Q4KT_NWARPS, Q4KT_MINW(T_, W_)',
          "launch macro minw")

# 1.5 host side guard + M == 1 dispatch helper
old = (
    '// --------------------------------------------------------------------------' + E +
    '// host side' + E +
    '// --------------------------------------------------------------------------' + E +
    E +
    'static int q4kt_env_int(const char * name, int def) {' + E
)
new = (
    '#ifndef Q4KT_STANDALONE' + E +
    '// --------------------------------------------------------------------------' + E +
    '// host side' + E +
    '// --------------------------------------------------------------------------' + E +
    E +
    'static int q4kt_env_int(const char * name, int def) {' + E
)
src = sub(src, old, new, "host guard")

old = (
    'int ggml_cuda_q4kt_ksplit(int64_t nrows, int64_t nkb) {' + E
)
new = (
    '// M == 1 dispatch.  The GEMV above is q8_1/dp4a based: on a real NVIDIA card' + E +
    '// __dp4a is one instruction, but the only reason this kernel exists is the HIP' + E +
    '// path, where dp4a has to be emulated (RDNA1 has no v_dot4).  Under ZLUDA a PTX' + E +
    '// dp4a is emulated per byte as well (emit.rs emit_dp4a_software: 16 integer ALU' + E +
    '// ops for one dp4a), which is exactly the tax this port exists to avoid - so on' + E +
    '// the CUDA path M == 1 goes to the dp4a-free MMV kernel instead.' + E +
    '// GGML_Q4KT_GEMV=1 restores the old behaviour; on gfx1010 it is the default' + E +
    '// (157.7 tok/s GEMV vs 157.8 MMV at ncols == 1 - a wash, and the GEMV reads' + E +
    '// 4x fewer activation bytes).' + E +
    'bool ggml_cuda_q4kt_use_gemv() {' + E +
    '#ifdef __HIP_PLATFORM_AMD__' + E +
    '    return true;' + E +
    '#else' + E +
    '    static int v = -1;' + E +
    '    if (v < 0) {' + E +
    '        const char * e = getenv("GGML_Q4KT_GEMV");' + E +
    '        v = e ? (atoi(e) != 0) : 0;' + E +
    '    }' + E +
    '    return v != 0;' + E +
    '#endif' + E +
    '}' + E +
    E +
    'int ggml_cuda_q4kt_ksplit(int64_t nrows, int64_t nkb) {' + E
)
src = sub(src, old, new, "use_gemv")

src = src.rstrip(E) + E + E + "#endif  // Q4KT_STANDALONE" + E

port_path = os.path.join(HERE, "mmvq-q4kt-cuda.cu")
with open(port_path, "w", encoding="utf-8", newline="") as f:
    f.write(src)

# ---------------------------------------------------------------------------
# 2. mmvq-q4kt.cuh
# ---------------------------------------------------------------------------
cuh_src = read(os.path.join(CUDA_DIR, "mmvq-q4kt.cuh"))
E = "\r\n" if "\r\n" in cuh_src else "\n"
old = '// Split-K factor that the launcher picks for a (nrows, nkb) shape.' + E
new = (
    '// True when M == 1 should use the q8_1/dp4a GEMV kernel instead of MMV.' + E +
    '// HIP: yes.  CUDA: no - a PTX dp4a is emulated per byte under ZLUDA.' + E +
    'bool ggml_cuda_q4kt_use_gemv();' + E +
    E +
    '// Split-K factor that the launcher picks for a (nrows, nkb) shape.' + E
)
cuh_new = sub(cuh_src, old, new, "cuh decl")

# ---------------------------------------------------------------------------
# 3. ggml-cuda.cu: route M == 1 to MMV on the CUDA path
# ---------------------------------------------------------------------------
disp_src = read(os.path.join(CUDA_DIR, "ggml-cuda.cu"))
E = "\r\n" if "\r\n" in disp_src else "\n"
old = (
    '        if (ne11 == 1) {' + E +
    '            ggml_cuda_mul_mat_vec_q_q4kt(ctx, src0, src1, dst);' + E +
    '            return;' + E +
    '        }' + E
)
new = (
    '        // The q8_1 GEMV is dp4a-based, and under ZLUDA a PTX dp4a is' + E +
    '        // emulated per byte (16 integer ALU ops for one), so M == 1 takes the' + E +
    '        // dp4a-free MMV kernel on the CUDA path.  GGML_Q4KT_GEMV=1 undoes it.' + E +
    '        if (ne11 == 1 && ggml_cuda_q4kt_use_gemv()) {' + E +
    '            ggml_cuda_mul_mat_vec_q_q4kt(ctx, src0, src1, dst);' + E +
    '            return;' + E +
    '        }' + E
)
disp_new = sub(disp_src, old, new, "dispatch")

# ---------------------------------------------------------------------------
# 4. patch
# ---------------------------------------------------------------------------
def udiff(a, b, rel):
    """git diff --no-index on a 2-file temp tree: it gets the
    '\\ No newline at end of file' case right, which difflib does not."""
    import shutil
    import subprocess
    import tempfile
    tmp = tempfile.mkdtemp(prefix="q4ktdiff")
    try:
        for side, text in (("a", a), ("b", b)):
            p = os.path.join(tmp, side, rel.replace("/", os.sep))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", encoding="utf-8", newline="") as f:
                f.write(text)
        r = subprocess.run(
            ["git", "-c", "core.autocrlf=false", "-c", "core.safecrlf=false",
             "diff", "--no-index", "--no-color", "-U8", "a", "b"],
            cwd=tmp, capture_output=True, text=True, encoding="utf-8", errors="replace")
        out = r.stdout
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    # a/a/ggml/... -> a/ggml/...
    out = out.replace("diff --git a/a/", "diff --git a/").replace(" b/b/", " b/")
    out = out.replace("--- a/a/", "--- a/").replace("+++ b/b/", "+++ b/")
    return [ln + "\n" for ln in out.splitlines()]


chunks = []
for rel, a, b in ((REL_CU, read(os.path.join(CUDA_DIR, "mmvq-q4kt.cu")), src),
                  (REL_CUH, cuh_src, cuh_new),
                  (REL_DISPATCH, disp_src, disp_new)):
    d = udiff(a, b, rel)
    if not d:
        raise SystemExit(f"empty diff for {rel}")
    if not d[0].startswith("diff --git "):
        d.insert(0, f"diff --git a/{rel} b/{rel}{E}")
    chunks.extend(d)

with open(os.path.join(HERE, "llama-cpp-q4kt-cuda.patch"), "w",
          encoding="utf-8", newline="") as f:
    f.write("".join(chunks))

nadd = sum(1 for c in chunks if c.startswith("+") and not c.startswith("+++"))
ndel = sum(1 for c in chunks if c.startswith("-") and not c.startswith("---"))
print(f"wrote {port_path}")
print(f"wrote llama-cpp-q4kt-cuda.patch: {len(chunks)} lines, +{nadd} -{ndel}")
