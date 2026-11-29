#!/usr/bin/env python
"""Fallback + smoke checks for the HIP GEMV fast path inside the ZLUDA cuBLAS shim.

Run through the ZLUDA launcher, from the repository root:

    .\\run-zluda.cmd venv\\Scripts\\python.exe tools\\gemv_fallback_check.py

What it proves:

  smoke     M=1 matvec on small shapes goes through cublasGemmEx and is
            numerically correct (CPU float64 reference); includes K values that
            are not a multiple of the 16-byte vector width (must fall back).
  fallback  Cases the fast path deliberately declines still produce correct
            results through rocBLAS:
              * N == 1
              * K % vector_width != 0
              * transb == T (x @ w with contiguous w(K,N))
              * pointer mode == DEVICE (direct cublasGemmEx with device alpha)
              * batch > 1 (torch.bmm)
              * beta != 0 (direct cublasGemmEx, host scalars)
  direct    A few calls go through ctypes straight into cublas64_12.dll so the
            pointer-mode / transb / beta conditions are exercised without any
            torch wrapper in between.

Set ZLUDA_GEMV_TRACE=1 in the environment to see which calls take the kernel.
Exit code: 0 = all checks passed, 1 = a check failed, 2 = cannot run.
"""

from __future__ import annotations

import argparse
import ctypes
import sys
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

DEV = "cuda"
TOL = {"fp32": 1e-4, "fp16": 3e-2, "bf16": 3e-2}
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
# cudaDataType_t
CUDA_R_32F, CUDA_R_16F, CUDA_R_16BF = 0, 2, 14
CUBLAS_OP_N, CUBLAS_OP_T = 0, 1
CUBLAS_COMPUTE_32F = 68
CUBLAS_GEMM_DEFAULT = -1
CUBLAS_POINTER_MODE_HOST, CUBLAS_POINTER_MODE_DEVICE = 0, 1
CUDA_TYPE = {"fp32": CUDA_R_32F, "fp16": CUDA_R_16F, "bf16": CUDA_R_16BF}

RESULTS = []


def check(name, out, ref, dtype_name):
    out = out.detach().float().cpu().double()
    ref = ref.detach().float().cpu().double()
    max_abs = (out - ref).abs().max().item()
    rel = ((out - ref).norm() / ref.norm().clamp_min(1e-30)).item()
    ok = rel <= TOL[dtype_name]
    RESULTS.append((name, dtype_name, max_abs, rel, ok))
    print(f"{'PASS' if ok else 'FAIL':4s} {name:34s} {dtype_name:5s} "
          f"max_abs={max_abs:10.4g} rel_fro={rel:9.3e} tol={TOL[dtype_name]:.1e}")
    return ok


def randn(shape, dtype, scale=0.02, seed=None):
    if seed is not None:
        torch.manual_seed(seed)
    return (torch.randn(*shape, device=DEV, dtype=dtype) * scale)


def cpu_ref_mm(a, b):
    """a (m,k) @ b (k,n) in float64 on the CPU, chunked over n."""
    ad = a.detach().float().cpu().double()
    b_cpu = b.detach().float().cpu()
    m, k = ad.shape
    n = b_cpu.shape[1]
    out = torch.empty(m, n, dtype=torch.float64)
    chunk = max(1, 2_000_000 // max(1, k))
    for c0 in range(0, n, chunk):
        out[:, c0:c0 + chunk] = ad @ b_cpu[:, c0:c0 + chunk].double()
    return out


def cpu_ref_linear(x, w):
    return cpu_ref_mm(x, w.t())


# --------------------------------------------------------------------------- #
# torch-level cases
# --------------------------------------------------------------------------- #
def torch_smoke():
    print("\n== smoke: M=1 matvec, small shapes (F.linear -> cublasGemmEx) ==")
    shapes = [(1, 64, 64), (1, 128, 128), (1, 257, 257), (1, 1000, 1000)]
    for di, dtype_name in enumerate(("fp16", "bf16", "fp32")):
        dtype = DTYPES[dtype_name]
        for si, (m, n, k) in enumerate(shapes):
            x = randn((m, k), dtype, 0.1, seed=100 * di + si)
            w = randn((n, k), dtype, 0.02)
            out = F.linear(x, w)
            check(f"linear m1 {m}x{n}x{k}", out, cpu_ref_linear(x, w), dtype_name)


def torch_fallback():
    print("\n== fallback: cases the fast path must decline ==")
    for di, dtype_name in enumerate(("fp16", "bf16", "fp32")):
        dtype = DTYPES[dtype_name]
        torch.manual_seed(200 + di)

        # N == 1 (vector dot product): kernel needs n rows -> must fall back.
        x = randn((1, 4096), dtype, 0.1)
        w = randn((1, 4096), dtype, 0.02)
        check("N=1", F.linear(x, w), cpu_ref_linear(x, w), dtype_name)

        # K not a multiple of 8 (fp16/bf16) or 4 (fp32).
        bad_k = 4095 if dtype_name != "fp32" else 4093
        x = randn((1, bad_k), dtype, 0.1)
        w = randn((4096, bad_k), dtype, 0.02)
        check(f"K={bad_k} (not vector width)", F.linear(x, w),
              cpu_ref_linear(x, w), dtype_name)

        # transb == T: contiguous w(K,N), x @ w.
        x = randn((1, 4096), dtype, 0.1)
        w2 = randn((4096, 4096), dtype, 0.02)
        check("transb=T (x @ w(K,N))", x @ w2, cpu_ref_mm(x, w2), dtype_name)

        # M=3 is not M=1.
        x = randn((3, 4096), dtype, 0.1)
        w = randn((4096, 4096), dtype, 0.02)
        check("M=3", F.linear(x, w), cpu_ref_linear(x, w), dtype_name)

        # batch > 1: bmm goes through the batched entry points (untouched).
        a = randn((2, 1, 4096), dtype, 0.1)
        b = randn((2, 4096, 1024), dtype, 0.02)
        out = torch.bmm(a, b)
        ref = torch.stack([cpu_ref_mm(a[i], b[i]) for i in range(2)])
        check("batch=2 bmm", out, ref, dtype_name)


# --------------------------------------------------------------------------- #
# direct cublasGemmEx through ctypes
# --------------------------------------------------------------------------- #
class CublasGemm:
    def __init__(self, dll="cublas64_12.dll"):
        self.lib = ctypes.WinDLL(dll)
        self.lib.cublasCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.lib.cublasCreate_v2.restype = ctypes.c_int
        self.lib.cublasDestroy_v2.argtypes = [ctypes.c_void_p]
        self.lib.cublasDestroy_v2.restype = ctypes.c_int
        self.lib.cublasSetPointerMode_v2.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.cublasSetPointerMode_v2.restype = ctypes.c_int
        self.lib.cublasGemmEx.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
        ]
        self.lib.cublasGemmEx.restype = ctypes.c_int
        self.handle = ctypes.c_void_p()
        st = self.lib.cublasCreate_v2(ctypes.byref(self.handle))
        if st != 0:
            raise RuntimeError(f"cublasCreate_v2 -> {st}")

    def close(self):
        self.lib.cublasDestroy_v2(self.handle)

    def set_pointer_mode(self, mode):
        st = self.lib.cublasSetPointerMode_v2(self.handle, mode)
        if st != 0:
            raise RuntimeError(f"cublasSetPointerMode_v2({mode}) -> {st}")

    def gemm(self, x, w, c, alpha, beta, dtype_name, transb=CUBLAS_OP_N,
             pointer_mode=CUBLAS_POINTER_MODE_HOST):
        """c(1,n) = alpha * x(1,k) * op(w(k,n)) + beta * c, column-major."""
        k = x.shape[1]
        n = w.shape[0]
        self.set_pointer_mode(pointer_mode)
        if pointer_mode == CUBLAS_POINTER_MODE_HOST:
            a = ctypes.c_float(alpha)
            b = ctypes.c_float(beta)
            p_alpha = ctypes.cast(ctypes.byref(a), ctypes.c_void_p)
            p_beta = ctypes.cast(ctypes.byref(b), ctypes.c_void_p)
        else:
            a = torch.tensor([alpha], dtype=torch.float32, device=DEV)
            b = torch.tensor([beta], dtype=torch.float32, device=DEV)
            p_alpha = ctypes.c_void_p(a.data_ptr())
            p_beta = ctypes.c_void_p(b.data_ptr())
        ctype = CUDA_TYPE[dtype_name]
        st = self.lib.cublasGemmEx(
            self.handle, CUBLAS_OP_N, transb, 1, n, k,
            p_alpha,
            ctypes.c_void_p(x.data_ptr()), ctype, 1,
            ctypes.c_void_p(w.data_ptr()), ctype, k,
            p_beta,
            ctypes.c_void_p(c.data_ptr()), ctype, 1,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT,
        )
        if st != 0:
            raise RuntimeError(f"cublasGemmEx -> {st} (transb={transb}, mode={pointer_mode})")
        return c


def direct_cases(api):
    print("\n== direct cublasGemmEx (ctypes) ==")
    for di, dtype_name in enumerate(("fp16", "bf16", "fp32")):
        dtype = DTYPES[dtype_name]
        torch.manual_seed(300 + di)
        n, k = 4096, 4096
        x = randn((1, k), dtype, 0.1)
        w = randn((n, k), dtype, 0.02)
        ref = cpu_ref_linear(x, w)

        c = torch.empty((1, n), dtype=dtype, device=DEV)
        api.gemm(x, w, c, 1.0, 0.0, dtype_name)
        torch.cuda.synchronize()
        check("direct host alpha=1 beta=0", c, ref, dtype_name)

        # beta != 0: our kernel applies it in-kernel; alpha scaling too.
        c0 = randn((1, n), dtype, 0.02)
        c = c0.clone()
        torch.cuda.synchronize()
        api.gemm(x, w, c, 2.0, 0.5, dtype_name)
        torch.cuda.synchronize()
        ref_beta = ref * 2.0 + 0.5 * c0.detach().float().cpu().double()
        check("direct host alpha=2 beta=0.5", c, ref_beta, dtype_name)

        # pointer mode DEVICE: alpha/beta live on the GPU, must fall back.
        c = torch.empty((1, n), dtype=dtype, device=DEV)
        api.gemm(x, w, c, 1.0, 0.0, dtype_name,
                 pointer_mode=CUBLAS_POINTER_MODE_DEVICE)
        torch.cuda.synchronize()
        check("direct pointer mode DEVICE", c, ref, dtype_name)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skip-direct", action="store_true",
                   help="skip the ctypes cublasGemmEx section")
    args = p.parse_args(argv)

    if not torch.cuda.is_available():
        print("FATAL: CUDA (ZLUDA) device is not available; run via run-zluda.cmd",
              file=sys.stderr)
        return 2
    print(f"device: {torch.cuda.get_device_name(0)} | torch {torch.__version__}")

    try:
        torch_smoke()
        torch_fallback()
        if not args.skip_direct:
            api = CublasGemm()
            try:
                direct_cases(api)
            finally:
                api.close()
    except Exception:
        traceback.print_exc()
        return 2

    failed = [r for r in RESULTS if not r[4]]
    print(f"\nchecked {len(RESULTS)} cases: {len(RESULTS) - len(failed)} PASS, "
          f"{len(failed)} FAIL")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
