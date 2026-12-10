"""Validate and benchmark the ZLUDA GEMV M==1 fast path (cublas GemmEx hook).

For M=1 torch dispatches `F.linear`/`addmm` through cublasGemmEx (gemv_model=...);
the fast path replaces rocBLAS' generic gemv with our gfx1010 HIP kernel.
Set ZLUDA_GEMV_M1=0 to measure the rocBLAS baseline, ZLUDA_GEMV_TRACE=1 to see
what the hook intercepts.
"""

import os
import sys
import time

import torch

FAILS = []


def ref_linear(x, w, alpha=1.0, beta=0.0, bias=None):
    # x: (1, k), w: (n, k) -> x @ w.T in fp32, independent of gemm dispatch.
    xf = x.float()
    wf = w.float()
    out = (wf * xf).sum(dim=1, keepdim=True).T
    out = alpha * out
    if bias is not None:
        out = out + beta * bias.float()
    return out


def check(name, dtype, n, k, use_addmm=True):
    torch.manual_seed(0)
    x = torch.randn(1, k, device="cuda", dtype=dtype)
    w = torch.randn(n, k, device="cuda", dtype=dtype)
    ref = ref_linear(x, w)
    if use_addmm:
        c = torch.zeros(1, n, device="cuda", dtype=dtype)
        fast = torch.addmm(c, x, w.t())
    else:
        fast = torch.nn.functional.linear(x, w)
    err = (fast.float() - ref).abs()
    rel = (err / ref.abs().clamp_min(1e-3)).median().item()
    # Relative-median threshold: fp16/bf16 dot rounding dominates absolute error
    # at k=16384 (values ~45), so an absolute mean threshold is meaningless there.
    tol = 1e-5 if dtype == torch.float32 else (1e-3 if dtype == torch.float16 else 5e-3)
    ok = rel < tol
    print(
        f"{name} {str(dtype).split('.')[-1]} n={n} k={k}: max_abs={err.max().item():.3e} "
        f"mean_abs={err.mean().item():.3e} rel_med={rel:.2e} {'OK' if ok else 'FAIL'}"
    )
    if not ok:
        FAILS.append(f"{name} {dtype} n={n} k={k}")


def bench(dtype, n, k, iters=200):
    x = torch.randn(1, k, device="cuda", dtype=dtype)
    w = torch.randn(n, k, device="cuda", dtype=dtype)
    c = torch.zeros(1, n, device="cuda", dtype=dtype)
    for _ in range(20):
        torch.addmm(c, x, w.t())
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        torch.addmm(c, x, w.t())
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000 / iters
    print(f"  addmm m=1 n={n} k={k} {str(dtype).split('.')[-1]}: {ms:.4f} ms/iter")
    return ms


def bench_linear(dtype, n, k, iters=200):
    x = torch.randn(1, k, device="cuda", dtype=dtype)
    w = torch.randn(n, k, device="cuda", dtype=dtype)
    for _ in range(20):
        torch.nn.functional.linear(x, w)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        torch.nn.functional.linear(x, w)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000 / iters
    print(f"  linear m=1 n={n} k={k} {str(dtype).split('.')[-1]}: {ms:.4f} ms/iter")
    return ms


def main():
    print(f"torch {torch.__version__} device={torch.cuda.get_device_name(0)}")
    print(f"ZLUDA_GEMV_M1={os.environ.get('ZLUDA_GEMV_M1', '<unset>')} "
          f"ZLUDA_GEMV_TRACE={os.environ.get('ZLUDA_GEMV_TRACE', '<unset>')}")
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for n, k in ((2048, 2048), (4096, 4096), (8192, 2048), (1024, 16384)):
            check("linear", dtype, n, k)
    print("--- timing ---")
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for n, k in ((2048, 2048), (8192, 2048), (1024, 16384)):
            bench(dtype, n, k)
            bench_linear(dtype, n, k)
    if FAILS:
        print("FAIL: " + "; ".join(FAILS))
        return 1
    print("GEMV M1 OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
