#!/usr/bin/env python
"""GEMV fast-path benchmark on the shapes a real Qwen2.5-0.5B decode uses.

The model calls `F.linear` with a 3-D input (1, 1, hidden) during decode, and
PyTorch then dispatches to `cublasGemmStridedBatchedEx(batch_count=1)`, not to
`cublasGemmEx`. Earlier synthetic tests only covered 2-D inputs, so this script
measures both.

Two important details:
  * bias=None is what lm_head / mlp / o_proj actually use in Qwen2.5-0.5B
    (the checkpoint has biases only on q/k/v). `F.linear` with a bias tensor
    takes the cublasLt path, which the `zluda_blas` fast path does not cover.
  * timings use the same sync protocol as bench/gemv_accept.py, so they include
    the ~70 us per-call cost of this machine, not just kernel time.

Run from the repository root through the ZLUDA launcher:

    .\\run-zluda.cmd venv\\Scripts\\python.exe tools\\gemv_model_shapes.py

Exit code: 0 unless a correctness check fails.
"""

from __future__ import annotations

import statistics
import time

import torch
import torch.nn.functional as F

DEV = "cuda"
TOL = {"fp32": 1e-4, "fp16": 3e-2, "bf16": 3e-2}
# (name, N, K) -- Qwen2.5-0.5B: hidden=896, intermediate=4864, vocab=151936.
SHAPES = (
    ("lm_head", 151936, 896),
    ("mlp up", 4864, 896),
    ("qkv (no bias)", 2688, 896),
    ("o_proj", 896, 896),
    ("mlp down", 896, 4864),
)
DTYPES = (("fp16", torch.float16), ("bf16", torch.bfloat16))


def bench(fn, warm=5, iters=20):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(samples)


def main():
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device; run through run-zluda.cmd")
    print(f"device: {torch.cuda.get_device_name(0)} | torch {torch.__version__}")
    print(f"{'shape':16s} {'input':10s} {'type':5s} {'ms':>9s} {'GB/s':>8s} {'rel_fro':>10s}")
    failed = 0
    for name, n, k in SHAPES:
        for dtype_name, dtype in DTYPES:
            w = torch.randn(n, k, dtype=dtype, device=DEV)
            for input_kind, x in (("2-D 1xK", torch.randn(1, k, dtype=dtype, device=DEV)),
                                  ("3-D 1x1xK", torch.randn(1, 1, k, dtype=dtype, device=DEV))):
                y = F.linear(x, w)  # bias=None: the real model path
                torch.cuda.synchronize()
                ref = (x.detach().float().cpu().double()
                       @ w.detach().float().cpu().double().t())
                rel = ((y.detach().float().cpu().double() - ref).norm()
                       / ref.norm().clamp_min(1e-30)).item()
                ms = bench(lambda: F.linear(x, w))
                traffic = (n * k + x.numel() + n) * x.element_size()
                ok = rel <= TOL[dtype_name]
                failed += 0 if ok else 1
                print(f"{name:16s} {input_kind:10s} {dtype_name:5s} {ms:9.4f} "
                      f"{traffic / (ms / 1e3) / 1e9:8.1f} {rel:10.3e}"
                      + ("" if ok else "  FAIL"))
    print(f"\nmodel shapes: {len(SHAPES) * len(DTYPES) * 2 - failed} OK, {failed} FAIL")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
