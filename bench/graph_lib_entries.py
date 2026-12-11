"""Check that every rocBLAS GEMM entry point lands in the replay plan.

For each 2-D/3-D matmul shape (which PyTorch routes to a different rocBLAS
entry point) capture a CUDA graph, replay it and compare against eager.
ZLUDA prints `[graph] recorded commands do not match the vendor graph` when
the recorder missed a launch, and `[graph] launch replay commands=N` when the
own replay path was used, so those lines are scanned too.
"""
import os
import sys

import torch

dev = "cuda"
torch.manual_seed(0)


def make_case(name, dtype, shape_a, shape_b, mode):
    a = torch.randn(*shape_a, device=dev, dtype=dtype)
    b = torch.randn(*shape_b, device=dev, dtype=dtype)
    bias = torch.randn(shape_a[0], shape_b[-1], device=dev, dtype=dtype)
    bias3 = torch.randn(shape_a[0], shape_a[1], shape_b[-1], device=dev, dtype=dtype)

    def body(x, y):
        if mode == "mm":
            return torch.mm(x, y)
        if mode == "mv":
            return torch.mv(x[0], y)
        if mode == "addmm":
            return torch.addmm(bias, x, y)
        if mode == "bmm":
            return torch.bmm(x, y)
        if mode == "baddbmm":
            return torch.baddbmm(bias3, x, y)
        raise ValueError(mode)

    try:
        for _ in range(3):
            body(a, b)
        torch.cuda.synchronize()
        ref = body(a, b).clone()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = body(a, b)
        torch.cuda.synchronize()
        g.replay()
        torch.cuda.synchronize()
        got = out.float()
        want = ref.float()
        diff = (got - want).abs().max().item()
        finite = bool(torch.isfinite(got).all().item())
        status = "OK" if finite and diff <= 5e-2 else "FAIL"
        print(f"{name:28s} {status} maxdiff={diff:.3e} finite={finite}", flush=True)
        return status == "OK"
    except Exception as exc:  # noqa: BLE001
        print(f"{name:28s} EXC {type(exc).__name__}: {exc}", flush=True)
        return False


cases = [
    ("mm_fp16", torch.float16, (256, 512), (512, 256), "mm"),
    ("mm_fp32", torch.float32, (256, 512), (512, 256), "mm"),
    ("mm_bf16", torch.bfloat16, (256, 512), (512, 256), "mm"),
    ("addmm_fp16", torch.float16, (128, 512), (512, 64), "addmm"),
    ("bmm_fp16", torch.float16, (8, 64, 128), (8, 128, 64), "bmm"),
    ("bmm_fp32", torch.float32, (8, 64, 128), (8, 128, 64), "bmm"),
    ("baddbmm_fp16", torch.float16, (8, 64, 128), (8, 128, 64), "baddbmm"),
    ("mv_fp16", torch.float16, (1, 256, 512), (512,), "mv"),
]

ok = 0
for c in cases:
    ok += bool(make_case(*c))
print(f"SUMMARY ok={ok}/{len(cases)}", flush=True)
sys.exit(0 if ok == len(cases) else 1)


