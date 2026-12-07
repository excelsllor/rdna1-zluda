"""Timing of int8_matmul at the phase-2 benchmark shape (m=64, k=n=2048)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import zluda_ops.quant as Q

torch.manual_seed(0)
n, k, m = 2048, 2048, 64
w = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.05
x = torch.randn(m, k, device="cuda", dtype=torch.float16)
wi8, sc = Q.quantize_int8(w, 128)
ref = (Q.dequantize_int8(wi8, sc, (n, k), 128) @ x.t()).t()
wdeq = Q.dequantize_int8(wi8, sc, (n, k), 128)


def bench(fn, n=20, warm=5):
    import time
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1e6


print("dequant_once_us", round(bench(lambda: x @ wdeq.t()), 1))
for stages in (1, 2, 3, 4):
    for bm in (32, 64):
        for bn in (32, 64, 128):
            for bk in (64, 128):
                try:
                    y = Q.int8_matmul(x, wi8, sc, block_m=bm, block_n=bn, block_k=bk,
                                      num_warps=4, num_stages=stages)
                    err = (y.float() - ref.float()).abs().max().item()
                    us = bench(lambda: Q.int8_matmul(x, wi8, sc, block_m=bm, block_n=bn,
                                                     block_k=bk, num_warps=4,
                                                     num_stages=stages))
                    print(f"stages={stages} bm={bm} bn={bn} bk={bk}: {us:.1f} us err={err:.2e}")
                except Exception as e:
                    print(f"stages={stages} bm={bm} bn={bn} bk={bk}: FAIL {type(e).__name__}: {str(e)[:80]}")
