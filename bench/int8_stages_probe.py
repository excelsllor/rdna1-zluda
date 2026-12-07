"""Probe int8_matmul kernel timing vs num_stages / block configs."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import zluda_ops.quant as Q

DEV = "cuda"
torch.manual_seed(0)

m, k, n = 512, 4096, 4096
x = torch.randn(m, k, device=DEV, dtype=torch.float16)
w = torch.randn(n, k, device=DEV, dtype=torch.float16).to(torch.int8)
sc = torch.rand(n, k // 128, device=DEV, dtype=torch.float16)


def bench(fn, n_iter=20, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n_iter * 1e6


# reference: dequant-once path
w_deq = Q.dequantize_int8(w, sc, (n, k), 128)
print("dequant_fp16_us", round(bench(lambda: x @ w_deq.t()), 1))

for stages in (1, 2, 3, 4):
    for bm, bn, bk, warps in ((64, 64, 128, 4), (128, 64, 128, 8), (64, 128, 64, 4)):
        try:
            y = Q.int8_matmul(x, w, sc, block_m=bm, block_n=bn, block_k=bk,
                              num_warps=warps, num_stages=stages)
            ref = (Q.dequantize_int8(w, sc, (n, k), 128) @ x.t()).t()
            err = (y.float() - ref.float()).abs().max().item()
            us = bench(lambda: Q.int8_matmul(x, w, sc, block_m=bm, block_n=bn,
                                             block_k=bk, num_warps=warps,
                                             num_stages=stages))
            print(f"stages={stages} bm={bm} bn={bn} bk={bk} w={warps}: {us:.1f} us err={err:.2e}")
        except Exception as e:
            print(f"stages={stages} bm={bm} bn={bn} bk={bk} w={warps}: FAIL {type(e).__name__}: {str(e)[:120]}")
