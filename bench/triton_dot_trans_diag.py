"""Minimal repro: tl.dot with transposed-B load vs contiguous layout (fp32 and fp16)."""
import os
import sys

import torch
import triton
import triton.language as tl


@triton.jit
def dot_contig(a_ptr, b_ptr, o_ptr, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    om = pm * BLOCK_M + tl.arange(0, BLOCK_M)
    on = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    ok = tl.arange(0, BLOCK_K)
    a = tl.load(a_ptr + om[:, None] * K + ok[None, :], mask=(om[:, None] < M) & (ok[None, :] < K), other=0.0)
    b = tl.load(b_ptr + ok[:, None] * N + on[None, :], mask=(ok[:, None] < K) & (on[None, :] < N), other=0.0)
    acc = tl.dot(a, b)
    tl.store(o_ptr + om[:, None] * N + on[None, :], acc.to(o_ptr.dtype.element_ty),
             mask=(om[:, None] < M) & (on[None, :] < N))


@triton.jit
def dot_transposed_b(a_ptr, bt_ptr, o_ptr, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """bt is stored as (N, K) row-major: bt[n, k] == b[k, n]."""
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    om = pm * BLOCK_M + tl.arange(0, BLOCK_M)
    on = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    ok = tl.arange(0, BLOCK_K)
    a = tl.load(a_ptr + om[:, None] * K + ok[None, :], mask=(om[:, None] < M) & (ok[None, :] < K), other=0.0)
    bt = tl.load(bt_ptr + ok[:, None] * 1 + on[None, :] * K,
                 mask=(ok[:, None] < K) & (on[None, :] < N), other=0.0)
    acc = tl.dot(a, bt)
    tl.store(o_ptr + om[:, None] * N + on[None, :], acc.to(o_ptr.dtype.element_ty),
             mask=(om[:, None] < M) & (on[None, :] < N))


def run(dtype, M, N, K, bm=64, bn=64):
    torch.manual_seed(0)
    a = torch.randn(M, K, device="cuda", dtype=dtype)
    b = torch.randn(K, N, device="cuda", dtype=dtype)
    bt = b.t().contiguous()
    ref = (a.float() @ b.float())
    o1 = torch.empty(M, N, device="cuda", dtype=dtype)
    o2 = torch.empty(M, N, device="cuda", dtype=dtype)
    grid = (triton.cdiv(M, bm), triton.cdiv(N, bn))
    dot_contig[grid](a, b, o1, M, N, K, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=16)
    dot_transposed_b[grid](a, bt, o2, M, N, K, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=16)
    torch.cuda.synchronize()
    d1 = (o1.float() - ref).abs()
    d2 = (o2.float() - ref).abs()
    print(f"{dtype} M{M} N{N} K{K}: contig max={d1.max().item():.3e}  transposedB max={d2.max().item():.3e}")


def main():
    for dt in (torch.float32, torch.float16):
        for K in (16, 32):
            run(dt, 128, 64, K)
            run(dt, 64, 128, K)
        run(dt, 128, 64, 16, bm=128, bn=64)


if __name__ == "__main__":
    main()
    print("DONE")
