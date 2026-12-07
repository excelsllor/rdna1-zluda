"""Regression test for ZLUDA runtime cp.async zero-fill (masked pipelined loads).

Triton emits `cp.async ... [dst], [src], 0x10, %rN` for masked loads inside
software-pipelined loops. Before the ZLUDA fix the runtime src-size register was
dropped and a full 16-byte copy was performed, corrupting tl.dot operands for
num_stages >= 2. This test must stay exact.
"""
import os
import sys

import torch
import triton
import triton.language as tl

DEV = "cuda"
torch.manual_seed(0)


@triton.jit
def _dot_loop_masked(a_ptr, b_ptr, c_ptr, K,
                     M: tl.constexpr, N: tl.constexpr,
                     BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, N)
    acc = tl.zeros((BLOCK_M, N), tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        offs_k = k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        a = tl.load(a_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=(offs_m[:, None] < M) & mask_k[None, :], other=0.0)
        b = tl.load(b_ptr + offs_n[None, :] * K + offs_k[:, None],
                    mask=mask_k[:, None], other=0.0)
        acc += tl.dot(a, b)
    tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=offs_m[:, None] < M)


def check(M, N, K, BLOCK_M, BLOCK_K, stages, warps):
    a = torch.randn(M, K, device=DEV, dtype=torch.float32)
    b = torch.randn(N, K, device=DEV, dtype=torch.float32)
    c = torch.empty(M, N, device=DEV, dtype=torch.float32)
    grid = (triton.cdiv(M, BLOCK_M),)
    _dot_loop_masked[grid](a, b, c, K, M=M, N=N, BLOCK_M=BLOCK_M,
                           BLOCK_K=BLOCK_K, num_warps=warps, num_stages=stages)
    torch.cuda.synchronize()
    ref = a @ b.T
    err = (c - ref).abs().max().item()
    ok = err < 1e-3
    print(f"stages={stages} warps={warps} M={M} N={N} K={K} BLOCK_K={BLOCK_K}: "
          f"max_err={err:.3e} {'OK' if ok else 'FAIL'}")
    return ok


def main():
    results = []
    for stages in (1, 2, 3):
        results.append(check(64, 16, 16, 64, 32, stages, 4))
    for stages in (2, 3):
        results.append(check(128, 32, 48, 64, 64, stages, 4))
    bad = sum(1 for r in results if not r)
    print(f"SUMMARY ok={len(results)-bad}/{len(results)} bad={bad}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
