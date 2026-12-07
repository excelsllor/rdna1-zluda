"""Isolate the masked cp.async / K-padding bug seen in mamba bmm (K=16, BLOCK_K=32)."""
import torch
import triton
import triton.language as tl


@triton.jit
def dot_masked(a_ptr, b_ptr, o_ptr, M, N, K,
               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    om = tl.arange(0, BLOCK_M)
    on = tl.arange(0, BLOCK_N)
    ok = tl.arange(0, BLOCK_K)
    a = tl.load(a_ptr + om[:, None] * K + ok[None, :],
                mask=(om[:, None] < M) & (ok[None, :] < K), other=0.0)
    b = tl.load(b_ptr + ok[:, None] * N + on[None, :],
                mask=(ok[:, None] < K) & (on[None, :] < N), other=0.0)
    acc = tl.dot(a, b)
    tl.store(o_ptr + om[:, None] * N + on[None, :], acc,
             mask=(om[:, None] < M) & (on[None, :] < N))


def run(K, BLOCK_K, ns, dtype=torch.float32, M=128, N=64):
    torch.manual_seed(0)
    a = torch.randn(M, K, device="cuda", dtype=dtype)
    b = torch.randn(K, N, device="cuda", dtype=dtype)
    ref = a.float() @ b.float()
    out = torch.full((M, N), float("nan"), device="cuda", dtype=torch.float32)
    dot_masked[(1,)](a, b, out, M, N, K, BLOCK_M=128, BLOCK_N=64, BLOCK_K=BLOCK_K,
                     num_warps=4, num_stages=ns)
    torch.cuda.synchronize()
    d = (out - ref).abs()
    print(f"K={K} BLOCK_K={BLOCK_K} stages={ns} dtype={str(dtype)[6:]}: "
          f"max={d.max().item():.3e} mean={d.mean().item():.3e} nan={bool(torch.isnan(out).any().item())}")


if __name__ == "__main__":
    for ns in (1, 2, 3, 4):
        run(16, 16, ns)
    for ns in (1, 2, 3, 4):
        run(16, 32, ns)
    run(32, 32, 1)
    run(32, 32, 3)
    run(16, 32, 3, dtype=torch.float16)
    run(16, 16, 3, dtype=torch.float16)
    print("DONE")
