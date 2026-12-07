"""Minimal repro with K-loop (as in mamba bmm): masked loads + pipelining."""
import torch
import triton
import triton.language as tl


@triton.jit
def dot_loop(a_ptr, b_ptr, o_ptr, M, N, K,
             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    om = tl.arange(0, BLOCK_M)
    on = tl.arange(0, BLOCK_N)
    ok = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + om[:, None] * K + ok[None, :]
    b_ptrs = b_ptr + ok[:, None] * N + on[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=(om[:, None] < M) & (ok[None, :] < K - k * BLOCK_K), other=0.0)
        b = tl.load(b_ptrs, mask=(ok[:, None] < K - k * BLOCK_K) & (on[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K * N
    tl.store(o_ptr + om[:, None] * N + on[None, :], acc,
             mask=(om[:, None] < M) & (on[None, :] < N))


@triton.jit
def dot_loop_transposed_b(a_ptr, bt_ptr, o_ptr, M, N, K,
                          BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """bt stored (N, K) row-major -> b[k, n] = bt[n, k]; same access pattern as mamba bmm."""
    om = tl.arange(0, BLOCK_M)
    on = tl.arange(0, BLOCK_N)
    ok = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + om[:, None] * K + ok[None, :]
    b_ptrs = bt_ptr + ok[:, None] * 1 + on[None, :] * K
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs + k * BLOCK_K, mask=(om[:, None] < M) & (ok[None, :] < K - k * BLOCK_K), other=0.0)
        b = tl.load(b_ptrs + k * BLOCK_K * K, mask=(ok[:, None] < K - k * BLOCK_K) & (on[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
    tl.store(o_ptr + om[:, None] * N + on[None, :], acc,
             mask=(om[:, None] < M) & (on[None, :] < N))


def run(transposed, K, BLOCK_K, ns, dtype=torch.float32, M=128, N=64, warps=4):
    torch.manual_seed(0)
    a = torch.randn(M, K, device="cuda", dtype=dtype)
    b = torch.randn(K, N, device="cuda", dtype=dtype)
    ref = a.float() @ b.float()
    out = torch.full((M, N), float("nan"), device="cuda", dtype=torch.float32)
    if transposed:
        bt = b.t().contiguous()
        dot_loop_transposed_b[(1,)](a, bt, out, M, N, K, BLOCK_M=M, BLOCK_N=N, BLOCK_K=BLOCK_K,
                                    num_warps=warps, num_stages=ns)
    else:
        dot_loop[(1,)](a, b, out, M, N, K, BLOCK_M=M, BLOCK_N=N, BLOCK_K=BLOCK_K,
                       num_warps=warps, num_stages=ns)
    torch.cuda.synchronize()
    d = (out - ref).abs()
    print(f"transposedB={transposed} K={K} BLOCK_K={BLOCK_K} stages={ns} warps={warps} {str(dtype)[6:]}: "
          f"max={d.max().item():.3e} nan={bool(torch.isnan(out).any().item())}")


if __name__ == "__main__":
    for ns in (1, 2, 3, 4):
        run(False, 16, 32, ns)
    for ns in (1, 2, 3, 4):
        run(True, 16, 32, ns)
    for ns in (1, 3):
        run(True, 16, 16, ns)
        run(True, 32, 32, ns)
    run(True, 16, 32, 3, dtype=torch.float16)
    print("DONE")
