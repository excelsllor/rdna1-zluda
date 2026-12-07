"""Check Triton scan/cumsum semantics on ZLUDA (suspect for SSD/mamba kernels)."""
import torch
import triton
import triton.language as tl

DEV = "cuda"


@triton.jit
def _cumsum_kernel(X, Y, N: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    x = tl.load(X + pid * N + offs, mask=offs < N, other=0.0)
    y = tl.cumsum(x, axis=0)
    tl.store(Y + pid * N + offs, y, mask=offs < N)


@triton.jit
def _cumsum_rev_kernel(X, Y, N: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    x = tl.load(X + pid * N + offs, mask=offs < N, other=0.0)
    y = tl.cumsum(x, axis=0, reverse=True)
    tl.store(Y + pid * N + offs, y, mask=offs < N)


@triton.jit
def _cumsum2d_kernel(X, Y, N: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    x = tl.load(X + pid * BLOCK_M * N + offs_m[:, None] * N + offs_n[None, :])
    y = tl.cumsum(x, axis=1)
    tl.store(Y + pid * BLOCK_M * N + offs_m[:, None] * N + offs_n[None, :], y)


@triton.jit
def _sum_kernel(X, Y, N: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    x = tl.load(X + pid * N + offs, mask=offs < N, other=0.0)
    tl.store(Y + pid, tl.sum(x, axis=0))


def check(name, fn, ref):
    got = fn()
    torch.cuda.synchronize()
    d = (got.float() - ref.float()).abs()
    ok = bool(torch.isfinite(got).all().item())
    print(f"{name}: max={d.max().item():.4e} mean={d.mean().item():.4e} finite={ok} "
          f"shape={tuple(got.shape)}")
    if d.max().item() > 1e-3:
        print("  ref[0,:12] =", ref[0, :12].tolist())
        print("  got[0,:12] =", got[0, :12].tolist())


def run():
    torch.manual_seed(0)
    for N in (8, 32, 64, 128, 256, 1024):
        B = 8
        x = torch.randn(B, N, device=DEV, dtype=torch.float32)
        y = torch.empty_like(x)
        bn = triton.next_power_of_2(N)
        _cumsum_kernel[(B,)](x, y, N, bn)
        check(f"cumsum fwd N={N}", lambda: y.clone() if False else y, torch.cumsum(x, dim=1))
        # recompute because closure timing weird
        y = torch.empty_like(x)
        _cumsum_kernel[(B,)](x, y, N, bn)
        torch.cuda.synchronize()
        check(f"cumsum fwd N={N}", lambda: y, torch.cumsum(x, dim=1))
        yr = torch.empty_like(x)
        _cumsum_rev_kernel[(B,)](x, yr, N, bn)
        torch.cuda.synchronize()
        check(f"cumsum rev N={N}", lambda: yr, torch.cumsum(x.flip(1), dim=1).flip(1))
    # 2d cumsum axis=1 (rows of a chunk)
    M, N = 16, 64
    x2 = torch.randn(M, N, device=DEV, dtype=torch.float32)
    y2 = torch.empty_like(x2)
    _cumsum2d_kernel[(1,)](x2, y2, N, N, M)
    torch.cuda.synchronize()
    check(f"cumsum 2d axis=1 M={M} N={N}", lambda: y2, torch.cumsum(x2, dim=1))
    # tl.sum sanity
    xs = torch.randn(8, 64, device=DEV, dtype=torch.float32)
    ys = torch.empty(8, device=DEV, dtype=torch.float32)
    _sum_kernel[(8,)](xs, ys, 64, 64)
    torch.cuda.synchronize()
    d = (ys - xs.sum(1)).abs()
    print(f"tl.sum: max={d.max().item():.4e}")


if __name__ == "__main__":
    run()
    print("DONE")
