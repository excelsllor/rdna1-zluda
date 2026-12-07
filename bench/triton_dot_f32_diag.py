"""Minimal Triton fp32 tl.dot / exp / minimum checks on ZLUDA (chunk_scan suspects)."""
import os
import torch
import triton
import triton.language as tl

DEV = "cuda"
print("TRITON_F32_DEFAULT =", os.environ.get("TRITON_F32_DEFAULT"))


@triton.jit
def _dot_kernel(A, B, Out, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    pid = tl.program_id(0)
    a = tl.load(A + pid * M * K + tl.arange(0, M)[:, None] * K + tl.arange(0, K)[None, :])
    b = tl.load(B + pid * K * N + tl.arange(0, K)[:, None] * N + tl.arange(0, N)[None, :])
    acc = tl.dot(a, b)
    tl.store(Out + pid * M * N + tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :], acc)


@triton.jit
def _exp_kernel(X, Y, N: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, N)
    x = tl.load(X + pid * N + offs)
    tl.store(Y + pid * N + offs, tl.exp(x))


@triton.jit
def _scan_math_kernel(CB, X, DT, DAC, OUT, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    # replicate chunk_scan intra-chunk math for one (batch, chunk, head)
    pid = tl.program_id(0)
    offs_m = tl.arange(0, M)
    offs_n = tl.arange(0, N)
    offs_k = tl.arange(0, K)
    dA_cs_m = tl.load(DAC + pid * M + offs_m)
    dA_cs_k = tl.load(DAC + pid * M + offs_k)
    cb = tl.load(CB + pid * M * K + offs_m[:, None] * K + offs_k[None, :])
    decay = tl.exp(tl.minimum((dA_cs_m[:, None] - dA_cs_k[None, :]), 0.0))
    cb = cb * decay
    dt_k = tl.load(DT + pid * M + offs_k)
    cb = cb * dt_k[None, :]
    mask = offs_m[:, None] >= offs_k[None, :]
    cb = tl.where(mask, cb, 0.0)
    x = tl.load(X + pid * K * N + offs_k[:, None] * N + offs_n[None, :])
    acc = tl.dot(cb, x)
    tl.store(OUT + pid * M * N + offs_m[:, None] * N + offs_n[None, :], acc)


def cmp(name, got, ref):
    d = (got.float() - ref.float()).abs()
    print(f"{name}: max={d.max().item():.4e} mean={d.mean().item():.4e} ref_abs={ref.float().abs().mean().item():.4f}")
    if d.max().item() > 1e-3:
        print("  got[0,:6]", got[0, :6].tolist())
        print("  ref[0,:6]", ref[0, :6].tolist())


def main():
    torch.manual_seed(0)
    # 1. fp32 dot, various K (dstate=16 in mamba)
    for M, N, K in ((64, 16, 16), (64, 32, 16), (64, 16, 64), (32, 32, 32)):
        A = torch.randn(2, M, K, device=DEV, dtype=torch.float32)
        B = torch.randn(2, K, N, device=DEV, dtype=torch.float32)
        O = torch.empty(2, M, N, device=DEV, dtype=torch.float32)
        _dot_kernel[(2,)](A, B, O, M, N, K)
        torch.cuda.synchronize()
        cmp(f"tl.dot fp32 M{M} N{N} K{K}", O, A @ B)

    # 2. exp
    x = torch.linspace(-40, 5, 512, device=DEV, dtype=torch.float32).reshape(2, 256)
    y = torch.empty_like(x)
    _exp_kernel[(2,)](x, y, 256)
    torch.cuda.synchronize()
    cmp("tl.exp fp32", y, torch.exp(x))

    # 3. chunk_scan intra-chunk math
    B_, M, N, K = 4, 64, 16, 64
    CB = torch.randn(B_, M, K, device=DEV, dtype=torch.float32)
    X = torch.randn(B_, K, N, device=DEV, dtype=torch.float32)
    DT = torch.rand(B_, M, device=DEV, dtype=torch.float32) * 0.1
    DAC = torch.cumsum(torch.randn(B_, M, device=DEV, dtype=torch.float32) * 0.1, dim=1)
    OUT = torch.empty(B_, M, N, device=DEV, dtype=torch.float32)
    _scan_math_kernel[(B_,)](CB, X, DT, DAC, OUT, M, N, K)
    torch.cuda.synchronize()
    decay = torch.exp(torch.minimum(DAC[:, :, None] - DAC[:, None, :], torch.zeros((), device=DEV)))
    cb = CB * decay
    cb = cb * DT[:, None, :]
    mask = torch.tril(torch.ones(M, K, device=DEV, dtype=torch.bool))
    cb = torch.where(mask, cb, torch.zeros((), device=DEV))
    ref = cb @ X
    cmp("chunk_scan intra math", OUT, ref)


if __name__ == "__main__":
    main()
    print("DONE")
