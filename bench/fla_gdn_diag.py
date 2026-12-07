"""Diagnose FLA chunked GDN/delta-rule numerics on ZLUDA.

The chunk kernels now compile and load (TF32 MMA removed), but their output
disagreed with FLA's fused-recurrent reference.  This script checks both
flavours against a straightforward fp64 PyTorch recurrence on the same shape
(so the compiled kernels are reused from the Triton cache).

Delta-rule state update (matches FLA's fused_recurrent kernel):
    S <- exp(g) * S  +  k^T * v_new
    v_new = beta * (v - k S)
    o = (q * scale) S
"""
import torch

import zluda_ops.fla_compat as fla_compat

fla_compat.install()

DEV = "cuda"
DT = torch.float16
torch.manual_seed(0)

B, T, H, K, V = 2, 64, 4, 32, 32
scale = K ** -0.5

q = torch.randn(B, T, H, K, device=DEV, dtype=DT)
k = torch.randn(B, T, H, K, device=DEV, dtype=DT)
v = torch.randn(B, T, H, V, device=DEV, dtype=DT)
g = torch.nn.functional.logsigmoid(torch.randn(B, T, H, device=DEV, dtype=DT))
beta = torch.rand(B, T, H, device=DEV, dtype=DT) * 0.5

# Delta-rule updates are only contractive for normalised keys; with raw N(0,1)
# keys of norm sqrt(K) the state update (I - beta k k^T) explodes and fp16
# overflows in both FLA implementations (a test-harness bug, not a kernel bug).
q = q / q.norm(dim=-1, keepdim=True)
k = k / k.norm(dim=-1, keepdim=True)


def stats(name, x):
    x = x.float()
    print(f"{name:<30} finite={bool(torch.isfinite(x).all())} "
          f"nan={int(torch.isnan(x).sum())} inf={int(torch.isinf(x).sum())} "
          f"mean_abs={x.abs().mean().item():.6g} max_abs={x.abs().max().item():.6g}",
          flush=True)


def manual():
    # fp32: ZLUDA has no fp64 batched GEMM (cublasDgemmStridedBatched is
    # NOT_SUPPORTED), and the comparison tolerance is fp16-level anyway.
    qf, kf, vf, gf, bf = [x.float() for x in (q, k, v, g, beta)]
    S = torch.zeros(B, H, K, V, dtype=torch.float32, device=DEV)
    outs = []
    for t in range(T):
        kt = kf[:, t]                                   # [B,H,K]
        vt = vf[:, t]
        qt = qf[:, t] * scale
        v_new = bf[:, t].unsqueeze(-1) * (vt - torch.einsum('bhk,bhkv->bhv', kt, S))
        S = torch.exp(gf[:, t]).unsqueeze(-1).unsqueeze(-1) * S + \
            kt.unsqueeze(-1) * v_new.unsqueeze(-2)
        outs.append(torch.einsum('bhk,bhkv->bhv', qt, S))
    return torch.stack(outs, dim=1).float()


from fla.ops.gated_delta_rule import (
    chunk_gated_delta_rule,
    fused_recurrent_gated_delta_rule,
)
from fla.ops.delta_rule import chunk_delta_rule, fused_recurrent_delta_rule

ref = manual()
stats("manual fp32", ref)

gden = g  # [B,T,H] already
outs = {}
for name, fn, args in (
    ("gdn.chunk", chunk_gated_delta_rule, (q, k, v, gden, beta)),
    ("gdn.fused_recurrent", fused_recurrent_gated_delta_rule, (q, k, v, gden, beta)),
    ("delta.chunk", chunk_delta_rule, (q, k, v, beta)),
    ("delta.fused_recurrent", fused_recurrent_delta_rule, (q, k, v, beta)),
):
    try:
        out = fn(*args)
        out = out[0] if isinstance(out, tuple) else out
        outs[name] = out
        stats(name, out)
        d = (out.float() - ref).abs()
        print(f"     vs manual: max={d.max().item():.6g} mean={d.mean().item():.6g} "
              f"nan={int(torch.isnan(d).sum())}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"{name} FAILED: {type(e).__name__}: {str(e).splitlines()[0][:200]}",
              flush=True)

if "gdn.chunk" in outs and "gdn.fused_recurrent" in outs:
    d = (outs["gdn.chunk"].float() - outs["gdn.fused_recurrent"].float()).abs()
    print(f"gdn chunk vs recurrent: max={d.max().item():.6g} "
          f"mean={d.mean().item():.6g} nan={int(torch.isnan(d).sum())}", flush=True)
if "delta.chunk" in outs and "delta.fused_recurrent" in outs:
    d = (outs["delta.chunk"].float() - outs["delta.fused_recurrent"].float()).abs()
    print(f"delta chunk vs recurrent: max={d.max().item():.6g} "
          f"mean={d.mean().item():.6g} nan={int(torch.isnan(d).sum())}", flush=True)

print("DONE", flush=True)
