"""Isolate which term of _chunk_scan_fwd diverges on ZLUDA."""
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "integrations"))

import torch
import torch.nn.functional as F
from einops import rearrange

DEV = "cuda"
torch.manual_seed(0)


def err(name, a, b, topk=3):
    d = (a.float() - b.float()).abs()
    print(f"{name}: max={d.max().item():.4e} mean={d.mean().item():.4e} "
          f"ref_abs={b.float().abs().mean().item():.4f}")
    if d.max().item() > 1e-2:
        idx = torch.topk(d.flatten(), topk).indices
        for i in idx.tolist():
            multi = torch.unravel_index(torch.tensor(i), d.shape)
            print("   at", tuple(x.item() for x in multi),
                  "got", a[multi].item(), "ref", b[multi].item())


def run_case(tag, nheads, ngroups, headdim, dstate, nchunks, chunk, zero_x=False, zero_states=False,
             use_D=False, use_z=False, batch=1):
    from mamba_ssm.ops.triton.ssd_chunk_scan import chunk_scan, chunk_scan_ref
    T = nchunks * chunk
    x = torch.randn(batch, T, nheads, headdim, device=DEV, dtype=torch.float32)
    if zero_x:
        x = torch.zeros_like(x)
    B = torch.randn(batch, T, ngroups, dstate, device=DEV, dtype=torch.float32)
    C = torch.randn(batch, T, ngroups, dstate, device=DEV, dtype=torch.float32)
    dt = F.softplus(torch.randn(batch, chunk * nchunks, nheads, device=DEV, dtype=torch.float32) * 0.1)
    # reshape dt/dA to (b,h,c,l) like the pipeline
    dt = rearrange(dt, "b (c l) h -> b h c l", l=chunk).contiguous()
    A = -torch.rand(nheads, device=DEV, dtype=torch.float32) - 0.1
    dA = torch.cumsum(dt * A[None, :, None, None], dim=-1).contiguous()
    states = torch.randn(batch, nchunks, nheads, headdim, dstate, device=DEV, dtype=torch.float32)
    if zero_states:
        states = torch.zeros_like(states)
    D = torch.randn(nheads, headdim, device=DEV, dtype=torch.float32) if use_D else None
    z = torch.randn(batch, T, nheads, headdim, device=DEV, dtype=torch.float32) if use_z else None
    try:
        y = chunk_scan(B, C, x, dt, dA, states, D=D, z=z)
        yr = chunk_scan_ref(B, C, x, dt, dA, states, D=D, z=z)
        err(f"{tag}", y, yr)
    except Exception:
        print(f"{tag}: FAIL")
        traceback.print_exc()


def main():
    run_case("scan base H8 G2 P16 N16 c1 (states+intra)", 8, 2, 16, 16, 1, 64)
    run_case("scan intra only (zero states)", 8, 2, 16, 16, 1, 64, zero_states=True)
    run_case("scan prev-states only (zero x)", 8, 2, 16, 16, 1, 64, zero_x=True)
    run_case("scan H1 G1", 1, 1, 16, 16, 1, 64)
    run_case("scan H4 G1 P16 N16 c2", 4, 1, 16, 16, 2, 64)
    run_case("scan with D", 8, 2, 16, 16, 1, 64, use_D=True)
    run_case("scan with z", 8, 2, 16, 16, 1, 64, use_z=True)
    run_case("scan P8 N8 H4 G1", 4, 1, 8, 8, 1, 64)


if __name__ == "__main__":
    main()
    print("DONE")
