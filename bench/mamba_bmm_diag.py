"""Validate _bmm_chunk_fwd (CB construction used by chunk_scan) vs torch einsum."""
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "integrations"))

import torch
from einops import rearrange

DEV = "cuda"
torch.manual_seed(0)


def ref_cb(C, B, chunk):
    # C, B: (batch, seqlen, ngroups, dstate) -> (batch, nchunks, ngroups, chunk, chunk)
    Cc = rearrange(C, "b (c l) g n -> b c l g n", l=chunk)
    Bc = rearrange(B, "b (c s) g n -> b c s g n", s=chunk)
    return torch.einsum("bclgn,bcsgn->bcgls", Cc, Bc)


def run(tag, ngroups, dstate, chunk, seqlen=128, batch=2):
    from mamba_ssm.ops.triton.ssd_bmm import _bmm_chunk_fwd
    C = torch.randn(batch, seqlen, ngroups, dstate, device=DEV, dtype=torch.float32)
    B = torch.randn(batch, seqlen, ngroups, dstate, device=DEV, dtype=torch.float32)
    out = _bmm_chunk_fwd(C, B, chunk)
    torch.cuda.synchronize()
    ref = ref_cb(C, B, chunk)
    d = (out.float() - ref.float()).abs()
    print(f"{tag}: out={tuple(out.shape)} max={d.max().item():.4e} mean={d.mean().item():.4e} "
          f"ref_abs={ref.abs().mean().item():.4f} finite={bool(torch.isfinite(out).all().item())}")
    if d.max().item() > 1e-2:
        # locate worst chunk and show a few values
        idx = torch.unravel_index(torch.argmax(d), d.shape)
        print("  worst at", tuple(x.item() for x in idx), "got", out[idx].item(), "ref", ref[idx].item())
        print("  got[0,0,0,:2,:6]", out[0, 0, 0, :2, :6].tolist())
        print("  ref[0,0,0,:2,:6]", ref[0, 0, 0, :2, :6].tolist())


def main():
    run("bmm G2 N16 CH64", 2, 16, 64)
    run("bmm G1 N16 CH64", 1, 16, 64)
    run("bmm G1 N16 CH32", 1, 16, 32)
    run("bmm G2 N32 CH64", 2, 32, 64)
    run("bmm G1 N16 CH64 T256", 1, 16, 64, seqlen=256)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
    print("DONE")
