"""Which autotune config of the mamba _bmm_chunk_fwd kernel is numerically wrong on ZLUDA?"""
import os
import sys

import torch
import triton
from einops import rearrange

DEV = "cuda"
torch.manual_seed(0)


def ref_cb(C, B, chunk):
    Cc = rearrange(C, "b (c l) g n -> b c l g n", l=chunk)
    Bc = rearrange(B, "b (c s) g n -> b c s g n", s=chunk)
    return torch.einsum("bclgn,bcsgn->bcgls", Cc, Bc)


def main():
    import mamba_ssm.ops.triton.ssd_bmm as mod
    at = mod._bmm_chunk_fwd_kernel
    cfgs = list(at.configs)
    print("num configs:", len(cfgs))
    for dtype in (torch.float32, torch.float16):
        for ngroups, dstate, chunk in ((1, 16, 64), (1, 32, 64), (2, 16, 64)):
            batch, seqlen = 2, 128
            C = torch.randn(batch, seqlen, ngroups, dstate, device=DEV, dtype=dtype)
            B = torch.randn(batch, seqlen, ngroups, dstate, device=DEV, dtype=dtype)
            ref = ref_cb(C.float(), B.float(), chunk)
            for cfg in cfgs:
                at.configs = [cfg]
                at.cache.clear()
                try:
                    out = mod._bmm_chunk_fwd(C, B, chunk)
                    torch.cuda.synchronize()
                    d = (out.float() - ref.float()).abs()
                    tag = "OK " if d.max().item() < 1e-2 else "BAD"
                    print(f"{str(dtype)[6:]:7s} G{ngroups} N{dstate} CH{chunk} {cfg.kwargs} "
                          f"w{cfg.num_warps} s{cfg.num_stages}: {tag} max={d.max().item():.3e}")
                except Exception as e:
                    print(f"{str(dtype)[6:]:7s} G{ngroups} N{dstate} CH{chunk} {cfg.kwargs}: EXC {type(e).__name__} {e}")
            at.configs = cfgs
            at.cache.clear()


if __name__ == "__main__":
    main()
    print("DONE")
