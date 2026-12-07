"""Find which autotune config of _chunk_scan_fwd_kernel is wrong on ZLUDA."""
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
BATCH, H, G, P, N, CH = 1, 4, 1, 16, 16, 64
T = CH * 2


def build():
    from mamba_ssm.ops.triton.ssd_chunk_scan import chunk_scan, chunk_scan_ref
    x = torch.randn(BATCH, T, H, P, device=DEV, dtype=torch.float32)
    B = torch.randn(BATCH, T, G, N, device=DEV, dtype=torch.float32)
    C = torch.randn(BATCH, T, G, N, device=DEV, dtype=torch.float32)
    dt = F.softplus(torch.randn(BATCH, H, 2, CH, device=DEV, dtype=torch.float32) * 0.1)
    A = -torch.rand(H, device=DEV, dtype=torch.float32) - 0.1
    dA = torch.cumsum(dt * A[None, :, None, None], dim=-1).contiguous()
    st = torch.randn(BATCH, 2, H, P, N, device=DEV, dtype=torch.float32)
    ref = chunk_scan_ref(B, C, x, dt, dA, st)
    return chunk_scan, B, C, x, dt, dA, st, ref


def main():
    import mamba_ssm.ops.triton.ssd_chunk_scan as mod
    autotuner = mod._chunk_scan_fwd_kernel
    cfgs = list(autotuner.configs)
    print("num configs:", len(cfgs))
    chunk_scan, B, C, x, dt, dA, st, ref = build()
    # baseline with full autotune
    y = chunk_scan(B, C, x, dt, dA, st)
    torch.cuda.synchronize()
    d = (y - ref).abs()
    print(f"autotune best: {autotuner.best_config} max={d.max().item():.3e}")
    for cfg in cfgs:
        try:
            autotuner.configs = [cfg]
            autotuner.cache.clear()
            y = chunk_scan(B, C, x, dt, dA, st)
            torch.cuda.synchronize()
            d = (y - ref).abs()
            print(f"{cfg.kwargs} warps={cfg.num_warps} stages={cfg.num_stages}: "
                  f"max={d.max().item():.3e} mean={d.mean().item():.3e}")
        except Exception as e:
            print(f"{cfg.kwargs}: EXC {type(e).__name__}: {e}")
            traceback.print_exc()
        finally:
            autotuner.configs = cfgs


if __name__ == "__main__":
    main()
    print("DONE")
