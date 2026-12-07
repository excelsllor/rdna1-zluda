"""Stage-by-stage SSD shim validation vs upstream torch references."""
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
B, T, H, P, G, N = 2, 128, 8, 16, 2, 16
CH = 64
NC = T // CH


def err(name, a, b):
    d = (a.float() - b.float()).abs()
    print(f"{name}: max={d.max().item():.4e} mean={d.mean().item():.4e} "
          f"|a|={a.float().abs().mean().item():.4f} finite={bool(torch.isfinite(a).all().item())}")


def main():
    from mamba_ssm.ops.triton.ssd_chunk_state import _chunk_cumsum_fwd, chunk_state, _chunk_state_fwd
    from mamba_ssm.ops.triton.ssd_state_passing import state_passing
    from mamba_ssm.ops.triton.ssd_chunk_scan import chunk_scan

    x = torch.randn(B, T, H, P, device=DEV, dtype=torch.float32)
    dt = torch.randn(B, T, H, device=DEV, dtype=torch.float32) * 0.1
    A = -torch.rand(H, device=DEV, dtype=torch.float32)
    dt_bias = torch.randn(H, device=DEV, dtype=torch.float32) * 0.1
    Bm = torch.randn(B, T, G, N, device=DEV, dtype=torch.float32)
    C = torch.randn(B, T, G, N, device=DEV, dtype=torch.float32)
    D = torch.randn(H, P, device=DEV, dtype=torch.float32)
    z = torch.randn(B, T, H, P, device=DEV, dtype=torch.float32)

    # 1. chunk cumsum
    dA_cumsum, dt_fast = _chunk_cumsum_fwd(dt, A, CH, dt_bias=dt_bias, dt_softplus=True)
    dtr = rearrange(dt, "b (c l) h -> b h c l", l=CH).float() + dt_bias[None, :, None, None]
    dtr = F.softplus(dtr)
    dAr = torch.cumsum(dtr * A[None, :, None, None], dim=-1)
    err("chunk_cumsum dA", dA_cumsum, dAr)
    err("chunk_cumsum dt", dt_fast, dtr)

    # 2. chunk state
    st_fast = chunk_state(Bm, x, dt_fast, dA_cumsum, states_in_fp32=True)
    from mamba_ssm.ops.triton.ssd_chunk_state import chunk_state_ref
    st_ref = chunk_state_ref(Bm, x, dt_fast, dA_cumsum)
    err("chunk_state", st_fast, st_ref)

    # 3. state passing
    stp_fast, fin_fast = state_passing(rearrange(st_fast, "... p n -> ... (p n)"),
                                       dA_cumsum[:, :, :, -1])
    from mamba_ssm.ops.triton.ssd_state_passing import state_passing_ref
    stp_ref, fin_ref = state_passing_ref(rearrange(st_ref, "... p n -> ... (p n)"),
                                         dA_cumsum[:, :, :, -1])
    err("state_passing", stp_fast, stp_ref)
    err("state_passing final", fin_fast, fin_ref)
    stp = rearrange(stp_fast, "... (p n) -> ... p n", p=P)

    # 4. chunk scan
    out_fast = chunk_scan(Bm, C, x, dt_fast, dA_cumsum, stp, D=D, z=z)
    from mamba_ssm.ops.triton.ssd_chunk_scan import chunk_scan_ref
    out_ref = chunk_scan_ref(Bm, C, x, dt_fast, dA_cumsum, stp, D=D, z=z)
    err("chunk_scan", out_fast, out_ref)

    # 5. combined vs combined_ref with the same fast intermediates
    from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined, ssd_chunk_scan_combined_ref
    y = mamba_chunk_scan_combined(x, dt, A, Bm, C, CH, D=D, z=z, dt_bias=dt_bias,
                                  dt_softplus=True, return_final_states=True)
    yr = ssd_chunk_scan_combined_ref(x, dt, A, Bm, C, CH, D=D, z=z, dt_bias=dt_bias, dt_softplus=True)
    err("combined", y[0] if isinstance(y, tuple) else y, yr[0] if isinstance(yr, tuple) else yr)

    # 6. per-stage: which stage breaks with seq_idx=None? compare chunk_scan against
    # reference computed from the FAST prev_states (isolates chunk_scan)
    out_ref2 = chunk_scan_ref(Bm, C, x, dt_fast, dA_cumsum, stp, D=D, z=z)
    err("chunk_scan(fast states ref scan)", out_fast, out_ref2)


if __name__ == "__main__":
    main()
    print("DONE")
