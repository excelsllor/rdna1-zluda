"""Diagnostics for the mamba_ssm Triton shim on ZLUDA: conv, chunk-scan, cache/decode."""
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "integrations"))

import torch
import torch.nn.functional as F

DEV = "cuda"


def diff(a, b, name=""):
    d = (a.float() - b.float()).abs()
    print(f"  {name}: max={d.max().item():.3e} mean={d.mean().item():.3e} "
          f"finite_a={bool(torch.isfinite(a).all().item())} finite_b={bool(torch.isfinite(b).all().item())}")


def test_conv():
    print("[conv] FLA Triton causal_conv1d vs torch F.conv1d")
    from fla.modules.causal_conv1d import causal_conv1d as fla_conv
    torch.manual_seed(0)
    B, T, D, W = 2, 128, 160, 4
    x = torch.randn(B, T, D, device=DEV, dtype=torch.float32)
    w = torch.randn(D, W, device=DEV, dtype=torch.float32) / (W ** 0.5)
    b = torch.randn(D, device=DEV, dtype=torch.float32)
    ref = F.conv1d(x.transpose(1, 2), w.unsqueeze(1), b, groups=D)[..., :T].transpose(1, 2)
    ref = ref * torch.sigmoid(ref)  # silu
    try:
        out = fla_conv(x, w, b, activation="silu")
        y = out[0] if isinstance(out, tuple) else out
        print("  shapes", tuple(y.shape), tuple(ref.shape))
        diff(y, ref, "fla_conv vs torch")
    except Exception:
        traceback.print_exc()


def test_chunk_scan():
    print("[chunk_scan] mamba_chunk_scan_combined vs ssd_chunk_scan_combined_ref (fp32)")
    from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined, ssd_chunk_scan_combined_ref
    torch.manual_seed(0)
    B, T, H, P, G, N = 2, 128, 8, 16, 2, 16
    x = torch.randn(B, T, H, P, device=DEV, dtype=torch.float32)
    dt = torch.randn(B, T, H, device=DEV, dtype=torch.float32) * 0.1
    A = -torch.rand(H, device=DEV, dtype=torch.float32)
    Bm = torch.randn(B, T, G, N, device=DEV, dtype=torch.float32)
    C = torch.randn(B, T, G, N, device=DEV, dtype=torch.float32)
    D = torch.randn(H, P, device=DEV, dtype=torch.float32)
    z = torch.randn(B, T, H, P, device=DEV, dtype=torch.float32)
    dt_bias = torch.randn(H, device=DEV, dtype=torch.float32)
    try:
        out = mamba_chunk_scan_combined(x, dt, A, Bm, C, 64, D=D, z=z, dt_bias=dt_bias,
                                        dt_softplus=True, return_final_states=True)
        if isinstance(out, tuple):
            y, st = out
            print("  fast returns tuple len", len(out), "state", tuple(st.shape) if st is not None else None)
        else:
            y, st = out, None
        ref = ssd_chunk_scan_combined_ref(x, dt, A, Bm, C, 64, D=D, z=z, dt_bias=dt_bias, dt_softplus=True)
        if isinstance(ref, tuple):
            yr = ref[0]
        else:
            yr = ref
        diff(y, yr, "chunk_scan vs ref")
        if st is not None:
            print("  final state finite:", bool(torch.isfinite(st).all().item()))
    except Exception:
        traceback.print_exc()


def test_layer_cache():
    print("[layer] Mamba2 fast forward use_cache=True vs False")
    from fla.layers.mamba2 import Mamba2
    torch.manual_seed(0)
    layer = Mamba2(hidden_size=64, num_heads=8, head_dim=16, state_size=16, expand=2,
                   conv_kernel=4, chunk_size=64, layer_idx=0).to(DEV, torch.float32).eval()
    x = torch.randn(2, 64, 64, device=DEV, dtype=torch.float32)
    with torch.no_grad():
        y0 = layer(x)[0]
        from fla.models.utils import Cache
        past = Cache()
        y1 = layer(x, past_key_values=past, use_cache=True)[0]
        print("  no-cache finite:", bool(torch.isfinite(y0).all().item()),
              " cache finite:", bool(torch.isfinite(y1).all().item()))
        diff(y1, y0, "cache vs no-cache")
        # inspect cache
        lst = getattr(past, "layers", None)
        print("  cache layers:", type(lst), len(lst) if lst is not None else None)
        if lst:
            for e in lst[:1]:
                print("  cache keys:", list(e.keys()) if isinstance(e, dict) else type(e))
    try:
        xb = torch.randn(2, 64, 64, device=DEV, dtype=torch.float32)
        past = Cache()
        with torch.no_grad():
            layer(xb, past_key_values=past, use_cache=True)
            st = past.layers[0] if past.layers else None
            print("  state after prefill keys:", list(st.keys()) if st else None)
    except Exception:
        traceback.print_exc()


def test_decode_kernel():
    print("[decode] selective_state_update vs reference loop")
    from mamba_ssm.ops.triton.selective_state_update import selective_state_update
    torch.manual_seed(0)
    B, dim, dstate, ngroups = 2, 64, 16, 1
    nheads = dim // 16
    state = torch.randn(B, nheads, 16, dstate, device=DEV, dtype=torch.float32)
    x = torch.randn(B, nheads, 16, device=DEV, dtype=torch.float32)
    dt = torch.rand(B, nheads, device=DEV, dtype=torch.float32) * 0.05
    A = -torch.rand(nheads, device=DEV, dtype=torch.float32) - 0.1
    Bm = torch.randn(B, ngroups, dstate, device=DEV, dtype=torch.float32)
    C = torch.randn(B, ngroups, dstate, device=DEV, dtype=torch.float32)
    D = torch.randn(nheads, 16, device=DEV, dtype=torch.float32)
    dt_bias = torch.randn(nheads, device=DEV, dtype=torch.float32) * 0.1
    try:
        out, new_state = selective_state_update(state.clone(), x, dt, A, Bm, C, D=D,
                                                dt_bias=dt_bias, dt_softplus=True)
        # reference: state = exp(dA) * state + dt * B*x ; y = sum_d state*C + D*x
        dtp = F.softplus(dt + dt_bias)
        dA = dtp * A
        state_ref = state.clone()
        for h in range(nheads):
            g = h * (ngroups // nheads) if False else (h % ngroups)
            b = Bm[:, g, :]
            c = C[:, g, :]
            state_ref[:, h] = torch.exp(dA[:, h])[:, None, None] * state_ref[:, h] + \
                dtp[:, h][:, None, None] * (b[:, :, None] * x[:, h, :, None]).permute(0, 2, 1)
        # note: state layout (B, nheads, headdim, dstate) and update uses x (headdim) outer B
        ref = torch.einsum("bhp,bhpd->bhd", x, state_ref) + D * x
        err = (out.float() - ref.float()).abs()
        print("  out shape", tuple(out.shape), "max", err.max().item(), "mean", err.mean().item(),
              "finite", bool(torch.isfinite(out).all().item()), bool(torch.isfinite(new_state).all().item()))
        se = (new_state.float() - state_ref.float()).abs()
        print("  state max", se.max().item(), "mean", se.mean().item())
    except Exception:
        traceback.print_exc()


if __name__ == "__main__":
    test_conv()
    test_chunk_scan()
    test_layer_cache()
    test_decode_kernel()
    print("DONE")
