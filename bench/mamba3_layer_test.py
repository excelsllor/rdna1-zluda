"""Mamba3 layer end-to-end on ZLUDA: prefill fast path + cached decode step.

Reference for decode: full-sequence forward (no cache) vs token-by-token cached
forward. These must agree up to fp16/approximation tolerance if the step adapter
(ops/cute/mamba3/mamba3_step_fn.py) is correct.

Usage: python bench/mamba3_layer_test.py [T]
"""
import os
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "integrations"))

import torch

from fla.layers.mamba3 import Mamba3, is_fast_path_available
from fla.models.utils import Cache

DEV = "cuda"
DT = torch.float16
torch.manual_seed(0)


def make_layer(is_outproj_norm=False):
    return Mamba3(hidden_size=64, state_size=16, expand=2, head_dim=16,
                  chunk_size=64, layer_idx=0, is_outproj_norm=is_outproj_norm).to(DEV, DT).eval()


def fwd(layer, xx, cache=None):
    with torch.no_grad():
        out, _, past = layer(xx, past_key_values=cache, use_cache=cache is not None)
    return out, past


def check_layer(layer, tag, T=16):
    x = torch.randn(1, T, 64, device=DEV, dtype=DT)
    y_full, _ = fwd(layer, x)
    torch.cuda.synchronize()
    past = Cache()
    y_pref, past = fwd(layer, x[:, :4], past)
    outs = [y_pref]
    for i in range(4, T):
        yi, past = fwd(layer, x[:, i:i + 1], past)
        outs.append(yi)
    y_cached = torch.cat(outs, dim=1)
    torch.cuda.synchronize()
    d = (y_cached.float() - y_full.float()).abs()
    ref = y_full.float().abs().mean().item()
    print(f"[{tag}] full shape={tuple(y_full.shape)} finite={bool(torch.isfinite(y_full).all())} "
          f"absmean={ref:.4f}")
    print(f"[{tag}] cached vs full: max={d.max().item():.4e} mean={d.mean().item():.4e} "
          f"rel={d.mean().item()/max(ref,1e-9):.2e} finite={bool(torch.isfinite(y_cached).all())}")
    d_pref = (y_pref.float() - y_full[:, :4].float()).abs()
    print(f"[{tag}] prefill-4 vs full[:4]: max={d_pref.max().item():.4e}")
    return x


def timed(label, fn, iters=16, warmup=4):
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / iters * 1000
    return ms


def bench_layer(layer, tag, T=64):
    x = torch.randn(1, T + 1, 64, device=DEV, dtype=DT)
    xp = x[:, :T]
    with torch.no_grad():
        layer(xp[:, :4], past_key_values=Cache(), use_cache=True)
    ms_pref = timed(f"prefill T={T}", lambda: fwd(layer, xp)[0], iters=8)
    print(f"[{tag}] prefill T={T}: {ms_pref:.3f} ms ({T/ms_pref*1000:.0f} tok/s)")
    ms_pref4 = timed("prefill T=4", lambda: fwd(layer, xp[:, :4], Cache())[0], iters=8)
    print(f"[{tag}] prefill T=4: {ms_pref4:.3f} ms")

    # decode timing with an advancing private cache
    past = Cache()
    fwd(layer, xp, past)
    tok = x[:, T:T + 1]
    with torch.no_grad():
        for _ in range(4):
            layer(tok, past_key_values=past, use_cache=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(32):
            layer(tok, past_key_values=past, use_cache=True)
    torch.cuda.synchronize()
    ms_tok = (time.perf_counter() - t0) / 32 * 1000
    print(f"[{tag}] decode step: {ms_tok:.4f} ms/token ({1000/ms_tok:.1f} tok/s)")


def main():
    print("fast_path_available =", is_fast_path_available)
    layer = make_layer(False)
    print("num_heads =", layer.num_heads, "num_rope_angles =", layer.num_rope_angles,
          "d_in_proj =", layer.d_in_proj, "is_outproj_norm =", layer.is_outproj_norm)
    check_layer(layer, "siso T=16", T=16)
    check_layer(layer, "siso T=65", T=65)
    bench_layer(layer, "siso", T=64)

    layer_n = make_layer(True)
    check_layer(layer_n, "outproj_norm T=16", T=16)
    bench_layer(layer_n, "outproj_norm", T=64)
    print("DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
    print("END")
