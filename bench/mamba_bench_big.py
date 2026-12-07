"""Mamba2 fast-vs-naive + Mamba3 fast at a realistic width (hidden=512).

Fast path = pure-Triton mamba_ssm shim (integrations/mamba_ssm).
Naive path = FLA torch fallback, forced via fla.layers.mamba2.is_fast_path_available=False.
"""
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "integrations"))

import torch

import fla.layers.mamba2 as m2mod
from fla.layers.mamba2 import Mamba2
from fla.layers.mamba3 import Mamba3

DEV = "cuda"
DT = torch.float16
torch.manual_seed(0)


def make_m2():
    return Mamba2(hidden_size=512, num_heads=16, head_dim=64, state_size=16,
                  expand=2, conv_kernel=4, chunk_size=64, layer_idx=0).to(DEV, DT).eval()


def make_m3():
    return Mamba3(hidden_size=512, state_size=16, expand=2, head_dim=64,
                  chunk_size=64, layer_idx=0).to(DEV, DT).eval()


def fwd(layer, x):
    with torch.no_grad():
        out, _, _ = layer(x)
    return out


def events_time(fn, iters=5, warmup=2):
    with torch.no_grad():
        for _ in range(warmup):
            fn()
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
    ev0.record()
    with torch.no_grad():
        for _ in range(iters):
            fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / iters


def main():
    layer2 = make_m2()
    layer3 = make_m3()
    for T in (512, 2048):
        x = torch.randn(1, T, 512, device=DEV, dtype=DT)
        m2mod.is_fast_path_available = True
        y_fast = fwd(layer2, x)
        t_fast = events_time(lambda: fwd(layer2, x), iters=5 if T == 512 else 3)
        m2mod.is_fast_path_available = False
        y_naive = fwd(layer2, x)
        t_naive = events_time(lambda: fwd(layer2, x), iters=3 if T == 512 else 1, warmup=1)
        m2mod.is_fast_path_available = True
        d = (y_fast.float() - y_naive.float()).abs()
        ref = y_naive.float().abs().mean().item()
        print(f"mamba2 hidden=512 T={T}: fast={t_fast:.3f} ms ({T/t_fast*1000:.0f} tok/s) "
              f"naive={t_naive:.2f} ms ({T/t_naive*1000:.1f} tok/s) speedup={t_naive/t_fast:.2f}x "
              f"err max={d.max().item():.4e} rel={d.mean().item()/max(ref,1e-9):.2e}")
        try:
            y3 = fwd(layer3, x)
            t3 = events_time(lambda: fwd(layer3, x), iters=5 if T == 512 else 3)
            print(f"mamba3 hidden=512 T={T}: fast={t3:.3f} ms ({T/t3*1000:.0f} tok/s) "
                  f"finite={bool(torch.isfinite(y3).all())} absmean={y3.abs().mean().item():.4f}")
        except Exception as e:
            print(f"mamba3 hidden=512 T={T} FAIL: {type(e).__name__}: {e}")
    print("DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
    print("END")
