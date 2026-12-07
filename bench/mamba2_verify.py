"""Verify the FLA Mamba2 fast path against the FLA naive torch fallback.

The integrats shim is already visible via venv\\zluda_ecosystem.pth, so to get
the naive path we flip ``fla.layers.mamba2.is_fast_path_available`` at runtime.
"""
import os
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "integrations"))

import torch

import fla.layers.mamba2 as m2mod
from fla.layers.mamba2 import Mamba2

DEV = "cuda"
DT = torch.float16
torch.manual_seed(0)


def make_layer():
    return Mamba2(hidden_size=64, num_heads=8, head_dim=16, state_size=16,
                  expand=2, conv_kernel=4, chunk_size=64, layer_idx=0).to(DEV, DT).eval()


def fwd(layer, x):
    with torch.no_grad():
        out, _, _ = layer(x)
    return out


def events_time(fn, iters=8, warmup=3):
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
    layer = make_layer()
    for T in (64, 512, 2048):
        x = torch.randn(1, T, 64, device=DEV, dtype=DT)
        m2mod.is_fast_path_available = True
        y_fast = fwd(layer, x)
        torch.cuda.synchronize()
        t_fast = events_time(lambda: fwd(layer, x), iters=8 if T <= 512 else 3)
        m2mod.is_fast_path_available = False
        y_naive = fwd(layer, x)
        torch.cuda.synchronize()
        t_naive = events_time(lambda: fwd(layer, x), iters=3 if T <= 512 else 1, warmup=1)
        m2mod.is_fast_path_available = True
        d = (y_fast.float() - y_naive.float()).abs()
        ref = y_naive.float().abs().mean().item()
        print(f"T={T}: fast={t_fast:.3f} ms ({T/t_fast*1000:.0f} tok/s)  "
              f"naive={t_naive:.2f} ms ({T/t_naive*1000:.1f} tok/s)  "
              f"speedup={t_naive/t_fast:.1f}x  err max={d.max().item():.4e} mean={d.mean().item():.4e} "
              f"rel={d.mean().item()/max(ref,1e-9):.2e}")
    print("DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
    print("END")
