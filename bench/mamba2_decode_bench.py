"""Robust Mamba2 decode-token latency (wall clock, one sync at the end)."""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "integrations"))

import torch

from fla.layers.mamba2 import Mamba2
from fla.models.utils import Cache

DEV = "cuda"
DT = torch.float16
torch.manual_seed(0)

layer = Mamba2(hidden_size=64, num_heads=8, head_dim=16, state_size=16,
               expand=2, conv_kernel=4, chunk_size=64, layer_idx=0).to(DEV, DT).eval()
B = 2
x = torch.randn(B, 64 + 128, 64, device=DEV, dtype=DT)


def fresh():
    past = Cache()
    with torch.no_grad():
        layer(x[:, :64], past_key_values=past, use_cache=True)
    return past


def bench(label, fn, iters=64, warmup=8):
    past = fresh()
    with torch.no_grad():
        for _ in range(warmup):
            fn(past)
    torch.cuda.synchronize()
    past = fresh()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(iters):
            fn(past)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    print(f"{label}: {dt*1000:.4f} ms/token ({1/dt:.1f} tok/s)")
    return dt


def step(past):
    return layer(x[:, 64:65], past_key_values=past, use_cache=True)


def step_no_gate(past):
    # same call; provenance: is the cost in the layer or in the cache bookkeeping?
    return step(past)


def pref(past):
    return layer(x[:1, :64], past_key_values=past, use_cache=True)


bench("decode step (wall)", step, iters=64)

# prefill timing for reference
with torch.no_grad():
    layer(x[:, :64], past_key_values=Cache(), use_cache=True)
torch.cuda.synchronize()
t0 = time.perf_counter()
with torch.no_grad():
    for _ in range(5):
        layer(x[:, :64], past_key_values=Cache(), use_cache=True)
torch.cuda.synchronize()
print(f"prefill T=64: {(time.perf_counter()-t0)/5*1000:.2f} ms")

# components
import fla.layers.mamba2 as m2
from mamba_ssm.ops.triton.selective_state_update import selective_state_update
state = torch.randn(B, 8, 16, 16, device=DEV, dtype=DT)
xs = torch.randn(B, 8, 16, device=DEV, dtype=DT)
dts = torch.randn(B, 8, 16, device=DEV, dtype=torch.float32)
A = torch.randn(8, 16, 16, device=DEV, dtype=torch.float32)
Bm = torch.randn(B, 1, 16, device=DEV, dtype=DT)
Cm = torch.randn(B, 1, 16, device=DEV, dtype=DT)
D = torch.randn(8, 16, device=DEV, dtype=DT)
dt_bias = torch.randn(8, 16, device=DEV, dtype=torch.float32)


def raw(fn, iters=200):
    with torch.no_grad():
        for _ in range(10):
            fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(iters):
            fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000


print(f"raw selective_state_update: {raw(lambda: selective_state_update(state, xs, dts, A, Bm, Cm, D, dt_bias=dt_bias, dt_softplus=True)):.4f} ms")
conv_state = torch.randn(B, 160, 3, device=DEV, dtype=DT)
xc = torch.randn(B, 160, device=DEV, dtype=DT)
w = torch.randn(160, 4, device=DEV, dtype=DT)
bias = torch.randn(160, device=DEV, dtype=DT)
print(f"raw causal_conv1d_update: {raw(lambda: layer.causal_conv1d_update(x=xc, cache=conv_state, weight=w, bias=bias, activation='silu')):.4f} ms")
print("DONE")
