"""Dump FLA GDN chunk kernels' PTX under a fresh Triton cache to find the next
unsupported instruction (with IEEE fp32 dots to rule out TF32 MMA)."""
import os
import pathlib
import traceback

import torch

print("TRITON_CACHE_DIR =", os.environ.get("TRITON_CACHE_DIR"), flush=True)
print("TRITON_F32_DEFAULT =", os.environ.get("TRITON_F32_DEFAULT"), flush=True)
torch.zeros(1, device="cuda")

from fla.ops.gated_delta_rule import chunk_gated_delta_rule

B, T, H, K, V = 2, 64, 4, 32, 32
dt = torch.float16
torch.manual_seed(0)
q = torch.randn(B, T, H, K, device="cuda", dtype=dt)
k = torch.randn(B, T, H, K, device="cuda", dtype=dt)
v = torch.randn(B, T, H, V, device="cuda", dtype=dt)
g = torch.nn.functional.logsigmoid(torch.randn(B, T, H, device="cuda", dtype=dt))
beta = torch.rand(B, T, H, device="cuda", dtype=dt)

try:
    out = chunk_gated_delta_rule(q, k, v, g, beta)
    o = out[0] if isinstance(out, tuple) else out
    print("OK chunk_gated_delta_rule", tuple(o.shape), flush=True)
except Exception:  # noqa: BLE001
    print("FAIL chunk_gated_delta_rule", flush=True)
    print(traceback.format_exc()[-2000:], flush=True)

cache = pathlib.Path(os.environ.get("TRITON_CACHE_DIR", "."))
files = sorted(cache.rglob("*.ptx")) if cache.exists() else []
print(f"PTX_FILES {len(files)}", flush=True)
for f in files:
    print(f"PTX {f}", flush=True)
print("DONE", flush=True)
