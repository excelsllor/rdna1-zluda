"""Check that FLA works through the auto-install path only.

Run under the ZLUDA launcher with
``ZLUDA_AUTO_OPS=1`` and a *fresh* Triton cache directory:

    $env:ZLUDA_AUTO_OPS = '1'
    $env:TRITON_CACHE_DIR = "$env:TEMP\fla_auto_cache"
    .\run-zluda.cmd venv\Scripts\python.exe bench\fla_autoinstall_check.py

Nothing here imports ``zluda_ops.fla_compat`` directly: the compat layer must be
installed by ``zluda_ops.auto`` (which the venv's ``zluda_auto.pth`` imports when
``ZLUDA_AUTO_OPS=1``), i.e. this reproduces what a normal training/serving
script sees.
"""
import sys

import torch

import fla  # imported before anything else from the FLA stack
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fla.utils import IS_TF32_SUPPORTED

DEV = "cuda"
DT = torch.float16
B, T, H, K, V = 2, 32, 4, 32, 32

torch.manual_seed(0)
q = torch.randn(B, T, H, K, device=DEV, dtype=DT)
k = torch.randn(B, T, H, K, device=DEV, dtype=DT)
v = torch.randn(B, T, H, V, device=DEV, dtype=DT)
g = torch.nn.functional.logsigmoid(torch.randn(B, T, H, device=DEV, dtype=DT))
beta = torch.rand(B, T, H, device=DEV, dtype=DT) * 0.5
q = q / q.norm(dim=-1, keepdim=True)
k = k / k.norm(dim=-1, keepdim=True)

ok = True
print(f"IS_TF32_SUPPORTED={IS_TF32_SUPPORTED}", flush=True)
if IS_TF32_SUPPORTED:
    ok = False
    print("FAIL: auto-install did not switch FLA to IEEE", flush=True)

try:
    o, _ = chunk_gated_delta_rule(q, k, v, g, beta, output_final_state=True)
    finite = bool(torch.isfinite(o).all())
    print(f"OK   chunk_gated_delta_rule shape={tuple(o.shape)} finite={finite}", flush=True)
    ok = ok and finite
except Exception as e:  # noqa: BLE001
    ok = False
    print(f"FAIL chunk_gated_delta_rule: {type(e).__name__}: {e}", flush=True)

print("AUTOINSTALL", "OK" if ok else "FAIL", flush=True)
sys.exit(0 if ok else 1)
