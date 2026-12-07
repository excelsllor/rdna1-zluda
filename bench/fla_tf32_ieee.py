"""FLA chunk kernels with IEEE fp32 dots (TRITON_F32_DEFAULT=ieee).

Checks that GLA / GatedDeltaNet chunk forward+backward load and compute under
ZLUDA when Triton does not emit TF32 MMA, and compares against fused-recurrent
implementations when they accept the same decay layout.
"""
import os
import time
import traceback

import torch

DEV = "cuda"
DT = torch.float16
B, T, H, K, V = 2, 64, 4, 32, 32
torch.manual_seed(0)
print("TRITON_F32_DEFAULT =", os.environ.get("TRITON_F32_DEFAULT"), flush=True)

q = torch.randn(B, T, H, K, device=DEV, dtype=DT)
k = torch.randn(B, T, H, K, device=DEV, dtype=DT)
v = torch.randn(B, T, H, V, device=DEV, dtype=DT)
g4 = torch.nn.functional.logsigmoid(torch.randn(B, T, H, K, device=DEV, dtype=DT))
beta = torch.rand(B, T, H, device=DEV, dtype=DT)

from fla.ops.gla import chunk_gla, fused_recurrent_gla
from fla.ops.gated_delta_rule import (
    chunk_gated_delta_rule,
    fused_recurrent_gated_delta_rule,
)


def first(x):
    return x[0] if isinstance(x, tuple) else x


def run(name, fn):
    try:
        out = fn()
        print(f"OK   {name:<44} shape={tuple(out.shape)} "
              f"mean_abs={out.float().abs().mean().item():.5f} "
              f"finite={bool(torch.isfinite(out).all())}", flush=True)
        return out
    except Exception:  # noqa: BLE001
        print(f"FAIL {name:<44}", flush=True)
        print(traceback.format_exc()[-1800:], flush=True)
        return None


def timeit(fn, n=5):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return ts[len(ts) // 2]


def gradcheck(name, out, inputs):
    try:
        out.float().sum().backward()
        for i, x in enumerate(inputs):
            if x.grad is not None:
                x.grad = None
        print(f"OK   {name:<44} backward", flush=True)
    except Exception:  # noqa: BLE001
        print(f"FAIL {name:<44}\n{traceback.format_exc()[-1200:]}", flush=True)


# ---- GLA chunk -----------------------------------------------------------
gl = run("chunk_gla fwd (g=[B,T,H,K])", lambda: first(chunk_gla(q, k, v, g4)))
if gl is not None:
    print(f"     chunk_gla ms={timeit(lambda: first(chunk_gla(q, k, v, g4))):.3f}", flush=True)

# reference: fused recurrent accepts per-channel decay? try both layouts
for lbl, g in (("g4", g4), ("g_mean", g4.mean(-1))):
    try:
        ref = first(fused_recurrent_gla(q, k, v, g))
        if gl is not None:
            d = (gl.float() - ref.float()).abs()
            print(f"OK   chunk vs recurrent ({lbl}) max={d.max().item():.4e} "
                  f"mean={d.mean().item():.4e}", flush=True)
        break
    except Exception:  # noqa: BLE001
        print(f"     recurrent_gla with {lbl} failed: "
              f"{traceback.format_exc().strip().splitlines()[-1]}", flush=True)

# ---- GDN chunk -----------------------------------------------------------
gd = run("chunk_gated_delta_rule fwd", lambda: first(chunk_gated_delta_rule(q, k, v, g4.mean(-1), beta)))
if gd is not None:
    print(f"     chunk_gdn ms={timeit(lambda: first(chunk_gated_delta_rule(q, k, v, g4.mean(-1), beta))):.3f}", flush=True)

# ---- backward paths ------------------------------------------------------
for name, fn, ins in [
    ("chunk_gla bwd", lambda: first(chunk_gla(q, k, v, g4)), [q, k, v, g4]),
    ("chunk_gdn bwd", lambda: first(chunk_gated_delta_rule(q, k, v, g4.mean(-1), beta)),
     [q, k, v, g4, beta]),
]:
    out = run(name, fn)
    if out is not None:
        gradcheck(name, out, ins)

print("DONE", flush=True)
