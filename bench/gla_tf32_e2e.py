"""End-to-end check that FLA's explicit tf32 dots now load and run under ZLUDA.

Before the tf32 `mma.m16n8k8` support, any FLA kernel that requested tf32
precision died at module load with `RuntimeError: Triton Error [CUDA]: error`
because ZLUDA's PTX parser dropped the instruction and produced an empty module.
This script requests the same kernel shape with a fresh Triton cache and no
fla_compat (which forces IEEE), so the tf32 mma path is actually emitted.
"""

import torch

torch.manual_seed(0)
from fla.ops.gla import chunk_gla

B, T, H, K = 2, 64, 4, 32
dtype = torch.float16
q = torch.randn(B, T, H, K, device="cuda", dtype=dtype)
k = torch.randn(B, T, H, K, device="cuda", dtype=dtype)
v = torch.randn(B, T, H, K, device="cuda", dtype=dtype)
g = torch.nn.functional.logsigmoid(torch.randn(B, T, H, K, device="cuda"))

out = chunk_gla(q, k, v, g)
o = out[0] if isinstance(out, tuple) else out
torch.cuda.synchronize()
print(f"chunk_gla tf32 path: finite={bool(o.isfinite().all())} "
      f"absmean={float(o.abs().mean()):.6f} shape={tuple(o.shape)}")

# Re-run to exercise a warm cache and make sure the compiled module is reusable.
o2 = chunk_gla(q, k, v, g)
o2 = o2[0] if isinstance(o2, tuple) else o2
torch.cuda.synchronize()
print(f"second call: finite={bool(o2.isfinite().all())}")
if not bool(o.isfinite().all()) or not bool(o2.isfinite().all()):
    raise SystemExit("non-finite output")
print("GLA TF32 E2E OK")
