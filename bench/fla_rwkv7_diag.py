"""RWKV-7 focused diagnostics: chunk vs recurrent scale match, layer output stats."""
import os  # noqa: F401

import torch

DEV, DT = "cuda", torch.float16
B, T, H, K, V = 2, 64, 4, 32, 32
torch.manual_seed(0)

from zluda_ops import fla_compat

fla_compat.install(verbose=True)

from fla.ops.rwkv7 import chunk_rwkv7, fused_recurrent_rwkv7  # noqa: E402


def first(x):
    return x[0] if isinstance(x, tuple) else x


r = torch.randn(B, T, H, K, device=DEV, dtype=DT)
k = torch.randn(B, T, H, K, device=DEV, dtype=DT)
v = torch.randn(B, T, H, V, device=DEV, dtype=DT)
w = torch.nn.functional.logsigmoid(torch.randn(B, T, H, K, device=DEV, dtype=DT) * 2)
a = torch.randn(B, T, H, K, device=DEV, dtype=DT) * 0.1
b = torch.randn(B, T, H, K, device=DEV, dtype=DT) * 0.1
r = r / r.norm(dim=-1, keepdim=True)
k = k / k.norm(dim=-1, keepdim=True)

for scale in (1.0, 1.0 / K ** 0.5):
    o_chunk = first(chunk_rwkv7(r, w, k, v, a, b, scale=scale))
    o_rcr = first(fused_recurrent_rwkv7(r, w, k, v, a, b, scale=scale))
    d = (o_chunk.float() - o_rcr.float()).abs()
    print(f"scale={scale:.6f} chunk_mean={o_chunk.float().abs().mean():.6f} "
          f"rec_mean={o_rcr.float().abs().mean():.6f} "
          f"diff_max={d.max():.4e} diff_mean={d.mean():.4e}", flush=True)

# --- layer ---------------------------------------------------------------
from fla.layers.rwkv7 import RWKV7Attention  # noqa: E402

x = torch.randn(B, T, 64, device=DEV, dtype=DT)
m = RWKV7Attention(hidden_size=64, num_heads=H, mode="chunk",
                   layer_idx=0, num_hidden_layers=2).to(DEV, DT)
print("fuse_norm=", m.fuse_norm, "layer_idx=", m.layer_idx,
      "value_dim=", m.value_dim, "head_dim=", m.head_dim, flush=True)
out = m(x)
print("layer output type:", type(out).__name__, flush=True)
if isinstance(out, tuple):
    for i, t in enumerate(out):
        if torch.is_tensor(t):
            print(f"  out[{i}] shape={tuple(t.shape)} dtype={t.dtype} "
                  f"abs_mean={t.float().abs().mean():.6e} "
                  f"abs_max={t.float().abs().max():.6e} "
                  f"finite={bool(torch.isfinite(t).all())}", flush=True)
        else:
            print(f"  out[{i}] = {t}", flush=True)
else:
    print(f"  abs_mean={out.float().abs().mean():.6e} "
          f"abs_max={out.float().abs().max():.6e}", flush=True)
