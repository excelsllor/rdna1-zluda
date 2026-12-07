"""Probe FLA Triton kernels under ZLUDA: GLA, DeltaNet, GDN, RWKV6, GSA, Mamba.

The compat layer (``zluda_ops.fla_compat``) switches FLA away from TF32 dots,
because ZLUDA's PTX parser has no ``mma.*.tf32`` support and RDNA1 has no tensor
cores.  Every case is run in the same process; failures print the Triton/JIT
exception tail so the unsupported instruction is visible.

Layers for Mamba2/Mamba3 are pure FLA wrappers around the external `mamba_ssm`
package (its Triton/CUTLASS kernels are *not* shipped by FLA), so without
`mamba_ssm` they are expected to report an external-dependency skip.
"""
import sys
import time
import traceback

import torch

import zluda_ops.fla_compat as fla_compat

fla_compat.install(verbose=True)

DEV = "cuda"
DT = torch.float16
B, T, H, K, V = 2, 64, 4, 32, 32
torch.manual_seed(0)

RESULTS = []


def case(name, fn, dep_ok=False):
    t0 = time.perf_counter()
    is_dep = False
    try:
        out = fn()
        if isinstance(out, tuple):
            info = tuple(x.shape if torch.is_tensor(x) else x for x in out[:2])
        elif torch.is_tensor(out):
            info = tuple(out.shape)
        else:
            info = repr(out)
        ok = True
        print(f"OK   {name:<38} {info}", flush=True)
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        is_dep = any(s in msg for s in (
            "mamba_ssm", "TileLang", "unavailable", "Install ",
            "causal_conv1d",
        )) or isinstance(e, (ImportError, ModuleNotFoundError))
        ok = False
        if is_dep:
            print(f"SKIP {name:<38} external dependency: {msg.splitlines()[0][:150]}",
                  flush=True)
        else:
            print(f"FAIL {name:<38}\n{traceback.format_exc()[-1600:]}", flush=True)
    RESULTS.append((name, None if is_dep else ok))
    return ok


def first(x):
    return x[0] if isinstance(x, tuple) else x


def bench(name, fn, n=3):
    try:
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
        print(f"     {name} ms={ts[len(ts) // 2]:.3f}", flush=True)
    except Exception:  # noqa: BLE001
        pass


# ---------------- raw ops ---------------------------------------------------
from fla.ops.gla import chunk_gla, fused_recurrent_gla
from fla.ops.gated_delta_rule import (
    chunk_gated_delta_rule,
    fused_recurrent_gated_delta_rule,
)
from fla.ops.delta_rule import chunk_delta_rule, fused_recurrent_delta_rule
from fla.ops.rwkv6 import chunk_rwkv6, fused_recurrent_rwkv6
from fla.ops.rwkv7 import chunk_rwkv7, fused_recurrent_rwkv7

q = torch.randn(B, T, H, K, device=DEV, dtype=DT)
k = torch.randn(B, T, H, K, device=DEV, dtype=DT)
v = torch.randn(B, T, H, V, device=DEV, dtype=DT)
g = torch.randn(B, T, H, device=DEV, dtype=DT)
g4 = torch.nn.functional.logsigmoid(torch.randn(B, T, H, K, device=DEV, dtype=DT))
beta = torch.rand(B, T, H, device=DEV, dtype=DT) * 0.5
# Delta-rule state updates are only contractive for normalised keys; raw N(0,1)
# keys (norm sqrt(K)) overflow in fp16 in every implementation.
q = q / q.norm(dim=-1, keepdim=True)
k = k / k.norm(dim=-1, keepdim=True)

case("gla.chunk_gla", lambda: chunk_gla(q, k, v, g4))
case("gla.fused_recurrent_gla", lambda: fused_recurrent_gla(q, k, v, g4))
case("gdn.chunk_gated_delta_rule",
     lambda: chunk_gated_delta_rule(q, k, v, g, beta))
case("gdn.fused_recurrent_gdr",
     lambda: fused_recurrent_gated_delta_rule(q, k, v, g, beta))
case("delta_rule.chunk_delta_rule", lambda: chunk_delta_rule(q, k, v, beta))
case("delta_rule.fused_recurrent_delta_rule",
     lambda: fused_recurrent_delta_rule(q, k, v, beta))

# RWKV6: r, k, v plus per-key log-decay w and per-head bonus u.
w = torch.nn.functional.logsigmoid(torch.randn(B, T, H, K, device=DEV, dtype=DT))
u = torch.zeros(H, K, device=DEV, dtype=DT)
case("rwkv6.chunk_rwkv6", lambda: chunk_rwkv6(q, k, v, w, u))
case("rwkv6.fused_recurrent_rwkv6", lambda: fused_recurrent_rwkv6(q, k, v, w, u))

# RWKV-7 (Goose): DPLR delta rule -- per-key log decay w [B,T,H,K],
# low-rank correction vectors a, b [B,T,H,K].
w7 = torch.nn.functional.logsigmoid(torch.randn(B, T, H, K, device=DEV, dtype=DT) * 2)
a7 = torch.randn(B, T, H, K, device=DEV, dtype=DT) * 0.1
b7 = torch.randn(B, T, H, K, device=DEV, dtype=DT) * 0.1
r7 = q
case("rwkv7.chunk_rwkv7", lambda: chunk_rwkv7(r7, w7, k, v, a7, b7))
case("rwkv7.fused_recurrent_rwkv7",
     lambda: fused_recurrent_rwkv7(r7, w7, k, v, a7, b7))

# ---------------- layers ----------------------------------------------------
x = torch.randn(B, T, 64, device=DEV, dtype=DT)


def layer_gla():
    from fla.layers.gla import GatedLinearAttention

    m = GatedLinearAttention(hidden_size=64, num_heads=H, mode="chunk").to(DEV, DT)
    return first(m(x))


def layer_gdn():
    from fla.layers.gated_deltanet import GatedDeltaNet

    m = GatedDeltaNet(hidden_size=64, num_heads=H, head_dim=K, expand_v=2,
                      mode="chunk").to(DEV, DT)
    return first(m(x))


def layer_delta_net():
    from fla.layers.delta_net import DeltaNet

    m = DeltaNet(hidden_size=64, num_heads=H, expand_k=1.0, expand_v=1.0,
                 mode="chunk").to(DEV, DT)
    return first(m(x))


def layer_rwkv6():
    from fla.layers.rwkv6 import RWKV6Attention

    m = RWKV6Attention(hidden_size=64, num_heads=H, mode="chunk").to(DEV, DT)
    return first(m(x))


def layer_rwkv7():
    from fla.layers.rwkv7 import RWKV7Attention

    # layer_idx=0 is the layer that *creates* v_first; deeper layers expect the
    # model to pass v_first explicitly, so a standalone layer needs idx 0.
    # num_hidden_layers is used for per-layer decay initialisation, so it too
    # must be a real number (None crashes in _initialize_weights).
    m = RWKV7Attention(hidden_size=64, num_heads=H, mode="chunk",
                       layer_idx=0, num_hidden_layers=2).to(DEV, DT)
    # FLA zero-initialises o_proj, so an untrained layer returns exact zeros;
    # randomise it so this case actually exercises the kernels.
    torch.nn.init.normal_(m.o_proj.weight, std=0.02)
    return first(m(x))


def layer_mamba2():
    from fla.layers.mamba2 import Mamba2

    m = Mamba2(hidden_size=64, num_heads=8, head_dim=16, state_size=16, expand=2,
               conv_kernel=4, chunk_size=64).to(DEV, DT)
    return first(m(x))


def layer_mamba3():
    from fla.layers.mamba3 import Mamba3

    m = Mamba3(hidden_size=64, head_dim=16, state_size=16, expand=2,
               chunk_size=16).to(DEV, DT)
    return first(m(x))


case("layer.GatedLinearAttention", layer_gla)
case("layer.GatedDeltaNet", layer_gdn)
case("layer.DeltaNet", layer_delta_net)
case("layer.RWKV6", layer_rwkv6)
case("layer.RWKV7", layer_rwkv7)
case("layer.Mamba2", layer_mamba2)
case("layer.Mamba3", layer_mamba3)

bench("gla.chunk_gla", lambda: chunk_gla(q, k, v, g4))
bench("delta_rule.chunk_delta_rule", lambda: chunk_delta_rule(q, k, v, beta))

ok = sum(1 for _, v in RESULTS if v)
skips = [n for n, v in RESULTS if v is None]
hard = [n for n, v in RESULTS if v is False]
print(f"SUMMARY {ok}/{len(RESULTS)} cases imported+ran; "
      f"external-dependency skips={skips}; failures={hard}", flush=True)
sys.exit(0 if not hard else 1)
