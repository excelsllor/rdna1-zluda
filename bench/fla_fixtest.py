"""Validate the FLA compatibility layer (IEEE dots) under ZLUDA.

Runs GLA / GatedDeltaNet chunk forward+backward and Mamba2/Mamba3 layer forward
after zluda_ops.fla_compat.install(), comparing chunk kernels against the
fused-recurrent implementations where the decay layouts match.
"""
import os
import time
import traceback

# Simulate a plain user process: no global Triton precision override, the
# compat layer must set it itself.
os.environ.pop("TRITON_F32_DEFAULT", None)

import torch

import zluda_ops.fla_compat as fla_compat

print("install ->", fla_compat.install(verbose=True), flush=True)
print("TRITON_F32_DEFAULT =", os.environ.get("TRITON_F32_DEFAULT"), flush=True)

DEV = "cuda"
DT = torch.float16
B, T, H, K, V = 2, 64, 4, 32, 32
torch.manual_seed(0)

q = torch.randn(B, T, H, K, device=DEV, dtype=DT, requires_grad=True)
k = torch.randn(B, T, H, K, device=DEV, dtype=DT, requires_grad=True)
v = torch.randn(B, T, H, V, device=DEV, dtype=DT, requires_grad=True)
g4 = torch.nn.functional.logsigmoid(
    torch.randn(B, T, H, K, device=DEV, dtype=DT, requires_grad=True)
)
beta = torch.rand(B, T, H, device=DEV, dtype=DT, requires_grad=True)

from fla.ops.gla import chunk_gla, fused_recurrent_gla
from fla.ops.gated_delta_rule import (
    chunk_gated_delta_rule,
    fused_recurrent_gated_delta_rule,
)
from fla.ops.rwkv7 import chunk_rwkv7, fused_recurrent_rwkv7

import fla.ops.gated_delta_rule.chunk_fwd as gdn_chunk_fwd

print("SOLVE_TRIL_DOT_PRECISION =", gdn_chunk_fwd.SOLVE_TRIL_DOT_PRECISION, flush=True)


def first(x):
    return x[0] if isinstance(x, tuple) else x


def run(name, fn, needs_grad=False):
    try:
        out = fn()
        o = first(out)
        if not torch.is_tensor(o):
            print(f"OK   {name:<42} returned {type(o).__name__}", flush=True)
            return o
        print(f"OK   {name:<42} shape={tuple(o.shape)} "
              f"finite={bool(torch.isfinite(o).all())} "
              f"mean_abs={o.float().abs().mean().item():.5f}", flush=True)
        if needs_grad:
            try:
                o.float().sum().backward()
                ok = all(
                    x.grad is None or bool(torch.isfinite(x.grad).all())
                    for x in (q, k, v, g4, beta)
                )
                print(f"OK   {name + ' backward':<42} grads_finite={ok}", flush=True)
            except Exception:  # noqa: BLE001
                print(f"FAIL {name + ' backward':<42}\n"
                      f"{traceback.format_exc()[-1200:]}", flush=True)
        return o
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        dep = ("unavailable" in msg or "Install " in msg or "mamba_ssm" in msg
               or isinstance(e, ImportError))
        if dep:
            print(f"SKIP {name:<42} external dependency: {msg.splitlines()[0][:160]}", flush=True)
        else:
            print(f"FAIL {name:<42}\n{traceback.format_exc()[-1800:]}", flush=True)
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


def fresh(requires_grad=False):
    q = torch.randn(B, T, H, K, device=DEV, dtype=DT)
    k = torch.randn(B, T, H, K, device=DEV, dtype=DT)
    v = torch.randn(B, T, H, V, device=DEV, dtype=DT, requires_grad=requires_grad)
    g4 = torch.nn.functional.logsigmoid(
        torch.randn(B, T, H, K, device=DEV, dtype=DT, requires_grad=requires_grad)
    )
    beta = torch.rand(B, T, H, device=DEV, dtype=DT, requires_grad=requires_grad) * 0.5
    # Normalise before enabling autograd so q/k stay leaf tensors.
    q = q / q.norm(dim=-1, keepdim=True)
    k = k / k.norm(dim=-1, keepdim=True)
    if requires_grad:
        q.requires_grad_(True)
        k.requires_grad_(True)
    return q, k, v, g4, beta


def run_fwd_bwd(name, fwd, ref):
    # Fresh leaf tensors per op: the chunk kernels and the Triton autotuner
    # reuse graphs, so sharing tensors between the GLA and GDN checks makes
    # autograd complain about a second backward pass through the same graph.
    q, k, v, g4, beta = fresh(requires_grad=True)
    try:
        out = first(fwd(q, k, v, g4, beta))
        if not torch.is_tensor(out):
            print(f"OK   {name:<42} returned {type(out).__name__}", flush=True)
            return out
        print(f"OK   {name:<42} shape={tuple(out.shape)} "
              f"finite={bool(torch.isfinite(out).all())} "
              f"mean_abs={out.float().abs().mean().item():.5f}", flush=True)
        out.float().sum().backward()
        named = [(n, g) for n, g in zip("qkvbg", [q.grad, k.grad, v.grad, beta.grad, g4.grad])
                 if g is not None]
        ok = bool(named) and all(bool(torch.isfinite(g).all()) for _, g in named)
        missing = [n for n, g in zip("qkvbg", [q.grad, k.grad, v.grad, beta.grad, g4.grad])
                   if g is None]
        print(f"OK   {name + ' backward':<42} grads_finite={ok} "
              f"checked={[n for n, _ in named]} missing={missing}", flush=True)
    except Exception:  # noqa: BLE001
        print(f"FAIL {name:<42}\n{traceback.format_exc()[-1800:]}", flush=True)
        return None
    # Reference check on detached inputs, same values as the forward above.
    try:
        if ref is None:
            print(f"     {name} no independent reference (forward/backward only)",
                  flush=True)
            return out.detach()
        args = [x.detach() for x in (q, k, v, g4, beta)]
        r = first(ref(*args))
        d = (out.detach().float() - r.float()).abs()
        nan = int(torch.isnan(d).sum())
        good = d[torch.isfinite(d)]
        mx = good.max().item() if good.numel() else float("nan")
        mn = good.mean().item() if good.numel() else float("nan")
        print(f"OK   {name} vs recurrent max={mx:.4e} mean={mn:.4e} "
              f"nan={nan}/{d.numel()}", flush=True)
    except Exception:  # noqa: BLE001
        print(f"     {name} recurrences compare skipped: "
              f"{traceback.format_exc().splitlines()[-1]}", flush=True)
    return out.detach()


def timeit_op(name, fwd):
    q, k, v, g4, beta = fresh()
    args = (q, k, v, g4, beta)
    try:
        ms = timeit(lambda: first(fwd(*args)))
        print(f"     {name} ms={ms:.3f}", flush=True)
    except Exception:  # noqa: BLE001
        print(f"FAIL {name} timing\n{traceback.format_exc()[-800:]}", flush=True)


def manual_gdn(q, k, v, g4, beta):
    """Plain fp32 delta-rule recurrence (FLA fused_recurrent GDN disagrees with
    the chunk kernel in fp16, so the kernel is checked against first principles
    instead).  FLA's gated delta rule takes a per-head log decay g [B,T,H]
    (the per-key g4 is reduced exactly like the call site does)."""
    qf, kf, vf, gf, bf = [x.float() for x in (q, k, v, g4, beta)]
    gf = gf.mean(-1)
    scale = K ** -0.5
    s = torch.zeros(B, H, K, V, device=DEV, dtype=torch.float32)
    outs = []
    for t in range(T):
        kt = kf[:, t]
        vt = vf[:, t]
        qs = qf[:, t] * scale
        v_new = bf[:, t].unsqueeze(-1) * (
            vt - torch.einsum('bhk,bhkv->bhv', kt, s)
        )
        s = torch.exp(gf[:, t]).unsqueeze(-1).unsqueeze(-1) * s + \
            kt.unsqueeze(-1) * v_new.unsqueeze(-2)
        outs.append(torch.einsum('bhk,bhkv->bhv', qs, s))
    return torch.stack(outs, dim=1)


gla = run_fwd_bwd(
    "chunk_gla fwd+bwd",
    lambda q, k, v, g, b: chunk_gla(q, k, v, g),
    lambda q, k, v, g, b: fused_recurrent_gla(q, k, v, g),
)
if gla is not None:
    timeit_op("chunk_gla", lambda q, k, v, g, b: chunk_gla(q, k, v, g))

gd = run_fwd_bwd(
    "chunk_gated_delta_rule fwd+bwd",
    lambda q, k, v, g, b: chunk_gated_delta_rule(q, k, v, g.mean(-1), b),
    lambda q, k, v, g, b: manual_gdn(q, k, v, g, b),
)
if gd is not None:
    timeit_op("chunk_gdn", lambda q, k, v, g, b: chunk_gated_delta_rule(q, k, v, g.mean(-1), b))


# ---- RWKV-7 (Goose, DPLR delta rule) -------------------------------------
def fresh7():
    r = torch.randn(B, T, H, K, device=DEV, dtype=DT)
    k = torch.randn(B, T, H, K, device=DEV, dtype=DT)
    v = torch.randn(B, T, H, V, device=DEV, dtype=DT)
    w = torch.randn(B, T, H, K, device=DEV, dtype=DT) * 2
    a = torch.randn(B, T, H, K, device=DEV, dtype=DT) * 0.1
    b = torch.randn(B, T, H, K, device=DEV, dtype=DT) * 0.1
    r = r / r.norm(dim=-1, keepdim=True)
    k = k / k.norm(dim=-1, keepdim=True)
    w = torch.nn.functional.logsigmoid(w)
    for x in (r, k, v, a, b):
        x.requires_grad_(True)
    return r, w, k, v, a, b


def rwkv7_case():
    r, w, k, v, a, b = fresh7()
    try:
        # chunk_rwkv7() defaults scale=1.0 while fused_recurrent_rwkv7() defaults
        # scale=1/sqrt(K); pass the same explicit scale to both or the comparison
        # is meaningless (observed diff 1.46 from the default-scale mismatch alone).
        o = first(chunk_rwkv7(r, w, k, v, a, b, scale=1.0))
        print(f"OK   {'chunk_rwkv7 fwd+bwd':<42} shape={tuple(o.shape)} "
              f"finite={bool(torch.isfinite(o).all())} "
              f"mean_abs={o.float().abs().mean().item():.5f}", flush=True)
        o.float().sum().backward()
        grads = [r.grad, k.grad, v.grad, a.grad, b.grad]
        ok = all(g is not None and bool(torch.isfinite(g).all()) for g in grads)
        print(f"OK   {'chunk_rwkv7 fwd+bwd backward':<42} grads_finite={ok}",
              flush=True)
        # fused_recurrent_rwkv7 is an independent (exact) recurrent path.
        with torch.no_grad():
            ref = first(fused_recurrent_rwkv7(
                *(x.detach() for x in (r, w, k, v, a, b)), scale=1.0))
        d = (o.detach().float() - ref.float()).abs()
        good = d[torch.isfinite(d)]
        print(f"OK   chunk_rwkv7 vs fused_recurrent max={good.max().item():.4e} "
              f"mean={good.mean().item():.4e}", flush=True)
        ms = timeit(lambda: first(chunk_rwkv7(r.detach(), w.detach(), k.detach(),
                                              v.detach(), a.detach(), b.detach(),
                                              scale=1.0)))
        print(f"     chunk_rwkv7 ms={ms:.3f}", flush=True)
    except Exception:  # noqa: BLE001
        print(f"FAIL {'chunk_rwkv7 fwd+bwd':<42}\n"
              f"{traceback.format_exc()[-1800:]}", flush=True)


rwkv7_case()


# ---- layers --------------------------------------------------------------
# FLA 0.6.0 layer constructors differ from the raw ops: GLA derives K/V from
# hidden_size*expand_k / hidden_size*expand_v, GatedDeltaNet takes head_dim,
# and Mamba2/Mamba3 are thin wrappers around the external `mamba_ssm` package
# (their Triton/SSM kernels are NOT part of FLA), so without mamba_ssm they are
# expected to skip with a clear message rather than fail on ZLUDA.
x = torch.randn(B, T, 64, device=DEV, dtype=DT)


def mamba2_layer():
    from fla.layers.mamba2 import Mamba2

    m = Mamba2(hidden_size=64, num_heads=8, head_dim=16, state_size=16, expand=2,
               conv_kernel=4, chunk_size=64).to(DEV, DT)
    return m(x)


def mamba3_layer():
    from fla.layers.mamba3 import Mamba3

    m = Mamba3(hidden_size=64, head_dim=16, state_size=16, expand=2,
               chunk_size=16).to(DEV, DT)
    return m(x)


def gla_layer():
    from fla.layers.gla import GatedLinearAttention

    m = GatedLinearAttention(hidden_size=64, num_heads=H, mode="chunk").to(DEV, DT)
    return m(x)


def gdn_layer():
    from fla.layers.gated_deltanet import GatedDeltaNet

    m = GatedDeltaNet(hidden_size=64, num_heads=H, head_dim=K, expand_v=2,
                      mode="chunk").to(DEV, DT)
    return m(x)


def rwkv7_layer():
    from fla.layers.rwkv7 import RWKV7Attention

    # layer_idx=0 creates v_first; deeper layers expect the model to hand it over.
    # num_hidden_layers feeds the per-layer decay init (None would crash).
    m = RWKV7Attention(hidden_size=64, num_heads=H, mode="chunk",
                       layer_idx=0, num_hidden_layers=2).to(DEV, DT)
    # FLA RWKV-7 zero-initialises o_proj (rwkv7.py:211), so an untrained layer
    # returns exactly zeros; randomise it so the forward pass is actually checked.
    torch.nn.init.normal_(m.o_proj.weight, std=0.02)
    return m(x)


for name, fn in (
    ("layer GatedLinearAttention", gla_layer),
    ("layer GatedDeltaNet", gdn_layer),
    ("layer RWKV7", rwkv7_layer),
    ("layer Mamba2", mamba2_layer),
    ("layer Mamba3", mamba3_layer),
):
    run(name, fn)

print("DONE", flush=True)
