"""CUDA-graph capture/replay test for the gdn2 training step (F:\\ai project layer).

The gdn2 attention layer (fla chunk_gdn2 + optional fused pack kernels) runs many
small kernels per step, which is exactly the launch-bound regime where a graph
can pay off. This script:

  1. builds the layer from F:\\ai project\\scripts\\attn_impls.py,
  2. runs an eager forward+backward step (warm-up + timing),
  3. captures the same step into torch.cuda.CUDAGraph,
  4. replays it, checks output/loss/grad parity against eager,
  5. reports eager vs graph ms/step for GDN2_FUSED=0 and 1.

Run under run-zluda.cmd with a fresh TRITON_CACHE_DIR.
"""

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, r"F:\ai project\scripts")

LAYER_D, LAYER_H = 168, 3
HEAD_DIM = LAYER_D // LAYER_H  # 56


def build(mode: str, seed: int = 0):
    os.environ["GDN2_FUSED"] = mode
    from attn_impls import make_attn

    torch.manual_seed(seed)
    return make_attn("gdn2", LAYER_D, LAYER_H).to("cuda").train()


def make_inputs(batch: int, seq: int, seed: int = 0, dtype=torch.float16):
    torch.manual_seed(seed)
    q = (torch.randn(batch, seq, LAYER_H, HEAD_DIM, device="cuda") * 0.5).to(dtype)
    k = (torch.randn(batch, seq, LAYER_H, HEAD_DIM, device="cuda") * 0.5).to(dtype)
    v = (torch.randn(batch, seq, LAYER_H, HEAD_DIM, device="cuda") * 0.5).to(dtype)
    return q, k, v


def fwd_bwd(model, q, k, v, autocast=True):
    ctx = torch.autocast("cuda", dtype=torch.float16) if autocast else torch.no_grad()
    if autocast:
        with ctx:
            out = model(q, k, v)
        loss = out.float().pow(2).mean()
    else:  # pragma: no cover - kept for symmetry
        out = model(q, k, v)
        loss = out.float().pow(2).mean()
    loss.backward()
    return out, loss


def timed(fn, iters: int, warmup: int = 3) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def run_mode(mode: str, batch: int, seq: int, iters: int, no_graph: bool) -> dict:
    print(f"\n=== GDN2_FUSED={mode} batch={batch} seq={seq} ===", flush=True)
    model = build(mode)
    q, k, v = make_inputs(batch, seq)

    # Eager reference (also warms up kernels/autotuner and the allocator).
    def eager_step():
        model.zero_grad(set_to_none=True)
        fwd_bwd(model, q, k, v)

    out_e, loss_e = None, None
    model.zero_grad(set_to_none=True)
    out_e, loss_e = fwd_bwd(model, q, k, v)
    torch.cuda.synchronize()
    ref_grads = {n: p.grad.detach().clone() for n, p in model.named_parameters()
                 if p.grad is not None}
    t_eager = timed(eager_step, iters)

    res = {"mode": mode, "eager_ms": round(t_eager, 3), "capture": "skipped" if no_graph else "tried"}
    print(f"eager: {t_eager:.3f} ms/step, out absmean={out_e.float().abs().mean().item():.6f}", flush=True)
    if no_graph:
        return res

    graph = torch.cuda.CUDAGraph()
    try:
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            with torch.autocast("cuda", dtype=torch.float16):
                out_g = model(q, k, v)
            loss_g = out_g.float().pow(2).mean()
            loss_g.backward()
        graph.replay()
        torch.cuda.synchronize()
        out_g2 = out_g.clone()
        loss_g2 = loss_g.clone()
        grads_g = {n: p.grad.detach().clone() for n, p in model.named_parameters()
                   if p.grad is not None}
        out_diff = (out_g2.float() - out_e.float()).abs().max().item()
        loss_diff = abs(loss_g2.item() - loss_e.item())
        grad_names = sorted(set(ref_grads) & set(grads_g))
        grad_diff = max(((ref_grads[n] - grads_g[n]).abs().max().item()) for n in grad_names) if grad_names else 0.0
        res.update({
            "capture": "ok",
            "out_maxdiff": out_diff,
            "loss_base": loss_e.item(),
            "loss_graph": loss_g2.item(),
            "loss_absdiff": loss_diff,
            "grad_maxdiff": grad_diff,
            "grads_compared": len(grad_names),
        })
        print(f"capture OK: out maxdiff={out_diff:.3e} loss base/graph={loss_e.item():.6f}/{loss_g2.item():.6f} "
              f"grad maxdiff={grad_diff:.3e} ({len(grad_names)} grads)", flush=True)

        def replay():
            graph.replay()

        t_graph = timed(replay, iters)
        res["graph_ms"] = round(t_graph, 3)
        res["speedup"] = round(t_eager / t_graph, 3) if t_graph > 0 else 0.0
        print(f"graph: {t_graph:.3f} ms/step speedup={res['speedup']:.3f}x", flush=True)
    except Exception as exc:  # noqa: BLE001
        res["capture"] = f"failed: {type(exc).__name__}: {exc}"
        print(f"capture FAILED: {type(exc).__name__}: {exc}", flush=True)
    return res


def main() -> int:
    global HEAD_DIM
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="0,1")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    print(f"torch {torch.__version__} cuda={torch.version.cuda} "
          f"graph_supported={torch.cuda.is_available()}", flush=True)
    results = []
    for mode in args.modes.split(","):
        results.append(run_mode(mode.strip(), args.batch, args.seq, args.iters, args.no_graph))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)
    ok = all(r.get("capture") in ("ok", "skipped") for r in results)
    print("\nGDN2 GRAPH " + ("OK" if ok else "FAIL"), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
