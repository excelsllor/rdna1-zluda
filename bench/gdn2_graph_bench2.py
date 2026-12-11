"""CUDA-graph capture/replay for the gdn2 training step, following the
known-good PyTorch recipe (warm-up + capture on a side stream).

For each GDN2_FUSED mode:
  1. build the gdn2 layer and static inputs,
  2. warm-up 3 steps on a side stream,
  3. capture the step (zero_grad + autocast forward + backward [+ SGD step])
     into torch.cuda.CUDAGraph on that stream,
  4. replay and compare loss/output/grads with eager,
  5. time eager vs replay and report ms/step.

A capture crash kills the process (0xC0000005 inside hipStreamEndCapture), so
run one mode per process: --mode 0|1
"""

import argparse
import json
import sys
import time

import torch

sys.path.insert(0, r"F:\ai project\scripts")
sys.path.insert(0, r"G:\zluda\bench")

LAYER_D, LAYER_H = 168, 3
HEAD_DIM = LAYER_D // LAYER_H


def build(mode, seed=0):
    import os

    os.environ["GDN2_FUSED"] = mode
    from attn_impls import make_attn

    torch.manual_seed(seed)
    return make_attn("gdn2", LAYER_D, LAYER_H).to("cuda").train()


def inputs(batch=2, seq=256):
    torch.manual_seed(0)
    q = (torch.randn(batch, seq, LAYER_H, HEAD_DIM, device="cuda") * 0.5).half()
    k = (torch.randn(batch, seq, LAYER_H, HEAD_DIM, device="cuda") * 0.5).half()
    v = (torch.randn(batch, seq, LAYER_H, HEAD_DIM, device="cuda") * 0.5).half()
    return q, k, v


def timed(fn, iters=10, warmup=3):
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


def wall_ms(fn, iters=200):
    """End-to-end (CPU enqueue + GPU) cost, which is what a training loop sees.

    CUDA-event timing below reports the GPU timeline only: eager launches run
    ahead of the GPU, so its CPU cost is invisible there, while replay shows up
    almost fully. Both numbers are reported for that reason.
    """
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return 1000.0 * (time.perf_counter() - t0) / iters


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="0")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--opt", action="store_true", help="include SGD step in the graph")
    args = ap.parse_args()

    model = build(args.mode)
    opt = torch.optim.SGD(model.parameters(), lr=1e-3) if args.opt else None
    q, k, v = inputs()

    def step():
        if opt is not None:
            opt.zero_grad(set_to_none=True)
        else:
            model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(q, k, v)
        loss = out.float().pow(2).mean()
        loss.backward()
        if opt is not None:
            opt.step()
        return loss

    # eager reference + timing
    model.zero_grad(set_to_none=True)
    loss_e = step().item()
    torch.cuda.synchronize()
    ref_grads = {n: p.grad.detach().clone() for n, p in model.named_parameters()
                 if p.grad is not None}
    t_eager = timed(step, args.iters)
    w_eager = wall_ms(step, args.iters)

    side = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(side):
        for _ in range(3):
            step()
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            loss_g = step()
    g.replay()
    torch.cuda.synchronize()
    out_loss = loss_g.item()
    grads_g = {n: p.grad.detach().clone() for n, p in model.named_parameters()
               if p.grad is not None}
    names = sorted(set(ref_grads) & set(grads_g))
    grad_diff = max((ref_grads[n] - grads_g[n]).abs().max().item() for n in names) if names else 0.0
    loss_diff = abs(out_loss - loss_e)
    t_graph = timed(lambda: g.replay(), args.iters)
    w_graph = wall_ms(lambda: g.replay(), args.iters)

    res = {
        "mode": args.mode, "opt": args.opt,
        "eager_ms": round(t_eager, 3), "graph_ms": round(t_graph, 3),
        "speedup": round(t_eager / t_graph, 3) if t_graph else 0.0,
        "loss_eager": loss_e, "loss_graph": out_loss, "loss_absdiff": loss_diff,
        "eager_wall_ms": round(w_eager, 3), "graph_wall_ms": round(w_graph, 3),
        "wall_speedup": round(w_eager / w_graph, 3) if w_graph else 0.0,
        "grad_maxdiff": grad_diff, "grads_compared": len(names),
    }
    print(json.dumps(res), flush=True)
    print(f"mode={args.mode} opt={args.opt}: eager {t_eager:.3f} ms -> "
          f"graph {t_graph:.3f} ms ({res['speedup']:.3f}x), "
          f"loss diff {loss_diff:.3e}, grad diff {grad_diff:.3e}", flush=True)
    print(f"mode={args.mode}: wall eager {w_eager:.3f} ms -> replay {w_graph:.3f} ms "
          f"({res['wall_speedup']:.3f}x end-to-end)", flush=True)
    print("GDN2 GRAPH BENCH OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
