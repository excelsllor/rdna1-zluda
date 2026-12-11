"""Probe when the plain `torch.cuda.graph(g)` recipe crashes inside
hipStreamEndCapture for the gdn2 training step (gdn2_cudagraph.py crashed after
10 timed eager iterations, but a 2-warmup bisect captured fine).

One config per process: --pre-iters N [--clone-grads] [--side-stream]
Exit code 0 = capture+replay OK; 0xC0000005 = hipStreamEndCapture crash.
"""

import argparse
import sys

import torch

sys.path.insert(0, r"F:\ai project\scripts")

LAYER_D, LAYER_H = 168, 3
HEAD_DIM = LAYER_D // LAYER_H


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre-iters", type=int, default=0)
    ap.add_argument("--clone-grads", action="store_true")
    ap.add_argument("--side-stream", action="store_true")
    ap.add_argument("--with-events", action="store_true",
                    help="run an event-timed benchmark before capture (like gdn2_cudagraph)")
    args = ap.parse_args()

    import os

    os.environ["GDN2_FUSED"] = "0"
    from attn_impls import make_attn

    torch.manual_seed(0)
    model = make_attn("gdn2", LAYER_D, LAYER_H).to("cuda").train()
    torch.manual_seed(0)
    q = (torch.randn(2, 256, LAYER_H, HEAD_DIM, device="cuda") * 0.5).half()
    k = (torch.randn(2, 256, LAYER_H, HEAD_DIM, device="cuda") * 0.5).half()
    v = (torch.randn(2, 256, LAYER_H, HEAD_DIM, device="cuda") * 0.5).half()

    def step():
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(q, k, v)
        loss = out.float().pow(2).mean()
        loss.backward()
        return loss

    def target(iters):
        for _ in range(iters):
            step()

    def event_timing(iters=10):
        for _ in range(3):
            step()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            step()
        end.record()
        torch.cuda.synchronize()
        print(f"eager {start.elapsed_time(end) / iters:.3f} ms/step", flush=True)

    if args.side_stream:
        side = torch.cuda.Stream()
        with torch.cuda.stream(side):
            target(max(2, args.pre_iters) + 2)
            torch.cuda.synchronize()
            if args.clone_grads:
                _ = {n: p.grad.detach().clone() for n, p in model.named_parameters()
                     if p.grad is not None}
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                step()
            g.replay()
    else:
        target(args.pre_iters)
        torch.cuda.synchronize()
        if args.with_events:
            event_timing(10)
        if args.clone_grads:
            _ = {n: p.grad.detach().clone() for n, p in model.named_parameters()
                 if p.grad is not None}
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            step()
        g.replay()

    torch.cuda.synchronize()
    print(f"CAPTURE OK pre_iters={args.pre_iters} clone={args.clone_grads} "
          f"side={args.side_stream}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
