"""Measure CUDA-graph replay overhead vs eager launch for N chained kernels.

Motivation: capturing the gdn2 training step with the side-stream recipe gives
exact numerics but replay is ~7x slower than eager (0.283 ms -> 1.973 ms).
This script isolates whether HIP's graph replay has a per-node cost on gfx1010
by capturing chains of N tiny elementwise kernels and timing both paths.

Run under run-zluda.cmd.
"""

import json
import sys

import torch


def timed(fn, iters=20, warmup=5):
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


def main() -> int:
    results = []
    for n in (1, 4, 16, 64, 256):
        tensors = [torch.randn(512, 512, device="cuda", dtype=torch.float16) for _ in range(n)]

        def run():
            for t in tensors:
                t.mul_(1.0625)  # exact in fp16: just a per-tensor kernel launch

        run()
        torch.cuda.synchronize()
        t_eager = timed(run)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run()
        torch.cuda.synchronize()
        t_graph = timed(lambda: g.replay())

        results.append({"n": n, "eager_ms": round(t_eager, 4), "graph_ms": round(t_graph, 4),
                        "ratio": round(t_eager / t_graph, 3) if t_graph else 0.0})
        print(json.dumps(results[-1]), flush=True)

    print("=== summary ===", flush=True)
    for r in results:
        print(f"n={r['n']:4d}  eager {r['eager_ms']:.4f} ms  graph {r['graph_ms']:.4f} ms  "
              f"eager/graph={r['ratio']:.3f}", flush=True)
    print("GRAPH SCALE OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
