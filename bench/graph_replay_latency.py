"""Diagnose CUDA-graph replay latency on ZLUDA (see graph_replay_scale.py for
the first, possibly GPU-contended measurement).

For N chained tiny kernels report:
  * eager average (event-timed, 20 iters),
  * first graph replay (wall clock, one sync),
  * per-replay wall clock for 5 single replays (each synced),
  * pipelined event-timed average over 20 replays.
"""

import json
import time

import torch


def event_ms(fn, iters=20, warmup=5):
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
    for n in (1, 4, 16, 64):
        tensors = [torch.randn(512, 512, device="cuda", dtype=torch.float16) for _ in range(n)]

        def run():
            for t in tensors:
                t.mul_(1.0625)

        run()
        torch.cuda.synchronize()
        t_eager = event_ms(run)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run()
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        g.replay()
        torch.cuda.synchronize()
        t_first = (time.perf_counter() - t0) * 1e3

        singles = []
        for _ in range(5):
            t0 = time.perf_counter()
            g.replay()
            torch.cuda.synchronize()
            singles.append(round((time.perf_counter() - t0) * 1e3, 4))

        t_pipe = event_ms(lambda: g.replay())
        print(json.dumps({"n": n, "eager_ms": round(t_eager, 4), "first_replay_ms": round(t_first, 3),
                          "single_replays_ms": singles, "pipelined_ms": round(t_pipe, 4)}), flush=True)
    print("GRAPH LATENCY OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
