"""Measure what CUDA graphs actually remove: per-op CPU dispatch.

Why synthetic: transformers' StaticCache prefill hangs under this ZLUDA build
(the model never reaches a decode step), so a model-level tok/s number is not
obtainable yet. This workload reproduces the *op structure* of one Qwen2.5-0.5B
decode step (24 layers x {qkv, o_proj, mlp up, mlp down} at M=1) with plain
tensors, so the dispatch saving can be measured directly.

Reported: ms per step eager vs ms per step via graph replay.
"""
import time

import torch

DEV = 'cuda'
DT = torch.float16
LAYERS = 24
K, NQKV, NUP, NDOWN = 896, 2688, 4864, 896


def make_layer_ops():
    w_qkv = torch.randn(NQKV, K, device=DEV, dtype=DT) * 0.02
    w_o = torch.randn(K, K, device=DEV, dtype=DT) * 0.02
    w_up = torch.randn(NUP, K, device=DEV, dtype=DT) * 0.02
    w_down = torch.randn(NDOWN, NUP, device=DEV, dtype=DT) * 0.02
    return w_qkv, w_o, w_up, w_down


def main():
    torch.manual_seed(0)
    weights = [make_layer_ops() for _ in range(LAYERS)]
    x = torch.randn(1, K, device=DEV, dtype=DT) * 0.1
    outs = [torch.empty(1, K, device=DEV, dtype=DT) for _ in range(LAYERS)]

    def step():
        cur = x
        for i, (w_qkv, w_o, w_up, w_down) in enumerate(weights):
            qkv = torch.nn.functional.linear(cur, w_qkv)
            o = torch.nn.functional.linear(qkv[:, :K], w_o)
            up = torch.nn.functional.linear(o, w_up)
            down = torch.nn.functional.linear(up, w_down)
            outs[i].copy_(down)

    # ---- eager ----
    for _ in range(3):
        step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    N = 10
    for _ in range(N):
        step()
    torch.cuda.synchronize()
    eager_ms = (time.perf_counter() - t0) * 1e3 / N
    ops = LAYERS * 4
    print(f'eager : {eager_ms:8.3f} ms/step  ({ops} ops -> {eager_ms*1000/ops:6.1f} us/op)', flush=True)

    # ---- graph ----
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step()
    print('capture ok', flush=True)

    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(N):
        g.replay()
    torch.cuda.synchronize()
    graph_ms = (time.perf_counter() - t0) * 1e3 / N
    print(f'graph : {graph_ms:8.3f} ms/step', flush=True)
    print(f'speedup: {eager_ms/graph_ms:.2f}x', flush=True)

    # ---- phase 2: many SMALL ops (this is where dispatch lives) ----
    small = [torch.randn(1, K, device=DEV, dtype=DT) for _ in range(8)]
    buf = torch.empty(1, K, device=DEV, dtype=DT)
    NSMALL = 300

    def small_step():
        acc = small[0]
        for i in range(NSMALL):
            acc = acc + small[i % 8] * 0.5
            if (i & 7) == 7:
                acc = acc / 8.0
        buf.copy_(acc)

    for _ in range(3):
        small_step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        small_step()
    torch.cuda.synchronize()
    se = (time.perf_counter() - t0) * 1e3 / 10

    s2 = torch.cuda.Stream()
    s2.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s2):
        small_step()
    torch.cuda.current_stream().wait_stream(s2)
    torch.cuda.synchronize()
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2):
        small_step()
    print('capture small ok', flush=True)
    for _ in range(3):
        g2.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        g2.replay()
    torch.cuda.synchronize()
    sg = (time.perf_counter() - t0) * 1e3 / 10
    print(f'small eager : {se:8.3f} ms  ({NSMALL} ops -> {se*1000/NSMALL:5.1f} us/op)', flush=True)
    print(f'small graph : {sg:8.3f} ms', flush=True)
    print(f'small speedup: {se/sg:.2f}x', flush=True)


if __name__ == '__main__':
    main()
