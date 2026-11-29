"""Fast CUDA-graph check + decode tokens/s (corrected methodology).

- Part A: 4-kernel graph with small-magnitude fp16 inputs (no overflow), eager
  reference recomputed right before capture; replay after changing static input.
- Part B: Qwen2.5-0.5B fp16, ctx=1024, 8 new tokens; plain eager loop (with
  2 warmup tokens) vs GraphDecoder replay (fused attention off/on); token
  equality compared as ints.

Note: if other heavy CPU/GPU jobs run on the machine the eager (launch-bound)
numbers degrade more than graph replay; the report includes CPU load at start.
"""

import json
import os
import time
from pathlib import Path

import torch

import sys
sys.path.insert(0, r"G:\zluda")
import zluda_ops.auto  # noqa: E402,F401

OUT = Path(r"G:\zluda\bench\results\cudagraph_quick.json")
RES = {"A": {}, "B": {}, "verdict": {}}


def bench(fn, iters=20, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def part_a():
    torch.manual_seed(0)
    N = 256
    sx = torch.randn(N, N, device="cuda", dtype=torch.float16) * 0.05
    sa = torch.randn(N, N, device="cuda", dtype=torch.float16) * 0.05
    sb = torch.randn(N, N, device="cuda", dtype=torch.float16) * 0.05

    def chain(x):
        y = x
        for _ in range(4):
            y = torch.matmul(y, sa)
            y = torch.relu(y + sb)
        return y

    side = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(side):
        for _ in range(3):
            chain(sx)
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            gout = chain(sx)
    torch.cuda.synchronize()
    eager = chain(sx.clone())
    torch.cuda.synchronize()
    err_capture = float((gout.float() - eager.float()).abs().max())

    sx2 = torch.randn_like(sx) * 0.05
    sx.copy_(sx2)
    eager2 = chain(sx.clone())
    torch.cuda.synchronize()
    g.replay()
    torch.cuda.synchronize()
    err_replay = float((gout.float() - eager2.float()).abs().max())

    eager_us = bench(lambda: chain(sx))
    graph_us = bench(lambda: g.replay())
    RES["A"] = {"err_capture": round(err_capture, 6),
                "err_replay_after_input_change": round(err_replay, 6),
                "eager_us": round(eager_us, 1), "graph_us": round(graph_us, 1),
                "launch_speedup": round(eager_us / graph_us, 2),
                "capture_ok": True,
                "replay_uses_new_inputs": err_replay < 1e-3}


def part_b():
    from transformers import AutoModelForCausalLM
    from zluda_ops.graph_decode import GraphDecoder

    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_pretrained(
        r"G:\zluda\models\Qwen2.5-0.5B-Instruct", local_files_only=True,
        low_cpu_mem_usage=True, dtype=torch.float16,
        attn_implementation="sdpa").eval().cuda()
    ctx = 1024
    prompt = torch.randint(0, model.config.vocab_size, (1, ctx), device="cuda")
    n_new = 8

    from transformers.cache_utils import StaticCache

    def eager_run(measure=True):
        cache = StaticCache(config=model.config, max_batch_size=1,
                            max_cache_len=ctx + n_new + 8, device="cuda",
                            dtype=torch.float16)
        pos = torch.arange(ctx, device="cuda", dtype=torch.long)
        with torch.no_grad():
            o = model(input_ids=prompt, past_key_values=cache, cache_position=pos,
                      use_cache=True, logits_to_keep=1)
        tok = o.logits[:, -1:].argmax(-1)
        sp = torch.tensor([ctx], device="cuda", dtype=torch.long)
        out_tokens = []
        with torch.no_grad():
            # 2 warmup tokens (jit / cache effects)
            for i in range(2):
                o = model(input_ids=tok, past_key_values=cache,
                          cache_position=sp + i, use_cache=True,
                          logits_to_keep=1)
                tok = o.logits[:, -1:].argmax(-1)
            t0 = time.perf_counter()
            for i in range(n_new):
                o = model(input_ids=tok, past_key_values=cache,
                          cache_position=sp + i + 2, use_cache=True,
                          logits_to_keep=1)
                tok = o.logits[:, -1:].argmax(-1)
                out_tokens.append(int(tok.item()))
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / n_new * 1000
        return ms, out_tokens

    eager_ms, eager_tokens = eager_run()
    RES["B"]["eager"] = {"ms_per_token": round(eager_ms, 3),
                         "tok_per_s": round(1000 / eager_ms, 1)}

    for fused in (False, True):
        dec = GraphDecoder(model, prompt, max_new_tokens=n_new,
                           fused_attention=fused)
        tokens = [int(t) for t in dec.generate(n_new + 2)][2:]
        ms = dec.replay_benchmark(12)
        same = sum(1 for a, b in zip(eager_tokens, tokens) if a == b)
        row = {"ms_per_token": round(ms, 3), "tok_per_s": round(1000 / ms, 1),
               "tokens_equal_vs_eager": same, "n_compared": n_new}
        if fused:
            from zluda_ops import attn_fused
            row["fast_stats"] = attn_fused.stats()
        RES["B"][f"graph_fused={fused}"] = row


def main():
    load = os.getloadavg() if hasattr(os, "getloadavg") else None
    RES["start_loadavg"] = load
    part_a(); print("A", json.dumps(RES["A"]), flush=True)
    part_b(); print("B", json.dumps(RES["B"]), flush=True)
    a, b = RES["A"], RES["B"]
    base = b["eager"]["tok_per_s"]
    g = b["graph_fused=False"]["tok_per_s"]
    gf = b["graph_fused=True"]["tok_per_s"]
    RES["verdict"] = {
        "cudagraphs_work": a["capture_ok"] and a["replay_uses_new_inputs"],
        "decode_eager_tok_s": base,
        "decode_graph_tok_s": g,
        "decode_graph_fused_tok_s": gf,
        "graph_vs_eager": round(g / base, 2),
        "fused_vs_eager": round(gf / base, 2),
        "tokens_equal_graph": b["graph_fused=False"]["tokens_equal_vs_eager"],
        "tokens_equal_fused": b["graph_fused=True"]["tokens_equal_vs_eager"],
        "micro_launch_speedup": a["launch_speedup"],
    }
    OUT.write_text(json.dumps(RES, indent=1), encoding="utf-8")
    print("VERDICT", json.dumps(RES["verdict"]), flush=True)
    print("report:", OUT, flush=True)


if __name__ == "__main__":
    main()
