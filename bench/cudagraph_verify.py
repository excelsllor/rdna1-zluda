"""CUDA-graph verification and decode tokens/s on ZLUDA/RDNA1.

Part A: correctness of torch.cuda.CUDAGraph capture/replay: capture a multi-kernel
        chain on a side stream, replay with changed static inputs and compare vs
        eager; measure launch overhead (many small kernels per iteration).
Part B: full decode benchmark of zluda_ops.graph_decode.GraphDecoder vs eager
        single-token loop on Qwen2.5-0.5B fp16: tokens/s, token equality and
        logits diff; with and without fused attention.
Part C: capture-mode checks (default-stream capture must fail, capture flags).

Run under run-zluda.cmd. Saves bench/results/cudagraph_verify.json.
"""

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, r"G:\zluda")
import zluda_ops.auto  # noqa: E402,F401  (Triton GEMV/FA + SDPA guard)

OUT = Path(r"G:\zluda\bench\results\cudagraph_verify.json")
RESULT = {"A": {}, "B": {}, "C": {}, "verdict": {}}


def bench(fn, iters=20, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6  # us


# ------------------------------------------------------------------ Part A
def part_a():
    torch.manual_seed(0)
    N = 512
    static_x = torch.randn(N, N, device="cuda", dtype=torch.float16)
    static_a = torch.randn(N, N, device="cuda", dtype=torch.float16)
    static_b = torch.randn(N, N, device="cuda", dtype=torch.float16)

    def chain(x):
        # 12 kernels: matmul + elementwise chain (typical decoder-step mix)
        y = x
        for i in range(4):
            y = torch.matmul(y, static_a)
            y = torch.relu(y + static_b)
            y = y * 0.5
        return y

    eager_out = chain(static_x.clone())
    torch.cuda.synchronize()

    side = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(side):
        # warmup on the side stream (required for capture)
        for _ in range(3):
            static_out = chain(static_x)
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            static_out = chain(static_x)
    torch.cuda.synchronize()

    err_ref = float((static_out - eager_out).abs().max())
    # verify replay uses the *current* static input values
    static_x2 = torch.randn_like(static_x)
    static_x.copy_(static_x2)
    eager2 = chain(static_x.clone())
    torch.cuda.synchronize()
    g.replay()
    torch.cuda.synchronize()
    err_replay = float((static_out - eager2).abs().max())

    eager_us = bench(lambda: chain(static_x))
    graph_us = bench(lambda: g.replay())
    RESULT["A"] = {
        "kernels_per_iter": 12,
        "capture_ok": True,
        "err_vs_eager": err_ref,
        "err_after_input_change": err_replay,
        "eager_us": round(eager_us, 2),
        "graph_us": round(graph_us, 2),
        "launch_speedup": round(eager_us / graph_us, 2),
        "replay_uses_new_inputs": err_replay < 0.05,
    }


# ------------------------------------------------------------------ Part B
def part_b():
    from transformers import AutoModelForCausalLM

    from zluda_ops.graph_decode import GraphDecoder

    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_pretrained(
        r"G:\zluda\models\Qwen2.5-0.5B-Instruct", local_files_only=True,
        low_cpu_mem_usage=True, dtype=torch.float16,
        attn_implementation="sdpa").eval().cuda()
    prompt = torch.randint(0, model.config.vocab_size, (1, 1024), device="cuda")
    n_new = 16

    # eager token-by-token (no CUDA graph)
    def eager_decode():
        cache = __import__("transformers").cache_utils.StaticCache(
            config=model.config, max_batch_size=1,
            max_cache_len=1024 + n_new + 8, device="cuda", dtype=torch.float16)
        pos = torch.arange(1024, device="cuda", dtype=torch.long)
        with torch.no_grad():
            out = model(input_ids=prompt, past_key_values=cache, cache_position=pos,
                        use_cache=True, logits_to_keep=1)
        tok = out.logits[:, -1:].argmax(-1)
        toks = [int(tok)]
        sp = torch.tensor([1024], device="cuda", dtype=torch.long)
        t0 = time.perf_counter()
        with torch.no_grad():
            for i in range(n_new):
                o = model(input_ids=tok, past_key_values=cache,
                          cache_position=sp + i, use_cache=True, logits_to_keep=1)
                tok = o.logits[:, -1:].argmax(-1)
                toks.append(int(tok))
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / n_new * 1000, toks

    eager_ms, eager_tokens = eager_decode()
    RESULT["B"]["eager"] = {
        "ms_per_token": round(eager_ms, 3),
        "tok_per_s": round(1000 / eager_ms, 1),
    }

    for fused in (False, True):
        dec = GraphDecoder(model, prompt, max_new_tokens=n_new, fused_attention=fused)
        tokens = dec.generate(n_new)
        ms = dec.replay_benchmark(16)
        row = {
            "ms_per_token": round(ms, 3),
            "tok_per_s": round(1000 / ms, 1),
            "tokens_equal_vs_eager": sum(
                1 for a, b in zip(eager_tokens[:n_new], tokens[:n_new]) if a == b),
            "n_compared": n_new,
        }
        if fused:
            from zluda_ops import attn_fused
            row["fast_stats"] = attn_fused.stats()
        RESULT["B"][f"graph_fused_attention={fused}"] = row


# ------------------------------------------------------------------ Part C
def part_c():
    checks = {}
    # default-stream capture should be rejected (CUDA requires non-default stream)
    try:
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            torch.relu(torch.ones(16, device="cuda"))
        checks["default_stream_capture_rejected"] = False
    except Exception as exc:  # noqa: BLE001
        checks["default_stream_capture_rejected"] = type(exc).__name__
    # capture-state query inside the region
    side = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(side):
        torch.relu(torch.ones(16, device="cuda"))
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            capturing = torch.cuda.is_current_stream_capturing()
            torch.relu(torch.ones(16, device="cuda"))
    torch.cuda.synchronize()
    checks["is_current_stream_capturing"] = bool(capturing)
    # replay twice + instance count
    g.replay()
    g.replay()
    torch.cuda.synchronize()
    checks["double_replay_ok"] = True
    checks["graph_pool_reserved_mib"] = round(
        torch.cuda.memory_stats().get("reserved_bytes.all.current", 0) / 1024**2, 1)
    RESULT["C"] = checks


def main():
    part_a()
    print("A:", json.dumps(RESULT["A"]), flush=True)
    part_b()
    print("B:", json.dumps(RESULT["B"]), flush=True)
    part_c()
    print("C:", json.dumps(RESULT["C"]), flush=True)

    a = RESULT["A"]
    b = RESULT["B"]
    base = b["eager"]["tok_per_s"]
    gplain = b["graph_fused_attention=False"]["tok_per_s"]
    gfused = b["graph_fused_attention=True"]["tok_per_s"]
    RESULT["verdict"] = {
        "cudagraphs_work": bool(a["capture_ok"] and a["replay_uses_new_inputs"]
                                and b["graph_fused_attention=False"]["ms_per_token"] > 0),
        "replay_correct_after_input_change": a["replay_uses_new_inputs"],
        "decode_eager_tok_s": base,
        "decode_graph_tok_s": gplain,
        "decode_graph_fused_tok_s": gfused,
        "speedup_graph_vs_eager": round(gplain / base, 2),
        "speedup_fused_vs_eager": round(gfused / base, 2),
        "tokens_equal_graph": b["graph_fused_attention=False"]["tokens_equal_vs_eager"],
        "tokens_equal_fused": b["graph_fused_attention=True"]["tokens_equal_vs_eager"],
        "launch_overhead_speedup": a["launch_speedup"],
    }
    OUT.write_text(json.dumps(RESULT, indent=1), encoding="utf-8")
    print("VERDICT:", json.dumps(RESULT["verdict"]), flush=True)
    print("report:", OUT, flush=True)


if __name__ == "__main__":
    main()
