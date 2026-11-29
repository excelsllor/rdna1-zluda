"""Fused-attention decode: token-level equivalence and longer-context speed.

Compares greedy generation (32 tokens) with and without
GraphDecoder(fused_attention=True) on the same prompt, and measures replay speed
at 1k and 2k context. Saves bench/results/attn_fused_gen.json.
"""

import sys

import torch

sys.path.insert(0, r"G:\zluda")
import zluda_ops.auto  # noqa: F401
from bench.common import save_report
from transformers import AutoModelForCausalLM
from zluda_ops.graph_decode import GraphDecoder

torch.cuda.set_per_process_memory_fraction(0.8)
torch.manual_seed(0)
model = AutoModelForCausalLM.from_pretrained(
    r"G:\zluda\models\Qwen2.5-0.5B-Instruct", local_files_only=True,
    low_cpu_mem_usage=True, dtype=torch.float16,
    attn_implementation="sdpa").eval().cuda()

rows = []
for ctx in (1024, 2048):
    ids = torch.randint(0, model.config.vocab_size, (1, ctx), device="cuda")
    base = GraphDecoder(model, ids, max_new_tokens=32)
    base_tokens = base.generate(32)
    base_ms = base.replay_benchmark(16)
    fused = GraphDecoder(model, ids, max_new_tokens=32, fused_attention=True)
    fused_tokens = fused.generate(32)
    fused_ms = fused.replay_benchmark(16)
    same = sum(1 for a, b in zip(base_tokens, fused_tokens) if a == b)
    row = {"ctx": ctx, "tokens_equal": f"{same}/32",
           "base_ms": round(base_ms, 3), "fused_ms": round(fused_ms, 3),
           "speedup": round(base_ms / fused_ms, 3),
           "base_tok_s": round(1000 / base_ms, 1),
           "fused_tok_s": round(1000 / fused_ms, 1)}
    rows.append(row)
    print(row, flush=True)
save_report("attn_fused_gen", {"rows": rows})
print("SUMMARY fused-attention decode: " + ", ".join(f"ctx={r['ctx']}:{r['speedup']}x" for r in rows), flush=True)
print("done", flush=True)
