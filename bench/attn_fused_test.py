import sys
import time

import torch

sys.path.insert(0, r"G:\zluda")
import zluda_ops.auto  # noqa: F401  (Triton GEMV/FA + SDPA guard)
from transformers import AutoModelForCausalLM
from transformers.cache_utils import StaticCache

torch.cuda.set_per_process_memory_fraction(0.8)
torch.manual_seed(0)
MODEL = r"G:\zluda\models\Qwen2.5-0.5B-Instruct"
model = AutoModelForCausalLM.from_pretrained(
    MODEL, local_files_only=True, low_cpu_mem_usage=True,
    dtype=torch.float16, attn_implementation="sdpa").eval().cuda()

P = 256


def make_cache(n=64):
    from transformers.cache_utils import StaticCache

    return StaticCache(config=model.config, max_batch_size=1,
                       max_cache_len=P + n + 8, device="cuda",
                       dtype=torch.float16)


def decode_logits(patch):
    from zluda_ops import attn_fused

    if patch:
        attn_fused.install_attention(model)
    try:
        cache = make_cache()
        ids = torch.randint(0, model.config.vocab_size, (1, P), device="cuda")
        pos = torch.arange(P, device="cuda", dtype=torch.long)
        with torch.no_grad():
            out = model(input_ids=ids, past_key_values=cache, cache_position=pos,
                        use_cache=True, logits_to_keep=1)
        tok = out.logits[:, -1:].argmax(-1)
        logs = [out.logits.clone()]
        spos = torch.tensor([P], device="cuda", dtype=torch.long)
        for i in range(3):
            with torch.no_grad():
                o = model(input_ids=tok, past_key_values=cache,
                          cache_position=spos + i, use_cache=True,
                          logits_to_keep=1)
            tok = o.logits[:, -1:].argmax(-1)
            if i == 0:
                logs.append(o.logits.clone())
        return logs
    finally:
        if patch:
            attn_fused.uninstall_attention(model)


base = decode_logits(False)
fast = decode_logits(True)
errs = [float((a.float() - b.float()).abs().max()) for a, b in zip(base, fast)]
print("logits max err (prefill, first decode):", [round(e, 4) for e in errs], flush=True)

# graph decode speed: baseline vs fused attention
from zluda_ops.graph_decode import GraphDecoder

ids = torch.randint(0, model.config.vocab_size, (1, 1024), device="cuda")
base_ms = GraphDecoder(model, ids, max_new_tokens=8).replay_benchmark(12)
print(f"baseline graph: {base_ms:.3f} ms/tok ({1000/base_ms:.1f} tok/s)", flush=True)
from zluda_ops import attn_fused

attn_fused.install_attention(model)
try:
    patched_ms = GraphDecoder(model, ids, max_new_tokens=8).replay_benchmark(12)
    print(f"fused-attn graph: {patched_ms:.3f} ms/tok ({1000/patched_ms:.1f} tok/s) "
          f"speedup {base_ms/patched_ms:.3f}x", flush=True)
finally:
    attn_fused.uninstall_attention(model)
print("done", flush=True)
