"""Addendum: end-to-end tokens/s of GraphDecoder.generate (with token feedback)."""
import json
import time
import sys

import torch

sys.path.insert(0, r"G:\zluda")
import zluda_ops.auto  # noqa: F401
from transformers import AutoModelForCausalLM
from transformers.cache_utils import StaticCache
from zluda_ops.graph_decode import GraphDecoder

torch.manual_seed(0)
model = AutoModelForCausalLM.from_pretrained(
    r"G:\zluda\models\Qwen2.5-0.5B-Instruct", local_files_only=True,
    low_cpu_mem_usage=True, dtype=torch.float16,
    attn_implementation="sdpa").eval().cuda()
ctx, n_new = 1024, 8
prompt = torch.randint(0, model.config.vocab_size, (1, ctx), device="cuda")


def eager_generate(n):
    cache = StaticCache(config=model.config, max_batch_size=1,
                        max_cache_len=ctx + n + 8, device="cuda", dtype=torch.float16)
    pos = torch.arange(ctx, device="cuda", dtype=torch.long)
    with torch.no_grad():
        out = model(input_ids=prompt, past_key_values=cache, cache_position=pos,
                    use_cache=True, logits_to_keep=1)
    tok = out.logits[:, -1:].argmax(-1)
    sp = torch.tensor([ctx], device="cuda", dtype=torch.long)
    toks = []
    with torch.no_grad():
        for i in range(2):  # warmup
            o = model(input_ids=tok, past_key_values=cache, cache_position=sp + i,
                      use_cache=True, logits_to_keep=1)
            tok = o.logits[:, -1:].argmax(-1)
        t0 = time.perf_counter()
        for i in range(n):
            o = model(input_ids=tok, past_key_values=cache,
                      cache_position=sp + i + 2, use_cache=True, logits_to_keep=1)
            tok = o.logits[:, -1:].argmax(-1)
            toks.append(int(tok.item()))
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1000, toks


eager_ms, eager_toks = eager_generate(n_new)
res = {"eager_generate": {"ms_per_token": round(eager_ms, 3),
                          "tok_per_s": round(1000 / eager_ms, 1)}}
for fused in (False, True):
    dec = GraphDecoder(model, prompt, max_new_tokens=n_new + 2, fused_attention=fused)
    dec.generate(2)  # warmup
    dec2 = GraphDecoder(model, prompt, max_new_tokens=n_new + 2, fused_attention=fused)
    t0 = time.perf_counter()
    toks = [int(t) for t in dec2.generate(n_new + 2)][2:]
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / n_new * 1000
    same = sum(1 for a, b in zip(eager_toks, toks) if a == b)
    res[f"graph_generate_fused={fused}"] = {
        "ms_per_token": round(ms, 3), "tok_per_s": round(1000 / ms, 1),
        "tokens_equal_vs_eager": same, "n_compared": n_new}
print(json.dumps(res, indent=1))
