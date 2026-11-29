import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, r"G:\zluda")
import zluda_ops.auto  # noqa: F401
from transformers import AutoModelForCausalLM
from transformers.models.qwen2 import modeling_qwen2 as mq

torch.cuda.set_per_process_memory_fraction(0.8)
torch.manual_seed(0)
MODEL = r"G:\zluda\models\Qwen2.5-0.5B-Instruct"
model = AutoModelForCausalLM.from_pretrained(
    MODEL, local_files_only=True, low_cpu_mem_usage=True,
    dtype=torch.float16, attn_implementation="sdpa").eval().cuda()

from zluda_ops.qkv_fused import qkv_rope_append
from zluda_ops.attn_fused import _split_bias

attn = model.model.layers[0].self_attn
hq = model.config.num_attention_heads; hkv = model.config.num_key_value_heads; d = attn.head_dim
P = 64
from transformers.cache_utils import StaticCache

cache = StaticCache(config=model.config, max_batch_size=1,
                    max_cache_len=P + 8, device="cuda", dtype=torch.float16)
ids = torch.randint(0, model.config.vocab_size, (1, P), device="cuda")
pos = torch.arange(P, device="cuda", dtype=torch.long)
with torch.no_grad():
    out = model(input_ids=ids, past_key_values=cache, cache_position=pos,
                use_cache=True, logits_to_keep=1)
tok = out.logits[:, -1:].argmax(-1)
spos = torch.tensor([P], device="cuda", dtype=torch.long)

captured = {}


def hook(module, args, kwargs):
    captured["hidden"] = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
    captured["pe"] = kwargs.get("position_embeddings")
    captured["cp"] = kwargs.get("cache_position")
    captured["cache"] = kwargs.get("past_key_values")


handle = model.model.layers[1].self_attn.register_forward_pre_hook(hook, with_kwargs=True)
with torch.no_grad():
    model(input_ids=tok, past_key_values=cache, cache_position=spos,
          use_cache=True, logits_to_keep=1)
handle.remove()

# layer 0 attention inputs from the first decode step are gone (we captured layer1);
# recompute layer0 inputs directly: prefill already done, so run a fresh prefill and
# capture layer0 on the decode step.
cache2 = StaticCache(config=model.config, max_batch_size=1,
                     max_cache_len=P + 8, device="cuda", dtype=torch.float16)
with torch.no_grad():
    o = model(input_ids=ids, past_key_values=cache2, cache_position=pos,
              use_cache=True, logits_to_keep=1)
tok2 = o.logits[:, -1:].argmax(-1)
captured.clear()
handle = model.model.layers[0].self_attn.register_forward_pre_hook(hook, with_kwargs=True)
with torch.no_grad():
    model(input_ids=tok2, past_key_values=cache2, cache_position=spos,
          use_cache=True, logits_to_keep=1)
handle.remove()

hidden = captured["hidden"]
cos, sin = captured["pe"]
layer = cache2.layers[0]
keys = layer.keys.clone()
values = layer.values.clone()
q_out = torch.empty((1, hq, 1, d), device="cuda", dtype=torch.float16)
w = torch.cat([attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight], 0).detach().contiguous()
bias = None
if attn.q_proj.bias is not None:
    bias = torch.cat([attn.q_proj.bias, attn.k_proj.bias, attn.v_proj.bias], 0).detach()
qb, kb, vb = _split_bias(bias, hq, hkv, d)
pos_t = spos.reshape(1)
ok = qkv_rope_append(hidden.reshape(-1), w, cos[0, -1, : d // 2].contiguous(),
                     sin[0, -1, : d // 2].contiguous(), keys, values, q_out,
                     pos_t, q_bias=qb, k_bias=kb, v_bias=vb)
print("kernel ok:", ok, "cos shape:", tuple(cos.shape), "hidden:", tuple(hidden.shape))

# --- reference with explicit HF math ---
x = hidden.reshape(-1)
hth = hidden.shape[-1]
q = F.linear(x, attn.q_proj.weight, attn.q_proj.bias).view(hq, d)
k = F.linear(x, attn.k_proj.weight, attn.k_proj.bias).view(hkv, d)
v = F.linear(x, attn.v_proj.weight, attn.v_proj.bias).view(hkv, d)


def rope(t):
    c = cos[0, -1, : d // 2].float()
    s = sin[0, -1, : d // 2].float()
    a, b = t[: d // 2].float(), t[d // 2:].float()
    return torch.cat([a * c - b * s, a * s + b * c])


q_ref = torch.stack([rope(q[h]) for h in range(hq)])
k_ref = torch.stack([rope(k[h]) for h in range(hkv)])
print("q mag:", float(q_ref.abs().max()), "q err:", float((q_out[0, :, 0].float() - q_ref).abs().max()))
print("k err:", float((keys[0, :, P].float() - k_ref).abs().max()))
print("v err:", float((values[0, :, P].float() - v).abs().max()))

# compare attention output computed our way vs HF SDPA on the cache
kc = cache2.layers[0].keys[:, :, : P + 1].repeat_interleave(hq // hkv, dim=1)
vc = cache2.layers[0].values[:, :, : P + 1].repeat_interleave(hq // hkv, dim=1)
with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
    ref_o = F.scaled_dot_product_attention(
        q_out, cache2.layers[0].keys[:, :, : P + 1],
        cache2.layers[0].values[:, :, : P + 1], enable_gqa=True, is_causal=False)
ctx = torch.matmul(torch.softmax((q_out @ kc.transpose(-1, -2)).float() * (d ** -0.5), -1).half(), vc)
print("attn out err (our torch vs HF):", float((ctx - ref_o).abs().max()))
print("done")
