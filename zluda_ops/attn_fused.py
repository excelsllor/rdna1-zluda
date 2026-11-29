"""Layer-level wiring of the fused QKV+RoPE+KV-append kernel (optional).

`install_attention()` patches Qwen2Attention.forward with a decode fast path:
when the query is a single token, the cache is a StaticCache, fp16 and no
attention mask is needed, it computes q/k/v + RoPE + cache append in ONE Triton
kernel (bias-aware) and then attention over the cache with capture-safe torch
ops (the future KV slots are masked by the cache_position tensor, so this works
inside a CUDA-graph capture). Any unexpected situation falls back to the stock
forward unchanged.

Usage:
    import zluda_ops.auto
    from zluda_ops import attn_fused
    attn_fused.install_attention(model)   # before constructing GraphDecoder
    ...
    attn_fused.uninstall_attention(model)
"""

import torch
import torch.nn.functional as F

from .qkv_fused import qkv_rope_append

_STATE = {}
_STATS = {"fast": 0, "fallback": 0}


def _build_weights(model):
    """Concatenate q/k/v projections (and biases) for every Qwen2 layer."""
    built = 0
    for layer in model.model.layers:
        attn = layer.self_attn
        if not all(hasattr(attn, n) for n in ("q_proj", "k_proj", "v_proj")):
            continue
        w = torch.cat([attn.q_proj.weight, attn.k_proj.weight,
                       attn.v_proj.weight], dim=0).detach().contiguous()
        bias = None
        if attn.q_proj.bias is not None:
            bias = torch.cat([attn.q_proj.bias, attn.k_proj.bias,
                              attn.v_proj.bias], dim=0).detach().contiguous()
        attn._zluda_qkv = (w, bias)
        built += 1
    return built


def _split_bias(bias, hq, hkv, d):
    if bias is None:
        return None, None, None
    q_end = hq * d
    k_end = q_end + hkv * d
    return bias[:q_end], bias[q_end:k_end], bias[k_end:]


def _fused_forward(self, hidden_states, position_embeddings=None,
                   attention_mask=None, past_key_values=None,
                   cache_position=None, **kwargs):
    orig = _STATE.get("orig")
    fast = _STATE.get("fast_path", True)
    weights = getattr(self, "_zluda_qkv", None)
    if (fast and orig is not None and weights is not None
            and hidden_states.dim() == 3
            and hidden_states.shape[1] == 1
            and hidden_states.dtype == torch.float16
            and position_embeddings is not None and cache_position is not None
            and past_key_values is not None):
        try:
            from transformers.cache_utils import StaticCache

            if isinstance(past_key_values, StaticCache):
                layer = past_key_values.layers[self.layer_idx]
                keys, values = layer.keys, layer.values
                if keys is not None:
                    cfg = self.config
                    hq = getattr(self, "num_heads", None) or cfg.num_attention_heads
                    hkv = getattr(self, "num_key_value_heads", None) or cfg.num_key_value_heads
                    d = self.head_dim
                    w, bias = weights
                    qb, kb, vb = _split_bias(bias, hq, hkv, d)
                    cos, sin = position_embeddings
                    half = d // 2
                    pos = cache_position[-1].reshape(1)
                    q_out = torch.empty((1, hq, 1, d), device=hidden_states.device,
                                        dtype=torch.float16)
                    ok = qkv_rope_append(
                        hidden_states.reshape(-1), w,
                        cos[0, -1, :half].contiguous(),
                        sin[0, -1, :half].contiguous(), keys, values,
                        q_out, pos, q_bias=qb, k_bias=kb, v_bias=vb)
                    if ok:
                        nc = keys.shape[-2]
                        k_all = keys[:, :, :, :].permute(0, 1, 3, 2)
                        v_all = values[:, :, :, :]
                        if hq != hkv:
                            rep = hq // hkv
                            k_all = k_all.repeat_interleave(rep, dim=1)
                            v_all = v_all.repeat_interleave(rep, dim=1)
                        scores = torch.matmul(q_out, k_all) * (d ** -0.5)
                        kv_idx = torch.arange(nc, device=hidden_states.device)
                        valid = (kv_idx <= pos.reshape(-1)[0]).view(1, 1, 1, nc)
                        scores = scores.masked_fill(~valid, float("-inf"))
                        if attention_mask is not None:
                            m = attention_mask
                            while m.dim() < scores.dim():
                                m = m.unsqueeze(0)
                            if m.dtype == torch.bool:
                                scores = scores.masked_fill(~m, float("-inf"))
                            else:
                                scores = scores + m.to(scores.dtype)
                        probs = torch.softmax(scores.float(), dim=-1).to(torch.float16)
                        ctx = torch.matmul(probs, v_all)
                        out = ctx.transpose(1, 2).reshape(
                            hidden_states.shape[0], 1, hq * d)
                        _STATS["fast"] += 1
                        return self.o_proj(out), None
        except Exception as exc:  # noqa: BLE001 - fall back to the stock implementation
            if len(_STATS.setdefault("errors", [])) < 5:
                _STATS["errors"].append(f"{type(exc).__name__}: {exc}")
    _STATS["fallback"] += 1
    return orig(self, hidden_states=hidden_states,
                 position_embeddings=position_embeddings,
                 attention_mask=attention_mask, past_key_values=past_key_values,
                 cache_position=cache_position, **kwargs)


def stats():
    """Return {'fast': N, 'fallback': M} for the current patch."""
    return dict(_STATS)


def reset_stats():
    _STATS["fast"] = 0
    _STATS["fallback"] = 0


def install_attention(model, fast=True):
    """Patch Qwen2Attention.forward of an already-loaded model."""
    from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention

    if "orig" in _STATE and _STATE.get("model") is model:
        return _STATE.get("layers", 0)
    _STATE["orig"] = Qwen2Attention.forward
    Qwen2Attention.forward = _fused_forward
    _STATE["fast_path"] = bool(fast)
    _STATE["model"] = model
    _STATE["layers"] = _build_weights(model)
    return _STATE["layers"]


def uninstall_attention(model=None):
    from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention

    if "orig" in _STATE:
        Qwen2Attention.forward = _STATE.pop("orig")
        _STATE.pop("model", None)
        _STATE.pop("layers", None)
    for layer in getattr(getattr(model, "model", None), "layers", []):
        if hasattr(layer.self_attn, "_zluda_qkv"):
            del layer.self_attn._zluda_qkv
    return True


__all__ = ["install_attention", "uninstall_attention", "stats", "reset_stats"]
