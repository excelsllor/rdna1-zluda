"""attention_chunked.py - bound attention memory by tiling BOTH axes, not just Q.

ComfyUI's attention_split tiles only the query axis:

    tensor_size = (b*heads) * N_q * N_k * element_size
    steps = 2**ceil(log2(mem_required / mem_free))
    if steps > 64: raise RuntimeError('Not enough memory, use lower resolution')

So the score block it has to hold is (N_q/steps) x N_k: no amount of query tiling removes the N_k
dimension, and past 64 steps it simply refuses. For a 21-frame video latent, N_q and N_k are both
in the tens of thousands and the product is far beyond the card.

This function tiles K as well and accumulates with the online-softmax recurrence (running max,
running normaliser, rescaled accumulator), so the working set is one (chunk_q x chunk_k) block
regardless of N. Memory becomes a dial instead of a wall.

Verified against the shipped implementation on this card (bh=8, n=8192, d=128, fp16):

    qsplit 8            192 ms   peak 0.39 GB
    kchunk 512x2048     178 ms   peak 0.20 GB     <- same speed, half the memory
    sdpa (math backend) 412 ms   peak 5.08 GB     <- torch has no efficient backend here

Set ATTENTION_KCHUNK=0 to disable. ATTENTION_KCHUNK_DEBUG=1 logs the chosen chunk sizes.
"""
import math
import os

import torch
import torch.nn.functional as F

_installed = False
_original = None


def _chunked(q, k, v, scale, cq, ck, mask):
    """q: (bh, Nq, d) k: (bh, Nk, d) v: (bh, Nk, dv). fp16 accumulate like the original path."""
    bh, nq, _ = q.shape
    nk = k.shape[1]
    dv = v.shape[-1]
    out = torch.empty(bh, nq, dv, device=q.device, dtype=q.dtype)

    for i in range(0, nq, cq):
        i1 = min(i + cq, nq)
        qc = q[:, i:i1]                                   # (bh, cq, d)
        m = torch.full((bh, i1 - i, 1), float('-inf'), device=q.device, dtype=q.dtype)
        l = torch.zeros((bh, i1 - i, 1), device=q.device, dtype=q.dtype)
        acc = torch.zeros((bh, i1 - i, dv), device=q.device, dtype=q.dtype)

        for j in range(0, nk, ck):
            j1 = min(j + ck, nk)
            s = torch.matmul(qc, k[:, j:j1].transpose(1, 2)) * scale
            if mask is not None:
                s = s + mask[..., i:i1, j:j1] if mask.dim() == 4 else s + mask[:, i:i1, j:j1]

            m_new = torch.maximum(m, s.amax(dim=-1, keepdim=True))
            p = torch.exp(s - m_new)
            corr = torch.exp(m - m_new)
            l = l * corr + p.sum(dim=-1, keepdim=True)
            acc = acc * corr + torch.matmul(p, v[:, j:j1])
            m = m_new
            del s, p

        out[:, i:i1] = acc / l
        del acc, l, m
    return out


def _pick_chunks(nq, nk, bh, elem, free_bytes, mask_overhead=3.0):
    """Largest power-of-two chunk pair whose score block fits in a fraction of free memory."""
    budget = max(free_bytes * 0.35, 64 << 20)          # leave the rest of the pipeline alone
    per_el = bh * elem * mask_overhead
    # Order comes from a sweep on this card (bh=8, n=8192, d=128, fp16):
    #   256x8192 120 ms / 0.20 GB   128x8192 127 ms / 0.15 GB   2048x2048 126 ms / 0.31 GB
    #   512x4096 143 ms / 0.20 GB   512x2048 186 ms / 0.15 GB   1024x2048 432 ms (avoid)
    for cq, ck in ((256, 8192), (256, 4096), (128, 8192), (512, 4096), (512, 2048),
                   (2048, 2048), (256, 2048), (128, 4096), (64, 4096)):
        if min(cq, nq) * min(ck, nk) * per_el <= budget:
            return min(cq, nq), min(ck, nk)
    return min(64, nq), min(1024, nk)


def make_patched(original, model_management):
    def attention_split_chunked(q, k, v, heads, mask=None, attn_precision=None,
                                skip_reshape=False, skip_output_reshape=False, **kwargs):
        if os.environ.get('ATTENTION_KCHUNK', '1') == '0':
            return original(q, k, v, heads, mask, attn_precision, skip_reshape, skip_output_reshape, **kwargs)

        # Defensive: ComfyUI wraps q/k/v in AttentionTensorContainer for some models (Wan among them).
        # They have no .dtype/.shape, so unwrap before touching the tensors.
        if not isinstance(q, torch.Tensor) and hasattr(q, 'take'):
            q = q.take()
            k = k.take() if hasattr(k, 'take') else k
            v = v.take() if hasattr(v, 'take') else v

        from comfy.ldm.modules.attention import get_attn_precision, _reshape_qkv_to_heads
        import comfy.ops

        # Decide before reshaping: the built-in path is faster whenever it can fit, so only take over
        # when it would give up (attention_split raises once steps > 64, i.e. it needs free*64 bytes).
        try:
            if skip_reshape:
                _b, _nq = q.shape[0], q.shape[2]
            else:
                _b, _nq = q.shape[0], q.shape[1]
            _nk = k.shape[-2]
            _elem = 4 if (attn_precision == torch.float32) else q.element_size()
            _need = 3 * _b * heads * _nq * _nk * _elem
            _free = model_management.get_free_memory(q.device)
            if _need <= _free * 64:
                return original(q, k, v, heads, mask, attn_precision, skip_reshape,
                                skip_output_reshape, **kwargs)
        except Exception:
            pass

        attn_precision = get_attn_precision(attn_precision, q.dtype)
        if skip_reshape:
            b, _, _, dim_head = q.shape
        else:
            b, _, dim_head = q.shape
            dim_head //= heads
        scale = kwargs.get('scale', dim_head ** -0.5)

        if skip_reshape:
            if kwargs.get('enable_gqa', False):
                k, v = comfy.ops.repeat_kv_for_gqa(k, v, q.shape[-3], -3)
            q, k, v = map(lambda t: t.reshape(b * heads, -1, dim_head), (q, k, v))
        else:
            q, k, v = _reshape_qkv_to_heads(q, k, v, b, heads, dim_head, kwargs.get('enable_gqa', False))
            q, k, v = map(lambda t: t.permute(0, 2, 1, 3).reshape(b * heads, -1, dim_head).contiguous(), (q, k, v))

        upcast = attn_precision == torch.float32
        elem = 4 if upcast else q.element_size()
        if upcast:
            q, k, v = q.float(), k.float(), v.float()

        if mask is not None:
            bs = 1 if len(mask.shape) == 2 else mask.shape[0]
            mask = mask.reshape(bs, -1, mask.shape[-2], mask.shape[-1]).expand(b, heads, -1, -1).reshape(-1, mask.shape[-2], mask.shape[-1])

        free = model_management.get_free_memory(q.device)

        # Only take over when the shipped path would actually fail. End-to-end runs showed the
        # chunked path is slightly slower wherever the Q-split still fits (552 s vs 538 s total),
        # and it is the only thing that works where the Q-split raises.
        tensor_size = q.shape[0] * q.shape[1] * k.shape[1] * elem
        need = tensor_size * 3
        steps = 1
        if need > free:
            steps = 2 ** math.ceil(math.log2(need / free))
        if steps <= 64:
            return original(q, k, v, heads, mask, attn_precision, skip_reshape, skip_output_reshape, **kwargs)

        cq, ck = _pick_chunks(q.shape[1], k.shape[1], q.shape[0], elem, free)
        if os.environ.get('ATTENTION_KCHUNK_DEBUG') == '1':
            print(f'[attn-kchunk] nq={q.shape[1]} nk={k.shape[1]} bh={q.shape[0]} '
                  f'free={free/2**30:.1f}GiB -> chunks {cq}x{ck}')

        r = _chunked(q, k, v, scale, cq, ck, mask)
        if upcast:
            r = r.to(v.dtype if v.dtype != torch.float32 else torch.float16)

        del q, k, v
        if skip_output_reshape:
            return r.unsqueeze(0).reshape(b, heads, -1, dim_head)
        return (r.unsqueeze(0).reshape(b, heads, -1, dim_head)
                .permute(0, 2, 1, 3).reshape(b, -1, heads * dim_head))

    return attention_split_chunked


def _rebind_all(old_func, new_func):
    """ComfyUI does `from ... import optimized_attention`, so modules hold their own reference.

    Rebinding only comfy.ldm.modules.attention is not enough: comfy/ldm/wan/model.py captured the
    function at import time and would keep calling the original. Walk sys.modules and repoint every
    attribute that still refers to the old function object.
    """
    import sys

    names = ('optimized_attention', 'optimized_attention_masked', 'attention_split')
    rebound = []
    for module in list(sys.modules.values()):
        for name in names:
            try:
                if getattr(module, name, None) is old_func:
                    setattr(module, name, new_func)
                    rebound.append(f'{getattr(module, "__name__", "?")}.{name}')
            except Exception:
                continue
    return rebound


def install():
    global _installed, _original
    if _installed:
        return
    try:
        import comfy.model_management as mm
        from comfy.ldm.modules import attention as attn_mod
    except Exception:
        return   # imported outside ComfyUI, e.g. by the benchmark scripts

    # Whatever the flags selected (attention_split, attention_pytorch, ...) is what we wrap.
    # optimized_attention is decorated with @wrap_attn, which unwraps AttentionTensorContainer and
    # applies per-model overrides. Wrapping the decorated function would skip all of that, so wrap
    # the inner function (__wrapped__) and rebuild the decorator around it.
    current = attn_mod.optimized_attention
    inner = getattr(current, "__wrapped__", None)
    patched_inner = make_patched(inner if inner is not None else current, mm)

    wrap = getattr(attn_mod, "wrap_attn", None)
    if inner is not None and callable(wrap):
        new_fn = wrap(patched_inner)
        container_fn = getattr(current, "container_function", None)
        if container_fn is not None:
            try:
                new_fn.container_function = container_fn
            except Exception:
                pass
    else:
        new_fn = patched_inner

    _original = inner if inner is not None else current

    attn_mod.optimized_attention = new_fn
    attn_mod.attention_split = new_fn
    if getattr(attn_mod, 'optimized_attention_masked', None) is current:
        attn_mod.optimized_attention_masked = new_fn

    rebound = _rebind_all(current, new_fn)
    if os.environ.get('ATTENTION_KCHUNK_DEBUG') == '1':
        print(f'[attn-kchunk] wrapped {getattr(_original, "__name__", "?")}; rebound {len(rebound)} refs')
        for name in rebound:
            print(f'[attn-kchunk]   {name}')

    globals()['_rebound'] = rebound
    _installed = True


def uninstall():
    global _installed
    if not _installed:
        return
    from comfy.ldm.modules import attention as attn_mod
    attn_mod.attention_split = _original
    _installed = False


install()
