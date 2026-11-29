"""Checkpoint loaders for GPTQ / AWQ int4 models (audit P1).

Builds on the layout helpers in zluda_ops.quant (unpack_gptq_int4 /
unpack_awq_int4, verified against vLLM's reference pack_rows/pack_cols/awq_pack).
The loader dequantizes the quantized Linear weights into fp16 and installs them
into an HF-style model (weights are transposed to torch's (out, in) layout).

Supported extras:
  * groupwise scales/zeros (group_size from quantization_config);
  * GPTQ act-order via g_idx (per-input-row group index);
  * AWQ with the standard 8-column interleave and qzeros offset (zero_offset=1).

Usage:
    from zluda_ops.quant_loader import load_gptq_state_dict
    report = load_gptq_state_dict(model, state_dict, group_size=128)

RAM note: dequantizes on CPU into fp16 parameters; for a 7B int4 checkpoint this
needs ~14 GB host RAM during load, but the model then occupies ~3.5 GB on the GPU.
"""

import torch

from . import quant as _q


def _expand_group(v, g_idx, k, n):
    """v: (groups, n) -> (k, n), using g_idx if given else contiguous groups."""
    if g_idx is None:
        return v.repeat_interleave(k // v.shape[0], dim=0)
    if g_idx.numel() != k:
        raise ValueError(f"g_idx must have {k} entries, got {g_idx.numel()}")
    return v.index_select(0, g_idx.to(torch.long))


def dequantize_gptq(qweight, scales, qzeros=None, g_idx=None,
                    group_size=128, in_features=None, out_features=None):
    """GPTQ int4 -> fp16 weight in torch Linear layout (out_features, in_features)."""
    w_in_out = _q.unpack_gptq_int4(
        qweight, scales, qzeros=qzeros, in_features=in_features,
        out_features=out_features, group_size=group_size)
    k = w_in_out.shape[0]
    n = w_in_out.shape[1]
    if g_idx is not None:
        # unpack_* already applied contiguous groups; rebuild with act-order maps
        q = _q._unpack_rows(qweight, 4, k).to(torch.float32)
        zeros = (_q._unpack_cols(qzeros, 4, n).to(torch.float32) + 1
                 if qzeros is not None
                 else torch.full((k // group_size, n), 8.0))
        zeros = _expand_group(zeros, g_idx, k, n)
        sc = _expand_group(scales.float(), g_idx, k, n)
        w_in_out = ((q - zeros) * sc).to(torch.float16)
    return w_in_out.t().contiguous()


def dequantize_awq(qweight, scales, qzeros=None, g_idx=None,
                   group_size=128, in_features=None, out_features=None):
    """AWQ int4 -> fp16 weight in torch Linear layout (out_features, in_features)."""
    w_in_out = _q.unpack_awq_int4(
        qweight, scales, qzeros=qzeros, in_features=in_features,
        out_features=out_features, group_size=group_size)
    return w_in_out.t().contiguous()


def _load_quantized(model, state_dict, kind, group_size, zero_offset=1):
    """Shared implementation: replace quantized Linear weights in place."""
    consumed = set()
    report = {"kind": kind, "group_size": group_size, "layers": 0, "skipped": []}
    for name, module in model.named_modules():
        prefix = f"{name}." if name else ""
        qw_key = prefix + "qweight"
        if qw_key not in state_dict:
            continue
        qweight = state_dict[qw_key]
        scales = state_dict.get(prefix + "scales")
        if scales is None:
            report["skipped"].append(f"{name}: missing scales")
            continue
        qzeros = state_dict.get(prefix + "qzeros")
        g_idx = state_dict.get(prefix + "g_idx")
        # GPTQ packs as (in/8, out) with g_idx; AWQ as (in, out/8).
        if kind == "gptq":
            in_f = qweight.shape[0] * 8
            out_f = qweight.shape[1]
        else:
            in_f = qweight.shape[0]
            out_f = qweight.shape[1] * 8
        try:
            if kind == "gptq":
                w = dequantize_gptq(qweight, scales, qzeros, g_idx,
                                    group_size, in_f, out_f)
            else:
                w = dequantize_awq(qweight, scales, qzeros, g_idx,
                                   group_size, in_f, out_f)
        except Exception as exc:  # noqa: BLE001
            report["skipped"].append(f"{name}: {type(exc).__name__}: {exc}")
            continue
        if hasattr(module, "weight"):
            module.weight = torch.nn.Parameter(w, requires_grad=False)
        else:
            setattr(module, "weight", torch.nn.Parameter(w, requires_grad=False))
        for suffix in ("qweight", "qzeros", "scales", "g_idx"):
            consumed.add(prefix + suffix)
        report["layers"] += 1
    for key in consumed:
        state_dict.pop(key, None)
    return report


def load_gptq_state_dict(model, state_dict, group_size=128):
    return _load_quantized(model, state_dict, "gptq", group_size)


def load_awq_state_dict(model, state_dict, group_size=128):
    return _load_quantized(model, state_dict, "awq", group_size)


def loader_selftest():
    """CPU round-trip: build synthetic GPTQ/AWQ checkpoints and load them."""
    torch.manual_seed(0)
    in_f, out_f, group = 256, 128, 128

    def make_model():
        return torch.nn.Sequential(torch.nn.Linear(in_f, out_f),
                                   torch.nn.Linear(out_f, out_f))

    # --- GPTQ (uint4b8, pack_rows, no act-order) ---
    w = torch.randn(out_f, in_f) * 0.05
    g = w.reshape(out_f, in_f // group, group)
    scale = g.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7.0
    q_signed = torch.round(g / scale).clamp(-8, 7).to(torch.int32).reshape(out_f, in_f)
    stored = (q_signed + 8).t().contiguous()
    qw = _q._pack_rows_ref(stored)
    sc = scale.reshape(out_f, in_f // group).t().contiguous()
    sd = {"0.qweight": qw, "0.scales": sc,
          "0.bias": torch.zeros(out_f)}
    m = make_model()
    rep = load_gptq_state_dict(m, sd, group_size=group)
    ref = q_signed.reshape(out_f, in_f // group, group).float() * scale
    err_gptq = float((m[0].weight.float() - ref.reshape(out_f, in_f)).abs().max())

    # --- AWQ (interleaved columns, zero_offset=1) ---
    zp = 8
    q_awq = (torch.round(w.reshape(out_f, in_f // group, group) / scale) + zp)
    q_awq = q_awq.clamp(0, 15).to(torch.int32).reshape(out_f, in_f).t()
    inter = q_awq.reshape(in_f, out_f // 8, 8)[:, :, _q._AWQ_INTERLEAVE]
    inter = inter.reshape(in_f, out_f)
    qw_awq = _q._pack_cols_ref(inter)
    zeros = torch.full((in_f // group, out_f // 8, 8), zp - 1, dtype=torch.int32)
    qz = _q._pack_cols_ref(zeros.reshape(in_f // group, out_f))
    sd2 = {"0.qweight": qw_awq, "0.qzeros": qz, "0.scales": sc}
    m2 = make_model()
    rep2 = load_awq_state_dict(m2, sd2, group_size=group)
    ref_awq = ((q_awq.t().reshape(out_f, in_f // group, group) - zp).float() * scale)
    err_awq = float((m2[0].weight.float() - ref_awq.reshape(out_f, in_f)).abs().max())
    return {"gptq_err": round(err_gptq, 5), "awq_err": round(err_awq, 5),
            "gptq_layers": rep["layers"], "awq_layers": rep2["layers"],
            "gptq_skipped": rep["skipped"] + rep2["skipped"]}


__all__ = ["dequantize_gptq", "dequantize_awq", "load_gptq_state_dict",
           "load_awq_state_dict", "loader_selftest"]
