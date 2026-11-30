#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""h_adaptive: shared helpers.

Read-only reuse of bench/rq_frontier (fcommon) and bench/qb (qb_lib); nothing
outside bench/h_adaptive is modified.

Conventions
-----------
Rotation  R = H * D * P   (task notation), applied to a weight row w as
    w' = ((w H) * d) [:, p]        (H = orthonormal block Hadamard, |d|=1, p perm)
Online the activation needs  x' = P^T D H x  (H symmetric) = H, signs, perm.
A tensor is quantised along K in groups of G=32 after the rotation.

The quantiser used for the rotation search is the plain 4-bit asymmetric one
with a free fp16 (s,b) per group (5.0 bpw) - that is the "С‡РёСЃС‚С‹Р№ 4 Р±РёС‚" metric
the task asks for.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
RQ4 = BENCH / "rq4"
FRONTIER = BENCH / "rq_frontier"
QB = BENCH / "qb"
for p in (str(RQ4), str(RQ4 / "analysis"), str(RQ4 / "variants"),
          str(FRONTIER), str(QB)):
    if p not in sys.path:
        sys.path.insert(0, p)

import fcommon as F          # noqa: E402
import qb_lib as Q           # noqa: E402

G = 32
SBG = 8                      # groups per superblock (256 weights)
GGUF = F.GGUF
QWEN = F.QWEN
CACHE = HERE / "cache"

# ---------------------------------------------------------------- tensors ----
# name -> (n_rows_available_note, K, input-slot id)
# slot: 0 = attn qkv, 1 = attn output, 2 = ffn gate/up, 3 = ffn down, 4 = lm_head
GEMMA_SLOTS = {
    "token_embd.weight":        (256000, 2048, 4),
    "blk.0.attn_q.weight":      (2048, 2048, 0),
    "blk.0.attn_k.weight":      (256, 2048, 0),
    "blk.0.attn_v.weight":      (256, 2048, 0),
    "blk.0.attn_output.weight": (2048, 2048, 1),
    "blk.0.ffn_gate.weight":    (16384, 2048, 2),
    "blk.0.ffn_up.weight":      (16384, 2048, 2),
    "blk.10.ffn_down.weight":   (2048, 16384, 3),
}
QWEN_SLOTS = {
    "model.embed_tokens.weight":                (151936, 896, 4),
    "model.layers.0.self_attn.q_proj.weight":   (896, 896, 0),
    "model.layers.0.self_attn.k_proj.weight":   (128, 896, 0),
    "model.layers.0.self_attn.v_proj.weight":   (128, 896, 0),
    "model.layers.0.self_attn.o_proj.weight":   (896, 896, 1),
    "model.layers.10.mlp.gate_proj.weight":     (4864, 896, 2),
    "model.layers.10.mlp.up_proj.weight":       (4864, 896, 2),
    "model.layers.10.mlp.down_proj.weight":     (896, 4864, 3),
}


def load(tag: str, name: str, nrows: int) -> np.ndarray:
    """(nrows, K) float32, cached to .npy.  gemma = exact Q4_K dequant."""
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"{tag}_{name.replace('.', '_')}_{nrows}.npy"
    if f.exists():
        return np.load(f)
    if tag == "g":
        w = F.load_gemma(name, nrows)
    else:
        w = F.load_qwen(name, nrows)
    w = np.ascontiguousarray(w, np.float32)
    np.save(f, w)
    return w


# --------------------------------------------------------------- rotations ---
def fwht_block(X: np.ndarray, block: int) -> np.ndarray:
    """Orthonormal block-Hadamard along the last axis (block = power of two)."""
    n, K = X.shape
    if K % block or (block & (block - 1)):
        raise ValueError(f"block {block} illegal for K={K}")
    Y = np.array(X, dtype=np.float32, order="C", copy=True)
    y = Y.reshape(n * (K // block), block)
    h = 1
    while h < block:
        z = y.reshape(-1, block // (2 * h), 2, h)
        a = z[:, :, 0, :].copy()
        b = z[:, :, 1, :]
        z[:, :, 0, :] = a + b
        z[:, :, 1, :] = a - b
        h *= 2
    Y *= np.float32(1.0 / np.sqrt(block))
    return Y


def signs(seed: int, K: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.integers(0, 2, size=K).astype(np.float32) * 2.0 - 1.0)


def perm(seed: int, K: int) -> np.ndarray:
    rng = np.random.default_rng(seed * 1000003 + 17)
    return rng.permutation(K)


def rotate(Xh: np.ndarray, d: np.ndarray | None, p: np.ndarray | None) -> np.ndarray:
    """Xh = w H already computed; apply D then P: Y[:,j] = Xh[:,p[j]] * d[p[j]]."""
    if d is not None:
        Xh = Xh * d
    if p is not None:
        Xh = Xh[:, p]
    return np.ascontiguousarray(Xh, np.float32)


# -------------------------------------------------------------- quantisers ---
def _fit_asym1(W, bits, iters=3):
    """asym (s,b) per group, one start (min/max), float32.  Fast path."""
    qmax = float((1 << bits) - 1)
    lo = W.min(1)
    hi = W.max(1)
    s = (hi - lo) / qmax
    s = np.where(s > 0, s, np.float32(1e-8)).astype(np.float32)
    b = lo.astype(np.float32)
    for _ in range(iters):
        q = np.rint((W - b[:, None]) / s[:, None])
        np.clip(q, 0, qmax, out=q)
        qm = q.mean(1)
        wm = W.mean(1)
        dq = q - qm[:, None]
        dw = W - wm[:, None]
        den = (dq * dq).sum(1)
        s = np.where(den > 0, (dq * dw).sum(1) / np.maximum(den, 1e-30),
                     s).astype(np.float32)
        np.maximum(s, 1e-9, out=s)
        b = (wm - s * qm).astype(np.float32)
    q = np.rint((W - b[:, None]) / s[:, None])
    np.clip(q, 0, qmax, out=q)
    rec = q * s[:, None] + b[:, None]
    sse = ((W - rec) ** 2).sum(1)
    return sse, s, b, q


def qasym(W, bits=4, iters=3, starts=1):
    """4-bit asymmetric, free fp16 (s,b) per group.  -> sse/group, rel, s, b, q."""
    Wg = W.reshape(-1, G)
    qmax = float((1 << bits) - 1)
    lo, hi = Wg.min(1), Wg.max(1)
    wm = Wg.mean(1)
    scs = {1: (1.0,), 2: (1.0, 0.86), 3: (1.0, 0.92, 0.84)}[starts]
    sse_best = None
    for sc in scs:
        s = ((hi - lo) / qmax * sc).astype(np.float32)
        s = np.where(s > 0, s, np.float32(1e-8))
        b = lo.astype(np.float32)
        for _ in range(iters):
            q = np.rint((Wg - b[:, None]) / s[:, None])
            np.clip(q, 0, qmax, out=q)
            qm = q.mean(1)
            dq = q - qm[:, None]
            den = (dq * dq).sum(1)
            s = np.where(den > 0, (dq * (Wg - wm[:, None])).sum(1) /
                         np.maximum(den, 1e-30), s).astype(np.float32)
            np.maximum(s, 1e-9, out=s)
            b = (wm - s * qm).astype(np.float32)
        q = np.rint((Wg - b[:, None]) / s[:, None])
        np.clip(q, 0, qmax, out=q)
        sse = ((Wg - (q * s[:, None] + b[:, None])) ** 2).sum(1)
        if sse_best is None:
            sse_best, s_b, b_b, q_b = sse, s, b, q
        else:
            m = sse < sse_best
            m2 = m[:, None]
            sse_best = np.where(m, sse, sse_best)
            s_b = np.where(m, s, s_b)
            b_b = np.where(m, b, b_b)
            q_b = np.where(m2, q, q_b)
    sse, s, b, q = sse_best, s_b, b_b, q_b
    sd = np.clip(s, -65504, 65504).astype(np.float16).astype(np.float32)
    bd = np.clip(b, -65504, 65504).astype(np.float16).astype(np.float32)
    rec = q * sd[:, None] + bd[:, None]
    d = (Wg - rec).astype(np.float64)
    num = float((d * d).sum())
    den = float((Wg.astype(np.float64) ** 2).sum())
    return sse, float(np.sqrt(num / max(den, 1e-300))), sd, bd, q, num, den


def sse_rel(num: float, den: float) -> float:
    return float(np.sqrt(num / max(den, 1e-300)))


# ------------------------------------------------------------- centre code ---
def _enc_codes(v, bits, sb=SBG, signed=True):
    """int-code + fp16 anchor per superblock (QB style).  -> decoded [ng], bits/grp"""
    v = np.asarray(v, np.float64)
    ng = v.size
    nsb = ng // sb
    V = v[:nsb * sb].reshape(nsb, sb)
    qmax = float((1 << (bits - 1)) - 1) if signed else float((1 << bits) - 1)
    amax = np.abs(V).max(1) if signed else np.maximum(V.max(1), 0.0)
    base = (amax / qmax).astype(np.float16).astype(np.float32)
    base = np.where(np.isfinite(base) & (base > 0), base, 1.0)
    code = np.clip(np.rint(V / base[:, None]), -qmax if signed else 0.0, qmax)
    out = np.empty(ng, np.float64)
    out[:nsb * sb] = (code * base[:, None]).reshape(-1)
    out[nsb * sb:] = v[nsb * sb:]
    return out, bits + 16.0 / sb


def _fit_ab(Wg, bits, starts=(1.0, 0.92, 0.84), iters=6):
    """per-group LSQ for a bits-wide asymmetric grid, 3 starts (rq4 fit_groups
    form, generalised to any bit width).  -> s, b [np.float64]"""
    qmax = float((1 << bits) - 1)
    g = Wg.shape[0]
    lo = Wg.min(1).astype(np.float64)
    hi = Wg.max(1).astype(np.float64)
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    best_err = np.full(g, np.inf)
    best_s = np.ones(g)
    best_b = lo.copy()
    for f in starts:
        h = half * f
        s = np.maximum(2.0 * h / qmax, 1e-30)
        b = mid - h
        for _ in range(iters):
            q = np.rint((Wg - b[:, None]) / s[:, None])
            np.clip(q, 0, qmax, out=q)
            qm, wm = q.mean(1), Wg.mean(1)
            dq = q - qm[:, None]
            den = (dq * dq).sum(1)
            s = np.where(den > 0, (dq * (Wg - wm[:, None])).sum(1) /
                         np.maximum(den, 1e-30), s)
            s = np.maximum(s, 1e-30)
            b = wm - s * qm
        q = np.rint((Wg - b[:, None]) / s[:, None])
        np.clip(q, 0, qmax, out=q)
        err = ((Wg - (q * s[:, None] + b[:, None])) ** 2).sum(1)
        m = err < best_err
        best_err = np.where(m, err, best_err)
        best_s = np.where(m, s, best_s)
        best_b = np.where(m, b, best_b)
    return best_s, best_b


def _lsq_sc(w, d):
    """per-group LSQ for w ~ a*d + c."""
    n = d.shape[1]
    su = d.sum(1)
    suu = (d * d).sum(1)
    sw = w.sum(1)
    suw = (d * w).sum(1)
    det = n * suu - su * su
    ok = det > 1e-12 * np.maximum(n * suu, 1.0)
    a = np.where(ok, (n * suw - su * sw) / np.where(ok, det, 1.0), 0.0)
    c = (sw - a * su) / n
    return a, c


def _lsq_s_fixed_c(w, d, c):
    """per-group LSQ for w ~ a*d + c with c fixed."""
    den = (d * d).sum(1)
    a = (d * (w - c[:, None])).sum(1) / np.maximum(den, 1e-30)
    return a


def q_center(w, *, mode="code6", mu_mode=7.5, s_bits=6, c_bits=6, sb=SBG,
             iters=3, q0=None, n_weights=None, tbits=4, ntcent=16, bits=4):
    """Centred asymmetric grid w = s*(q - mu) + c, G=32, budgeted metadata.

    mode:
      'code6'   s and c as int codes + fp16 anchor per superblock  (6+6 = 4.5 bpw)
      'shared'  one fp16 c per superblock (shared by SBG groups)
      'cb'      4-bit index per group into a per-tensor table of 16 centres of
                t = c/s (fp16 table, cost included), s as int code + anchor
      'mean'    c as int code + anchor, mu = mean(q) computed from the codes
    Returns dict(rel, bpw, num, den, rec, sse, meta).
    """
    w = np.asarray(w, np.float64)
    ng, g = w.shape
    assert g == G
    qmax = float((1 << bits) - 1)
    if mu_mode is None:
        mu_mode = float((1 << (bits - 1)) - 0.5)
    n_w = float(n_weights if n_weights else ng * g)
    fixed_mu = mu_mode != "mean"
    mu = None
    if fixed_mu:
        mu = np.full(ng, float(mu_mode))

    def encode(s, c):
        """metadata -> (decoded s, effective b, bpw, meta)."""
        sd, b_s = _enc_codes(s, s_bits, sb, signed=False)
        sd = np.maximum(sd, 1e-9)
        if mode == "nocent":
            return sd, -sd * mu, float(bits) + b_s / G, dict(s=sd)
        if mode == "shared":
            n = (ng // sb) * sb
            c0 = c[:n].reshape(-1, sb).mean(1)
            cd = np.concatenate([np.repeat(c0, sb), c[n:]])
            c0d = np.clip(c0, -65504, 65504).astype(np.float16).astype(np.float32)
            cd = np.concatenate([np.repeat(c0d, sb),
                                 np.clip(c[n:], -65504, 65504).astype(np.float16)
                                 .astype(np.float32)])
            return (sd, cd - sd * mu, float(bits) + b_s / G + 16.0 / sb / G,
                    dict(s=sd, c=cd, c_sb=c0d))
        if mode == "cb":
            t = c / sd
            cent = np.quantile(t, np.linspace(0.03, 0.97, ntcent))
            for _ in range(10):
                idx = np.abs(t[:, None] - cent[None, :]).argmin(1)
                for j in range(ntcent):
                    m = idx == j
                    if m.any():
                        cent[j] = t[m].mean()
            idx = np.abs(t[:, None] - cent[None, :]).argmin(1)
            tq = np.clip(cent[idx], -65504, 65504).astype(np.float16).astype(np.float32)
            cd = tq * sd
            bpw = float(bits) + b_s / G + tbits / G + ntcent * 16.0 / n_w
            return (sd, cd - sd * mu, bpw,
                    dict(s=sd, c=cd, ttab=np.asarray(cent, np.float32),
                         idx=idx.astype(np.uint8), tbits=tbits, ntcent=ntcent))
        cd, b_c = _enc_codes(c, c_bits, sb, signed=True)
        return sd, cd - sd * mu, float(bits) + (b_s + b_c) / G, dict(s=sd, c=cd)

    # ---- fit
    if fixed_mu and mode in ("code6", "cb"):
        # free (s,b) fit with 3 starts (same fit as the plain asym quantiser),
        # then the centred parametrisation c = b + mu*s
        s0, b0 = Q.fit_sb(w.astype(np.float32)) if bits == 4 else _fit_ab(w, bits)
        s = np.maximum(np.asarray(s0, np.float64), 1e-12)
        c = np.asarray(b0, np.float64) + s * mu
        q = np.clip(np.rint((w - c[:, None]) / s[:, None] + mu[:, None]), 0, qmax)
        for _ in range(2):        # refine against the *decoded* metadata
            sd, beff, bpw, meta = encode(s, c)
            q = np.clip(np.rint((w - beff[:, None]) / sd[:, None]), 0, qmax)
            s, c = _lsq_sc(w, q - mu[:, None])
            s = np.maximum(s, 1e-12)
    elif mode == "mean":
        s0, b0 = Q.fit_sb(w.astype(np.float32)) if bits == 4 else _fit_ab(w, bits)
        s = np.maximum(np.asarray(s0, np.float64), 1e-12)
        b0 = np.asarray(b0, np.float64)
        q = np.clip(np.rint((w - b0[:, None]) / s[:, None]), 0, qmax)
        mu = q.mean(1)
        c = b0 + s * mu
        for _ in range(iters):
            q = np.clip(np.rint((w - c[:, None]) / s[:, None] + mu[:, None]), 0, qmax)
            mu = q.mean(1)
            s, c = _lsq_sc(w, q - mu[:, None])
            s = np.maximum(s, 1e-12)
    else:                          # shared / nocent: joint fit from a 4-bit fit
        mu = np.full(ng, float(mu_mode))
        if mode == "nocent":
            s = np.maximum(np.asarray(F.fit_sym_half(w.astype(np.float32), bits),
                                      np.float64), 1e-12)
            c = np.zeros(ng)
            q = np.clip(np.rint(w / s[:, None] + mu[:, None]), 0, qmax)
        else:
            s, b = Q.fit_sb(w.astype(np.float32))
            s = np.maximum(np.asarray(s, np.float64), 1e-12)
            b = np.asarray(b, np.float64)
            q = np.clip(np.rint((w - b[:, None]) / s[:, None]), 0, qmax)
            c = b + s * mu
            n = (ng // sb) * sb
            for _ in range(iters):
                q = np.clip(np.rint((w - c[:, None]) / s[:, None] + mu[:, None]), 0, qmax)
                d = q - mu[:, None]
                s = np.maximum(_lsq_s_fixed_c(w, d, c), 1e-12)
                if mode == "shared":
                    res = w - s[:, None] * d
                    c0 = res[:n].reshape(-1, sb * G).mean(1)
                    c = np.concatenate([np.repeat(c0, sb), c[n:]])
    sd, beff, bpw, meta = encode(s, c)
    # ---- final codes against decoded metadata
    q = np.clip(np.rint((w - beff[:, None]) / sd[:, None]), 0, qmax)
    rec = q * sd[:, None] + beff[:, None]
    d = w - rec
    sse = (d * d).sum(1)
    num = float(sse.sum())
    den = float((w ** 2).sum())
    return dict(rel=sse_rel(num, den), bpw=bpw, num=num, den=den, rec=rec,
                sse=sse, q=q, s=sd, b=beff, meta=meta)


# ----------------------------------------------------------------- metrics ---
def frac3(W):
    Wg = W.reshape(-1, G)
    rms = np.sqrt((Wg.astype(np.float64) ** 2).mean(1))
    mx = np.abs(Wg).max(1).astype(np.float64)
    r = mx / np.maximum(rms, 1e-30)
    return float((r > 3).mean()), float((r > 5).mean()), float(np.median(r))


def kurt(W):
    return F.kurt(W)


def pooled(pairs):
    num = sum(p[0] for p in pairs)
    den = sum(p[1] for p in pairs)
    return sse_rel(num, den)


def log_open(path):
    LOG = []

    def log(s=""):
        print(s, flush=True)
        LOG.append(s)

    def save():
        Path(path).write_text("\n".join(LOG), encoding="utf-8")

    return log, save
