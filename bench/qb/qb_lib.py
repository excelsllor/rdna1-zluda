#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""QB: общая библиотека анализа метаданных (CPU).

Формат (схема QB): группа = 32 веса, код q ∈ [0,15] (4 бита), метаданные на
группу = две целочисленные величины (s и b, либо s и c) по `bits` бит на
величину, плюс один fp16-опорный уровень на суперблок (по умолчанию 256 весов =
8 групп) на каждую величину:

    bpw = 4 + (bits_s + bits_b)/32 + 2*16/SB/32

Два пути:
  REPACK  — берём настоящие (s0,b0) из Q4_K-блоков и перекодируем их в схему
            (истина = w = q0*s0+b0, ошибка = добавка к 4-битной базе).  Это
            сценарий «репак из Q4_K»: QB-88 даёт 1.53e-2 (в отчёте 1.58e-2).
  FIT     — фитим (s,b) из весов (для Qwen fp16 и для «честного» квантования с
            нуля).  На данных, лежащих точно на сетке Q4_K, фит даёт штраф
            ~3.2e-2 (локальный минимум), поэтому REPACK и FIT сравниваем только
            внутри себя.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\Ai_Progs\Zluda")
sys.path.insert(0, str(ROOT / "bench" / "rq4"))
import rq4_requant as R  # noqa: E402

G = 32
SBG = 8
GGUF = r"D:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf"
QWEN = r"D:\models_llm\Qwen2.5-0.5B-Instruct"

GEMMA_T = ["token_embd.weight", "blk.0.ffn_gate.weight", "blk.10.ffn_down.weight",
           "blk.0.attn_q.weight", "blk.5.attn_v.weight", "blk.17.ffn_down.weight"]
QWEN_T = ["model.embed_tokens.weight", "model.layers.10.mlp.gate_proj.weight",
          "model.layers.10.mlp.down_proj.weight", "model.layers.0.self_attn.q_proj.weight"]


# ---------------------------------------------------------------- загрузка ---
def gemma_tensors(nrows=256, names=None):
    """-> dict name -> (w [ng,32] fp32, q0, s0, b0, K). w — точный деквант Q4_K."""
    srcs, _ = R.open_gguf(Path(GGUF))
    by = {t.name: t for t in srcs}
    out = {}
    for nm in (names or GEMMA_T):
        t = by.get(nm)
        if t is None or t.dtype != "Q4_K":
            continue
        q, s, b = R.parse_q4_k(np.asarray(t.raw(0, nrows)))
        q = q.reshape(-1, G).astype(np.uint8)
        s = s.reshape(-1).astype(np.float32)
        b = b.reshape(-1).astype(np.float32)
        w = q.astype(np.float32) * s[:, None] + b[:, None]
        out[nm] = (np.ascontiguousarray(w), q, s, b, int(t.K))
    return out


def qwen_tensors(nrows=256, names=None):
    """-> dict name -> (w [ng,32] fp32 — истина fp16, K, nrows)."""
    srcs, _ = R.open_safetensors(Path(QWEN))
    by = {t.name: t for t in srcs}
    out = {}
    for nm in (names or QWEN_T):
        t = by.get(nm)
        if t is None or t.dtype not in ("F16", "BF16", "F32"):
            continue
        nr = min(nrows, t.n_rows)
        W = np.ascontiguousarray(t.rows(0, nr), dtype=np.float32)
        K = W.shape[1]
        out[nm] = (np.ascontiguousarray(W.reshape(-1, G)), K, nr)
    return out


# ------------------------------------------------------------------- фит ------
def fit_sb(w, m=None, iters=6):
    s, b = R.fit_groups(w, m, iters, R.DEFAULT_STARTS)
    return np.asarray(s, np.float64), np.asarray(b, np.float64)


def ls2(u, w, m=None):
    """Взвешенный МНК для w ≈ a*u + c по каждой группе. -> a, c [g]."""
    if m is None:
        su = u.sum(1); suu = (u * u).sum(1); sw = w.sum(1); suw = (u * w).sum(1)
        sm = np.full(u.shape[0], float(u.shape[1]))
    else:
        su = (m * u).sum(1); suu = (m * u * u).sum(1); sw = (m * w).sum(1)
        suw = (m * u * w).sum(1); sm = m.sum(1)
    det = sm * suu - su * su
    ok = det > 1e-12 * np.maximum(sm * suu, 1.0)
    a = np.where(ok, (sm * suw - su * sw) / np.where(ok, det, 1.0), 0.0)
    c = (sw - a * su) / sm
    return a, c


def q_of(w, s, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        q = (w - b[:, None]) / np.maximum(s, 1e-30)[:, None]
    q = np.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(np.rint(q), 0, 15).astype(np.uint8)


# --------------------------------------------------- кодировщик метаданных ----
def enc(v, bits, sb=SBG, signed=True, alpha=1.0):
    """fp16-опора на суперблок + `bits`-битный целый код на группу.

    signed=False — беззнаковый код (для s>0: шаг вдвое мельче при том же bpw).
    alpha       — множитель шага сетки (alpha<1 => клиппинг хвоста).
    -> (v_decoded [ng], bits_per_group)
    """
    v = np.asarray(v, np.float64)
    ng = v.size
    nsb = ng // sb
    V = v[:nsb * sb].reshape(nsb, sb)
    qmax = float((1 << (bits - 1)) - 1) if signed else float((1 << bits) - 1)
    amax = np.abs(V).max(1) if signed else np.maximum(V.max(1), 0.0)
    base = (amax / (qmax * alpha)).astype(np.float16).astype(np.float32)
    base = np.where(np.isfinite(base) & (base > 0), base, 1.0)
    code = np.clip(np.rint(V / base[:, None]), -qmax if signed else 0.0, qmax)
    out = np.empty(ng, np.float64)
    out[:nsb * sb] = (code * base[:, None]).reshape(-1)
    out[nsb * sb:] = v[nsb * sb:]
    return out, bits + 16.0 / sb


def bpw(bits_s, bits_b, sb=SBG):
    return 4.0 + (bits_s + bits_b) / float(G) + 2.0 * 16.0 / sb / G


# ---------------------------------------------------------------- метрики -----
def rel(w, rec, m=None):
    d = (np.asarray(w, np.float64) - np.asarray(rec, np.float64))
    if m is None:
        return float(np.sqrt((d * d).sum() / (np.asarray(w, np.float64) ** 2).sum()))
    return float(np.sqrt((d * d * m).sum() / (m * np.asarray(w, np.float64) ** 2).sum()))


def pooled(pairs):
    """pairs: list of (w, rec) / (w, rec, m) -> (pooled rel_rmse, mean rel_rmse)."""
    num = den = 0.0
    vals = []
    for e in pairs:
        w, rec = e[0], e[1]
        m = e[2] if len(e) > 2 else None
        d = (np.asarray(w, np.float64) - np.asarray(rec, np.float64))
        if m is None:
            num += float((d * d).sum()); den += float((np.asarray(w, np.float64) ** 2).sum())
            vals.append(float(np.sqrt((d * d).sum() / (np.asarray(w, np.float64) ** 2).sum())))
        else:
            num += float((d * d * m).sum())
            den += float((m * np.asarray(w, np.float64) ** 2).sum())
            vals.append(float(np.sqrt((d * d * m).sum() /
                                      (m * np.asarray(w, np.float64) ** 2).sum())))
    return float(np.sqrt(num / den)), float(np.mean(vals))


# ------------------------------------------------------- основной прогон ------
def run_scheme(w, *, bits_s, bits_b, center=None, sb=SBG, signed_s=False,
               s_in=None, b_in=None, q0=None, q_recompute=True, iters=0,
               alpha=1.0, s_alpha=None, b_alpha=None, m=None, quant_iters=6,
               b_mag=False):
    """Прогон одной схемы метаданных.

    center: None    — метаданные (s, b):        w = s*q + b
            7.5     — метаданные (s, c):        w = s*(q-7.5) + c,  c = b + 7.5 s
            'mean'  — метаданные (s, c):        w = s*(q-mu_g) + c, mu_g = mean(q)
            (mu_g считается из самих кодов — 0 дополнительных бит)

    s_in/b_in: если заданы — это «истинные» s,b (например из Q4_K-блоков),
               кодируются без фита (путь REPACK).  Иначе — фит МНК (путь FIT).
    q_recompute: пересчитывать q по декодированным метаданным (иначе q0).
    iters: число чередований «пересчёт q -> МНК-рефит (s,b) -> кодирование».
    """
    w = np.asarray(w, np.float64)
    ng, gn = w.shape
    assert gn == G
    if s_alpha is None:
        s_alpha = alpha
    if b_alpha is None:
        b_alpha = alpha
    m32 = None if m is None else np.ascontiguousarray(m, np.float32)

    if s_in is not None:
        s_c = np.asarray(s_in, np.float64).copy()
        b_c = np.asarray(b_in, np.float64).copy()
        q = q0.copy() if q0 is not None else q_of(w, s_c, b_c)
    else:
        s_c, b_c = fit_sb(w.astype(np.float32), m32, quant_iters)
        q = q_of(w, s_c, b_c)

    if center is None:
        s_d, _ = enc(s_c, bits_s, sb, signed_s, s_alpha)
        b_d, _ = enc(np.abs(b_c) if b_mag else b_c, bits_b, sb,
                     not b_mag, b_alpha)
        if b_mag:
            b_d = -np.abs(b_d)          # общий знак несёт fp16-опора db
        q = q_of(w, s_d, b_d) if q_recompute else np.asarray(q0 if q0 is not None else q)
        for _ in range(iters):
            s_c, b_c = ls2(q.astype(np.float64), w, m)
            s_d, _ = enc(s_c, bits_s, sb, signed_s, s_alpha)
            b_d, _ = enc(np.abs(b_c) if b_mag else b_c, bits_b, sb, not b_mag, b_alpha)
            if b_mag:
                b_d = -np.abs(b_d)
            if q_recompute:
                q = q_of(w, s_d, b_d)
        rec = q.astype(np.float64) * s_d[:, None] + b_d[:, None]
        return dict(rel=rel(w, rec, m), bpw=bpw(bits_s, bits_b, sb), s_d=s_d, b_d=b_d,
                    q=q.astype(np.uint8), rec=rec)

    # ---- центрированные параметризации
    if center == "mean":
        mu = q.mean(1, keepdims=True)
        c_c = (w - s_c[:, None] * (q - mu)).mean(1) if s_in is not None else None
    else:
        mu = np.full((ng, 1), float(center))
        c_c = b_c + s_c * float(center) if s_in is not None else None
    if c_c is None:
        c_c = (w - s_c[:, None] * (q - mu)).mean(1)
    s_d, _ = enc(s_c, bits_s, sb, signed_s, s_alpha)
    c_d, _ = enc(c_c, bits_b, sb, True, b_alpha)
    b_eff = c_d[:, None] - s_d[:, None] * mu
    if q_recompute:
        q = q_of(w, s_d, b_eff[:, 0])
    for _ in range(iters):
        mu = q.mean(1, keepdims=True) if center == "mean" else mu
        s_c, c_c = ls2(q - mu, w, m)
        s_d, _ = enc(s_c, bits_s, sb, signed_s, s_alpha)
        c_d, _ = enc(c_c, bits_b, sb, True, b_alpha)
        b_eff = c_d[:, None] - s_d[:, None] * mu
        if q_recompute:
            q = q_of(w, s_d, b_eff[:, 0])
    rec = q.astype(np.float64) * s_d[:, None] + b_eff
    return dict(rel=rel(w, rec, m), bpw=bpw(bits_s, bits_b, sb), s_d=s_d, b_d=b_eff[:, 0],
                q=q.astype(np.uint8), rec=rec, c_d=c_d, mu=mu[:, 0])


def spread(v, sb=SBG):
    """Разброс v внутри суперблока: (median, p95, max) отношений max/min."""
    v = np.asarray(v, np.float64)
    V = v[:v.size // sb * sb].reshape(-1, sb)
    r = V.max(1) / np.maximum(V.min(1), 1e-30)
    return float(np.median(r)), float(np.percentile(r, 95)), float(r.max())


def mk_entries(d, mode="repack"):
    """-> dict name -> dict(w, q0, s0, b0) для прогонов."""
    out = {}
    for nm, v in d.items():
        out[nm] = dict(w=v[0], q0=v[1], s0=v[2], b0=v[3], K=v[4])
    return out
