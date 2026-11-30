#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""QB-I: неявный центр (implicit centre) — библиотека.

Формат: группа = 32 веса, код q ∈ [0,15] (4 бита), НА ГРУППУ: bits_s бит на
масштаб s и bits_b бит на смещение c (код на общей fp16-опоре суперблока 256):

    bpw = 4 + (bits_s + bits_b)/32 + 2*16/256/32

Модель декодера:
    (а) свободный bias:   w = s*q + b                (нецентрированный, QB-56)
    (б) хранимый mean:    w = s*(q - mean(q)) + c    (mean(q) считается из кодов)
    (7.5/c0) фикс. центр: w = s*(q - c0) + c         (центр — константа кодера)
    (в) НЕЯВНЫЙ центр:    w = s*(q - c0) + c   ПЛЮС ограничение Sum(q) = 32*c0.
        Тогда mean(q) = c0 по построению, c = mean(w) (мало), и метаданных
        центра НЕТ (0 бит), а декодеру не нужны 32 сложения: c0 — константа
        (аргумент ядра), т.к. Sum(q) = 32*c0 выполняется на этапе кодирования.

Солвер ограничения: при фиксированных (s,c) задача
    min Sum_i (w_i - s(q_i-c0) - c)^2   s.t.  Sum q_i = T,  q_i ∈ {0..15}
сепарабельно-выпуклая по q, поэтому точный минимум = жадный набор самых
дешёвых маргинальных шагов от безусловного оптимума (rint).  Это и есть
«неявный центр»: коды подбираются так, чтобы их среднее было ровно c0.

Всё остальное (загрузка gemma Q4_K / Qwen fp16, enc(), метрики, эталонные
run_scheme) скопировано из bench/qb/qb_lib.py, чтобы числа были сравнимы
бит-в-бит с уже измеренными (QB-88 = 1.537e-2, 6+6 = 0, 6+4 = 6.920e-2,
6+4+mean = 1.150e-2).  Чужой код не правится.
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

# базовый набор (как в bench/qb): даёт 4 тензора / 5.77M весов
GEMMA_T = ["token_embd.weight", "blk.0.ffn_gate.weight", "blk.10.ffn_down.weight",
           "blk.0.attn_q.weight", "blk.5.attn_v.weight", "blk.17.ffn_down.weight"]
# расширенный набор для свипа c0 (все Q4_K)
GEMMA_WIDE = ["token_embd.weight", "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight",
              "blk.0.ffn_down.weight" if False else "blk.10.ffn_down.weight",
              "blk.0.attn_q.weight", "blk.0.attn_output.weight", "blk.17.attn_q.weight"]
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
    """fp16-опора на суперблок + `bits`-битный целый код на группу."""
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


def enc_tensor(v, bits, signed=True, alpha=1.0):
    """fp16-опора ОДНА НА ТЕНЗОР (для бюджета 4.25 bpw: 8 Б/256 без fp16-пары)."""
    v = np.asarray(v, np.float64)
    qmax = float((1 << (bits - 1)) - 1) if signed else float((1 << bits) - 1)
    amax = float(np.abs(v).max()) if signed else float(max(v.max(), 0.0))
    base = float(np.float16(amax / (qmax * alpha)))
    if not np.isfinite(base) or base <= 0:
        base = 1.0
    code = np.clip(np.rint(v / base), -qmax if signed else 0.0, qmax)
    return code * base, bits


def bpw(bits_s, bits_b, sb=SBG, bases=True):
    b = 4.0 + (bits_s + bits_b) / float(G)
    if bases:
        b += 2.0 * 16.0 / sb / G
    return b


# ---------------------------------------------------------------- метрики -----
def rel(w, rec, m=None):
    d = (np.asarray(w, np.float64) - np.asarray(rec, np.float64))
    if m is None:
        return float(np.sqrt((d * d).sum() / (np.asarray(w, np.float64) ** 2).sum()))
    return float(np.sqrt((d * d * m).sum() / (m * np.asarray(w, np.float64) ** 2).sum()))


def pooled(pairs):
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


# ---------------------------------------------------- эталон (из qb_lib) ------
def run_scheme(w, *, bits_s, bits_b, center=None, sb=SBG, signed_s=False,
               s_in=None, b_in=None, q0=None, q_recompute=True, iters=0,
               alpha=1.0, s_alpha=None, b_alpha=None, m=None, quant_iters=6,
               b_mag=False):
    """Точная копия qb_lib.run_scheme (нужна для бит-в-бит сравнения с bench/qb)."""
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
        b_d, _ = enc(np.abs(b_c) if b_mag else b_c, bits_b, sb, not b_mag, b_alpha)
        if b_mag:
            b_d = -np.abs(b_d)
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


# ================================================ НЕЯВНЫЙ ЦЕНТР: СОЛВЕР ======
def q_sum_constrained(x, T, tol=0.0, stats=False, bisect=22):
    """min Sum (q-x)^2 по q ∈ {0..15}^32 при |Sum q - T| <= 32*tol.

    Точное решение (сепарабельно-выпуклая задача по q).  Оптимум при
    ограничении на сумму = сдвиг всех целей на общий delta и добавка нескольких
    самых дешёвых маргинальных шагов:
      1) биссекция по delta (монотонно: Sum убывает с delta);
      2) добивка жадными шагами (маргинальная стоимость (k±1-x)^2-(k-x)^2
         растёт с числом шагов => жадность точна).
    -> q uint8 [ng,32]  (+ статистика, если stats=True)
    """
    x = np.asarray(x, np.float64)
    ng, gn = x.shape
    win = int(np.floor(32 * tol + 1e-9))

    # --- 1. биссекция по сдвигу delta (на группу)
    lo = np.full(ng, -2.0)
    hi = np.full(ng, 2.0)
    for _ in range(bisect):
        mid = 0.5 * (lo + hi)
        S = np.clip(np.rint(x - mid[:, None]), 0, 15).sum(1)
        over = S > T                     # слишком много -> нужен больший delta
        lo = np.where(over, mid, lo)
        hi = np.where(over, hi, mid)
    ka = np.clip(np.rint(x - lo[:, None]), 0, 15)
    kb = np.clip(np.rint(x - hi[:, None]), 0, 15)
    Sa, Sb = ka.sum(1), kb.sum(1)
    pick_b = (np.abs(Sb - T) < np.abs(Sa - T))
    k = np.where(pick_b[:, None], kb, ka)
    S = np.where(pick_b, Sb, Sa)

    # --- 2. жадная добивка до окна допуска
    d = np.rint(T - S).astype(np.int64)
    need = np.sign(d) * np.maximum(np.abs(d) - win, 0)
    nforced0 = np.abs(d).copy()
    if np.any(need):
        dirn = np.sign(need)
        todo = np.abs(need).astype(np.int64)
        kf = k.astype(np.int16)
        for _ in range(int(todo.max())):
            act = todo > 0
            if not act.any():
                break
            kd = kf + dirn[:, None]
            ok = act[:, None] & (kd >= 0) & (kd <= 15)
            cost = (kd - x) ** 2 - (kf - x) ** 2
            cost = np.where(ok, cost, np.inf)
            i = np.argmin(cost, 1)
            rows = np.nonzero(act)[0]
            kf[rows, i[rows]] += dirn[rows]
            todo[rows] -= 1
        k = kf.astype(np.float64)
    q = k.astype(np.uint8)
    if not stats:
        return q
    # «цена ограничения» в шагах кода: сколько кодов пришлось сдвинуть и насколько
    qfree = np.clip(np.rint(x), 0, 15)
    nforced = (q.astype(np.int16) - qfree.astype(np.int16))
    return q, dict(nshift=float(np.mean(nforced != 0)),
                   mean_abs_shift=float(np.mean(np.abs(nforced))),
                   sum_dev=float(np.mean(np.abs(q.sum(1) - T))),
                   start_dev=float(np.mean(np.abs(nforced0))))


def _quant_pair(s, c, bits_s, bits_c, sb, c_exact, s_alpha, c_alpha, tensor_base):
    if tensor_base:
        s_d, _ = enc_tensor(s, bits_s, signed=False, alpha=s_alpha)
        c_d, _ = (c, 0) if c_exact else enc_tensor(c, bits_c, signed=True, alpha=c_alpha)
    else:
        s_d, _ = enc(s, bits_s, sb, False, s_alpha)
        c_d, _ = (c, 0) if c_exact else enc(c, bits_c, sb, True, c_alpha)
    s_d = np.where(np.abs(s_d) > 1e-30, s_d, 1e-30)
    return s_d, c_d


def fit_implicit(w, bits_s=6, bits_c=4, c0=7.5, tol=0.0, iters=3, sb=SBG,
                 c_exact=False, s_alpha=1.0, c_alpha=1.0, tensor_base=False,
                 q_init=None, s_init=None, c_init=None):
    """Неявный центр: Sum(q) = 32*c0 (в окне 32*tol), метаданных центра 0 бит.

    w [ng,32].  Возвращает dict(rel, rec, q, s_d, c_d, sum_dev, bpw).
    """
    w = np.asarray(w, np.float64)
    ng, gn = w.shape
    assert gn == G
    T = 32.0 * float(c0)
    if s_init is not None:
        s_c = np.asarray(s_init, np.float64).copy()
        c_c = (np.asarray(c_init, np.float64).copy() if c_init is not None
               else np.asarray(s_init, np.float64) * float(c0))
    else:
        s_c, b_c = fit_sb(w.astype(np.float32), None, 6)
        s_c = np.asarray(s_c, np.float64)
        c_c = b_c + s_c * float(c0)
    s_d, c_d = _quant_pair(s_c, c_c, bits_s, bits_c, sb, c_exact, s_alpha, c_alpha, tensor_base)
    s_d = np.maximum(np.abs(s_d), 1e-30) * np.sign(np.where(s_d == 0, 1.0, s_d))
    q = None
    for _ in range(max(iters, 1)):
        q = q_sum_constrained((w - c_d[:, None]) / s_d[:, None] + float(c0), T, tol)
        s_c, c_c = ls2(q.astype(np.float64) - float(c0), w)
        s_c = np.maximum(s_c, 1e-30)
        s_d, c_d = _quant_pair(s_c, c_c, bits_s, bits_c, sb, c_exact, s_alpha, c_alpha,
                               tensor_base)
    q, st = q_sum_constrained((w - c_d[:, None]) / s_d[:, None] + float(c0), T, tol,
                              stats=True)
    rec = s_d[:, None] * (q.astype(np.float64) - float(c0)) + c_d[:, None]
    R_ = rel(w, rec)
    return dict(rel=R_, rec=rec, q=q, s_d=s_d, c_d=c_d,
                sum_dev=q.sum(1).astype(np.int64) - int(round(T)),
                bpw=bpw(bits_s, bits_c, sb, bases=not tensor_base),
                meta_bytes_per_group=(bits_s + bits_c) / 8.0, shift=st,
                mu_codes=q.mean(1))


def fit_implicit_center(w, bits_s=6, bits_c=4, c0=7.5, tol=0.0, iters=3, **kw):
    """То же, но c0 ищется по тензору: перебор c0 из набора (внешний цикл)."""
    best = None
    for cand in c0:
        r = fit_implicit(w, bits_s=bits_s, bits_c=bits_c, c0=cand, tol=tol, iters=iters, **kw)
        if best is None or r["rel"] < best["rel"]:
            best = r
            best["c0"] = cand
    return best


def free_center(w, bits_s=6, bits_b=4, c0=7.5, iters=0, **kw):
    """Свободный bias с фиксированным центром c0 (метаданные = 4+6 бит, БЕЗ
    ограничения на Sum(q)) — эталон «(а)/(б)» для сравнения с неявным."""
    r = run_scheme(w, bits_s=bits_s, bits_b=bits_b, center=float(c0), iters=iters, **kw)
    r["c0"] = c0
    return r


def fit_centered(w, bits_s=6, bits_c=4, center=7.5, exact_s=False, exact_c=False,
                 iters=2, sb=SBG, tensor_base=False, s_alpha=1.0, c_alpha=1.0,
                 s_in=None, b_in=None, q0=None):
    """w = s*(q-center) + c с центром center (float или 'mean').

    exact_s / exact_c — НЕ кодировать поле (оракульное, fp32): диагностика того,
    какой из двух полей даёт ошибку.  Иначе — enc() на сетку bits_s/bits_c бит.
    s_in/b_in/q0 — старт из истинных Q4_K-параметров (путь REPACK).
    """
    w = np.asarray(w, np.float64)
    ng, gn = w.shape
    mu = None
    if s_in is not None:
        s_c = np.asarray(s_in, np.float64).copy()
        b_c = np.asarray(b_in, np.float64).copy()
        q = q0.copy() if q0 is not None else q_of(w, s_c, b_c)
    else:
        s_c, b_c = fit_sb(w.astype(np.float32), None, 6)
        s_c = np.asarray(s_c, np.float64)
        q = q_of(w, s_c, b_c)
    c_c = np.asarray(b_c, np.float64) + s_c * (float(center) if center != "mean" else
                                               q.mean(1))
    for _ in range(max(iters, 1)):
        mu = q.mean(1, keepdims=True) if center == "mean" else np.full((ng, 1), float(center))
        c_c = (w - s_c[:, None] * (q - mu)).mean(1)
        s_d = s_c if exact_s else (
            enc_tensor(s_c, bits_s, False, s_alpha)[0] if tensor_base
            else enc(s_c, bits_s, sb, False, s_alpha)[0])
        c_d = c_c if exact_c else (
            enc_tensor(c_c, bits_c, True, c_alpha)[0] if tensor_base
            else enc(c_c, bits_c, sb, True, c_alpha)[0])
        b_eff = c_d[:, None] - s_d[:, None] * mu
        q = q_of(w, s_d, b_eff[:, 0])
        s_c, c_c = ls2(q - mu, w)
        s_c = np.maximum(s_c, 1e-30)
    mu = q.mean(1, keepdims=True) if center == "mean" else np.full((ng, 1), float(center))
    c_c = (w - s_c[:, None] * (q - mu)).mean(1)
    s_d = s_c if exact_s else (
        enc_tensor(s_c, bits_s, False, s_alpha)[0] if tensor_base
        else enc(s_c, bits_s, sb, False, s_alpha)[0])
    c_d = c_c if exact_c else (
        enc_tensor(c_c, bits_c, True, c_alpha)[0] if tensor_base
        else enc(c_c, bits_c, sb, True, c_alpha)[0])
    rec = s_d[:, None] * (q - mu) + c_d[:, None]
    return dict(rel=rel(w, rec), rec=rec, q=q, s_d=s_d, c_d=c_d,
                bpw=bpw(bits_s, bits_c, sb, bases=not tensor_base))


# -------------------------------------------------- чистая цена ограничения ---
def oracle_fixed_center(w, c0=7.5, s=None, s0=None, iters=4):
    """НИЖНЯЯ ГРАНИЦА семейства «фиксированный/неявный центр»: s и c в fp32
    (никакого квантования метаданных), ограничение только в том, что декодер
    обязан использовать центр c0, а коды — целые.

    Ошибка возникает ТОЛЬКО из-за того, что mean(q) по группе != c0: сдвиг
    кодов на (c0-mean(q)) нецелый, поэтому часть кодов округляется «не туда».
    Это floor по метаданным, который нельзя купить битами.
    """
    w = np.asarray(w, np.float64)
    s = (np.asarray(s0, np.float64) if s0 is not None else
         (np.asarray(s, np.float64) if s is not None else w.std(1) * 2.0))
    c = w.mean(1)
    q = np.clip(np.rint((w - c[:, None]) / s[:, None] + float(c0)), 0, 15)
    for _ in range(iters):
        c = w.mean(1) - s * (q.mean(1) - float(c0))
        q = np.clip(np.rint((w - c[:, None]) / s[:, None] + float(c0)), 0, 15)
    c = w.mean(1) - s * (q.mean(1) - float(c0))
    return rel(w, s[:, None] * (q - float(c0)) + c[:, None])


def oracle_constraint_cost(w, c0=7.5, tol=0.0, s0=None, q0=None, iters=3):
    """ЧИСТАЯ цена ограничения Sum(q)=32*c0 при оракульных s,c (fp32).

    Старт из точных Q4_K-кодов q0: при c = mean(w) - s*(mean(q0)-c0) и fp32 s
    воспроизведение ТОЧНОЕ (0), поэтому разница между свободным и связанным
    прогоном — это ровно цена «подкрутить среднее кодов».
    -> (rel_free, rel_con, stats)
    """
    w = np.asarray(w, np.float64)
    s = (np.asarray(s0, np.float64) if s0 is not None else w.std(1) * 2.0)
    if q0 is None:
        q0 = np.clip(np.rint((w - w.mean(1, keepdims=True)) / s[:, None] + float(c0)), 0, 15)
    q0 = np.asarray(q0, np.float64)
    c = w.mean(1) - s * (q0.mean(1) - float(c0))
    e_free = rel(w, s[:, None] * (q0 - float(c0)) + c[:, None])
    x = (w - c[:, None]) / s[:, None] + float(c0)
    qq, st = q_sum_constrained(x, 32.0 * float(c0), tol, stats=True)
    for _ in range(iters):
        c = w.mean(1) - s * (qq.mean(1) - float(c0))
        x = (w - c[:, None]) / s[:, None] + float(c0)
        qq = q_sum_constrained(x, 32.0 * float(c0), tol)
    c = w.mean(1) - s * (qq.mean(1) - float(c0))
    e_con = rel(w, s[:, None] * (qq.astype(np.float64) - float(c0)) + c[:, None])
    return e_free, e_con, st
