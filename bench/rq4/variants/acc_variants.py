#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RQ4-S / -H / -D / -LUT / RQ3.5 / -B / -O: точность на реальных весах.

Метрика: rel_rmse представления к тому же fp32-тензору, из которого считался
фит.  Для gemma-2b источника fp32 нет, поэтому "истина" = точный деквант
Q4_K-блоков (w = s*q + b), т.е. меряется ДОБАВКА к уже наличной 4-битной
ошибке.  Для Qwen2.5-0.5B истина — настоящий fp16, там же измеряется и
абсолютная ошибка от fp16 (она и есть "пол" качества).

Ничего не меняет на диске; только читает GGUF/safetensors.
Запуск:  py -3.11 bench/rq4/variants/acc_variants.py [--rows 192] [--qwen 1]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rq4_requant as R  # noqa: E402

GGUF = r"D:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf"
QWEN = r"D:\models_llm\Qwen2.5-0.5B-Instruct"

G = 32                 # группа квантования
SBG = 8                # групп в суперблоке 256
NIB_B = G // 2         # 16 Б нибблов на группу
LOG = []


def log(s=""):
    print(s)
    LOG.append(s)


# ----------------------------------------------------------------------------
# загрузка / фит
# ----------------------------------------------------------------------------
def gemma_groups(t, nrows):
    """-> w (ng,32) float32, q (ng,32) uint8, s (ng,), b (ng,) из Q4_K-блоков."""
    raw = np.asarray(t.raw(0, nrows))
    q, s, b = R.parse_q4_k(raw)
    q = q.reshape(-1, G)
    s = s.reshape(-1).astype(np.float32)
    b = b.reshape(-1).astype(np.float32)
    w = q.astype(np.float32) * s[:, None] + b[:, None]
    return w, q, s, b


def fit_asym(wg, bits, iters=4):
    """Оптимальные (s,b) для asym-квантования в [0, 2^bits-1] (МНК, 3 старта)."""
    qmax = float((1 << bits) - 1)
    lo = wg.min(1)
    hi = wg.max(1)
    best_s = np.zeros(wg.shape[0], np.float32)
    best_b = np.zeros(wg.shape[0], np.float32)
    best_e = np.full(wg.shape[0], np.inf, np.float32)
    for sc in (1.0, 0.92, 0.84):
        s = (hi - lo) / qmax * sc
        s = np.where(s > 0, s, 1e-8)
        b = lo.copy()
        for _ in range(iters):
            q = np.clip(np.rint((wg - b[:, None]) / s[:, None]), 0, qmax)
            qm = q.mean(1)
            wm = wg.mean(1)
            dq = q - qm[:, None]
            dw = wg - wm[:, None]
            den = (dq * dq).sum(1)
            num = (dq * dw).sum(1)
            s = np.where(den > 0, num / np.maximum(den, 1e-30), s)
            s = np.where(np.abs(s) < 1e-9, 1e-9, s)
            b = wm - s * qm
        q = np.clip(np.rint((wg - b[:, None]) / s[:, None]), 0, qmax)
        rec = q * s[:, None] + b[:, None]
        e = ((wg - rec) ** 2).sum(1)
        m = e < best_e
        best_e = np.where(m, e, best_e)
        best_s = np.where(m, s, best_s)
        best_b = np.where(m, b, best_b)
    return best_s, best_b


def fit_sym(wg, iters=6):
    """Симметричный 4-битный: w = s*(q-8), q 0..15 (диапазон -8s..7s). 3 старта."""
    best_s = np.zeros(wg.shape[0], np.float32)
    best_e = np.full(wg.shape[0], np.inf, np.float32)
    amax = np.maximum(np.abs(wg).max(1), 1e-9)
    for sc in (1.0, 0.94, 0.88):
        s = amax / 7.5 * sc
        for _ in range(iters):
            q = np.clip(np.rint(wg / s[:, None]) + 8.0, 0, 15)
            d = q - 8.0
            den = (d * d).sum(1)
            s = np.where(den > 0, (d * wg).sum(1) / np.maximum(den, 1e-30), s)
            s = np.where(np.abs(s) < 1e-9, 1e-9, s)
        q = np.clip(np.rint(wg / s[:, None]) + 8.0, 0, 15)
        rec = (q - 8.0) * s[:, None]
        e = ((wg - rec) ** 2).sum(1)
        m = e < best_e
        best_e = np.where(m, e, best_e)
        best_s = np.where(m, s, best_s)
    return best_s


def req_asym(wg, s, b, bits):
    qmax = float((1 << bits) - 1)
    q = np.clip(np.rint((wg - b[:, None]) / s[:, None]), 0, qmax)
    return q, q * s[:, None] + b[:, None]


def req_sym(wg, s):
    q = np.clip(np.rint(wg / s[:, None]) + 8.0, 0, 15)
    return q, (q - 8.0) * s[:, None]


def rel(wg, rec):
    d = (wg.astype(np.float64) - np.asarray(rec, np.float64).reshape(wg.shape))
    return float(np.sqrt((d * d).sum() / (wg.astype(np.float64) ** 2).sum()))


def rel_rows(wg, rec):
    d = (wg.astype(np.float64) - np.asarray(rec, np.float64).reshape(wg.shape))
    return np.sqrt((d * d).sum(1) / np.maximum((wg.astype(np.float64) ** 2).sum(1), 1e-30))


# ----------------------------------------------------------------------------
# кодировщики метаданных
# ----------------------------------------------------------------------------
def m_fp16(s, b):
    sd = np.clip(s, -65504, 65504).astype(np.float16).astype(np.float32)
    bd = np.clip(b, -65504, 65504).astype(np.float16).astype(np.float32)
    return sd, bd, 32.0


def m_sym_fp16(s):
    sd = np.clip(s, 0, 65504).astype(np.float16).astype(np.float32)
    return sd, 16.0


def m_int8_sb(s, b):
    """QB: int8 s,b на группу + half2(ds,db) на суперблок 256."""
    ng = s.size
    nsb = ng // SBG
    n = nsb * SBG
    S = np.abs(s[:n]).reshape(nsb, SBG)
    B = np.abs(b[:n]).reshape(nsb, SBG)
    asc = (S.max(1) / 127.0).astype(np.float16).astype(np.float32)
    bsc = (B.max(1) / 127.0).astype(np.float16).astype(np.float32)
    asc = np.where(asc > 0, asc, 1.0)
    bsc = np.where(bsc > 0, bsc, 1.0)
    sd = np.empty_like(s)
    bd = np.empty_like(b)
    sd[:n] = (np.rint(s[:n] / np.repeat(asc, SBG)).clip(-127, 127) * np.repeat(asc, SBG))
    bd[:n] = (np.rint(b[:n] / np.repeat(bsc, SBG)).clip(-127, 127) * np.repeat(bsc, SBG))
    sd[n:] = s[n:]
    bd[n:] = b[n:]
    return sd, bd, 16.0 + 32.0 / SBG       # бит на группу


def m_bfp(v, mant_bits, exp_bits, signed=False):
    """block floating point с ОТНОСИТЕЛЬНОЙ (к максимуму тензора) экспонентой.
    На суперблок 256: mant_bits на группу + exp_bits общая pow2-экспонента
    (сам опорный уровень — per-tensor константа, 0 байт в блоке).
    signed=True -> мантисса со знаком (2^(m-1)-1), иначе беззнаковая (2^m-1)."""
    qmax = float((1 << (mant_bits - 1)) - 1) if signed else float((1 << mant_bits) - 1)
    n = (v.size // SBG) * SBG
    V = v[:n].reshape(n // SBG, SBG)
    amax = np.maximum(np.abs(V).max(1), 1e-30)
    e = np.ceil(np.log2(amax / qmax))
    eref = float(np.max(e))
    lim = 2 ** (exp_bits - 1)
    es = np.clip(e - eref, -(lim - 1), lim)
    sc = np.exp2(eref + es)
    q = np.rint(V / sc[:, None]).clip(-qmax, qmax)
    out = np.array(v, copy=True)
    out[:n] = (q * sc[:, None]).reshape(-1)
    return out, mant_bits + exp_bits / SBG          # бит на группу


def m_delta(v, dbits, alpha_code=4):
    """дельта-шкалы: v_j = v0*(1 + a*d_j), v0 — fp16 на суперблок,
    d — знаковое dbits, a = 2^(code/2 - 6), 4-битный код (сетка 2^-6..2^1.5)."""
    n = (v.size // SBG) * SBG
    V = v[:n].reshape(n // SBG, SBG)
    v0 = V.min(1)
    v0 = np.where(np.abs(v0) > 1e-30, v0, 1.0)
    lo = -(1 << (dbits - 1))
    steps = float(-lo)
    need = (V.max(1) / v0 - 1.0) / steps
    code = np.clip(np.rint((np.log2(np.maximum(need, 2.0 ** -6)) + 6.0) * 2.0), 0, 15)
    a = np.exp2(code / 2.0 - 6.0)
    d = np.rint((V / v0[:, None] - 1.0) / a[:, None]).clip(lo, -lo - 1)
    out = np.array(v, copy=True)
    out[:n] = (v0[:, None] * (1.0 + a[:, None] * d)).reshape(-1)
    return out, (16.0 + dbits * SBG + alpha_code) / SBG   # бит на группу


def m_abs(v, bits):
    """абсолютное кодирование в долях per-tensor максимума (без экспоненты)."""
    qmax = float((1 << bits) - 1)
    sc = float(np.abs(v).max())
    if sc <= 0:
        return np.zeros_like(v), 0.0
    st = sc / qmax
    return np.rint(v / st).clip(-qmax, qmax) * st, 0.0


def m_lut_q(q, s, b, tile_groups, ncent, iters=14):
    """Общая кодовая книга ncent пар (fp16 s, fp16 b) на плитку tile_groups групп.
    Взвешенный k-means: метрика = реальная ошибка веса группы,
        D_g(sc,bc) = Q2_g*(s-sc)^2 + 2*Q1_g*(s-sc)*(b-bc) + 32*(b-bc)^2,
    Q1 = sum(q), Q2 = sum(q^2) по группе. Центроиды пересчитываются МНК."""
    ng = s.size
    ntile = ng // tile_groups
    sd = np.empty_like(s)
    bd = np.empty_like(b)
    qf = q.astype(np.float64)
    Q1 = qf.sum(1)
    Q2 = (qf * qf).sum(1)
    for t in range(ntile):
        sl = slice(t * tile_groups, (t + 1) * tile_groups)
        S = s[sl].astype(np.float64)
        B = b[sl].astype(np.float64)
        q1, q2 = Q1[sl], Q2[sl]
        cen = np.zeros((ncent, 2))
        cen[0] = (S[0], B[0])
        d2 = (q2 * (S - cen[0, 0]) ** 2 + 2 * q1 * (S - cen[0, 0]) * (B - cen[0, 1])
              + G * (B - cen[0, 1]) ** 2)
        for c in range(1, ncent):
            p = np.maximum(d2, 0)
            p = p / p.sum() if p.sum() > 0 else np.full(p.size, 1.0 / p.size)
            i = int(np.random.choice(p.size, p=p))
            cen[c] = (S[i], B[i])
            dn = (q2 * (S - cen[c, 0]) ** 2 + 2 * q1 * (S - cen[c, 0]) * (B - cen[c, 1])
                  + G * (B - cen[c, 1]) ** 2)
            d2 = np.minimum(d2, dn)
        for _ in range(iters):
            ds = S[:, None] - cen[None, :, 0]
            db = B[:, None] - cen[None, :, 1]
            lab = np.argmin(q2[:, None] * ds * ds + 2 * q1[:, None] * ds * db + G * db * db, 1)
            for c in range(ncent):
                m_ = lab == c
                if not m_.any():
                    continue
                a11 = q2[m_].sum()
                a12 = q1[m_].sum()
                a22 = G * float(m_.sum())
                r1 = float((q2[m_] * S[m_] + q1[m_] * B[m_]).sum())
                r2 = float((q1[m_] * S[m_] + G * B[m_]).sum())
                A = np.array([[a11, a12], [a12, a22]])
                if abs(np.linalg.det(A)) < 1e-12:
                    cen[c] = (S[m_].mean(), B[m_].mean())
                else:
                    cen[c] = np.linalg.solve(A, np.array([r1, r2]))
        ds = S[:, None] - cen[None, :, 0]
        db = B[:, None] - cen[None, :, 1]
        lab = np.argmin(q2[:, None] * ds * ds + 2 * q1[:, None] * ds * db + G * db * db, 1)
        cen16 = cen.astype(np.float16).astype(np.float32)
        sd[sl] = cen16[lab, 0]
        bd[sl] = cen16[lab, 1]
    bits = int(np.ceil(np.log2(ncent)))
    bpg = (ncent * 4.0 + tile_groups * bits / 8.0) / tile_groups      # байт на группу
    return sd, bd, bpg


# ----------------------------------------------------------------------------
# прогоны
# ----------------------------------------------------------------------------
def run_gemma(nrows, out):
    srcs, _ = R.open_gguf(Path(GGUF))
    by = {t.name: t for t in srcs}
    names = ["token_embd.weight", "blk.0.ffn_gate.weight", "blk.10.ffn_down.weight",
             "blk.0.attn_q.weight", "blk.5.attn_v.weight", "blk.17.ffn_down.weight"]
    log("\n" + "=" * 116)
    log("1. RQ4-S: СИММЕТРИЧНЫЙ 4-бит (w = s(q-8)) ПРОТИВ АСИММЕТРИЧНОГО, реальные Q4_K-тензоры gemma-2b")
    log("=" * 116)
    log("   ВАЖНО: исходные веса gemma уже лежат на 16-уровневой сетке Q4_K, поэтому асимметричный")
    log("   4-битный фит по ним ПОЧТИ ТОЧЕН (артефакт решётки). Чтобы сравнение было честным, обе")
    log("   схемы применяются к одной и той же 6-битной реконструкции w6 (континуум-прокси),")
    log("   и ошибка считается к w6: 'sym6' vs 'asym6'.")
    log(f"{'тензор':26s} {'групп':>7} {'Q4K-точ':>8} {'A32fit':>7} {'S32 sym':>8} "
        f"{'asym6':>7} {'sym6':>7} {'Δ sym6':>8} {'S64-6':>7} {'Δ 64/32':>8} {'|m|/sd':>7}")
    agg = {k: [0.0, 0.0] for k in ("A32fit", "S32", "S64", "asym6", "sym6", "s646")}
    rowsA = {}
    for nm in names:
        t = by[nm]
        if t.dtype != "Q4_K" or t.K % 64:
            continue
        w, q0, s0, b0 = gemma_groups(t, nrows)
        # континуум-прокси: 6-битная реконструкция тех же весов (64 уровня)
        s6, b6 = fit_asym(w, 6)
        _, w6 = req_asym(w, s6, b6, 6)
        sA, bA, _ = m_fp16(s0, b0)
        _, recA = req_asym(w, np.abs(sA) + 1e-9, bA, 4)
        s4, b4 = fit_asym(w, 4)
        s4d, b4d, _ = m_fp16(s4, b4)
        _, recF = req_asym(w, s4d, b4d, 4)
        sS = fit_sym(w)
        _, recS = req_sym(w, m_sym_fp16(sS)[0])
        w64 = w.reshape(-1, 64)
        s64 = np.clip(fit_sym(w64), 0, 65504).astype(np.float16).astype(np.float32)
        _, rec64 = req_sym(w64, s64)
        # та же пара схем, но от континуум-прокси w6
        s4b, b4b = fit_asym(w6, 4)
        s4bd, b4bd, _ = m_fp16(s4b, b4b)
        _, rec6a = req_asym(w6, s4bd, b4bd, 4)
        sSb = fit_sym(w6)
        _, rec6s = req_sym(w6, m_sym_fp16(sSb)[0])
        w6_64 = w6.reshape(-1, 64)
        s6b = np.clip(fit_sym(w6_64), 0, 65504).astype(np.float16).astype(np.float32)
        _, rec6_64 = req_sym(w6_64, s6b)
        e = {k: rel(w, r) for k, r in (("A32fit", recF), ("S32", recS), ("S64", rec64.reshape(-1, G)),
                                       ("asym6", rec6a), ("sym6", rec6s),
                                       ("s646", rec6_64.reshape(-1, G)))}
        for k, rr in (("asym6", rec6a), ("sym6", rec6s), ("s646", rec6_64.reshape(-1, G))):
            agg[k][0] += float(((w6.astype(np.float64) - rr.astype(np.float64)) ** 2).sum())
            agg[k][1] += float((w6.astype(np.float64) ** 2).sum())
        bias = float(np.median(np.abs(w.mean(1)) / np.maximum(w.std(1), 1e-12)))
        rowsA[nm] = dict(base_q4k=rel(w, recA), A32fit=e["A32fit"], S32=e["S32"], S64=e["S64"],
                         asym6=e["asym6"], sym6=e["sym6"], s646=e["s646"], bias=bias,
                         ng=int(s0.size))
        log(f"{nm:26s} {s0.size:7d} {rel(w, recA):8.1e} {e['A32fit']:7.4f} {e['S32']:8.4f} "
            f"{e['asym6']:7.4f} {e['sym6']:7.4f} {100*(e['sym6']/e['asym6']-1):+7.1f}% "
            f"{e['s646']:7.4f} {100*(e['s646']/e['sym6']-1):+7.1f}% {bias:7.3f}")
        rS, rF = rel_rows(w6, rec6s), rel_rows(w6, rec6a)
        worst = np.argsort(-(rS / np.maximum(rF, 1e-12)))[:3]
        log(f"{'':26s} худшие группы sym6/asym6: " + ", ".join(
            f"g{int(i)} x{rS[i]/max(rF[i],1e-12):.2f}" for i in worst))
    log("-" * 116)
    pooled = {k: float(np.sqrt(v[0] / v[1])) for k, v in agg.items() if v[1] > 0}
    log(f"{'POOLED (к w6):':26s} asym6={pooled['asym6']:.4f}  sym6={pooled['sym6']:.4f} "
        f"({100*(pooled['sym6']/pooled['asym6']-1):+.1f}%)  "
        f"S64={pooled['s646']:.4f} ({100*(pooled['s646']/pooled['asym6']-1):+.1f}%)")
    out["S"] = dict(rows=rowsA, pooled=pooled)
    return by


def run_H(by, nrows, out):
    log("\n" + "=" * 116)
    log("2. RQ4-H: 128 Б нибблов + 12 Б метаданных на 256 весов = 4.375 bpw; в 12 Б ровно 96 бит")
    log("=" * 116)
    log("   раскладки 96 бит: мантissa s + мантissa b + pow2-экспоненты (по суперблоку)")
    names = ["token_embd.weight", "blk.0.ffn_gate.weight", "blk.10.ffn_down.weight"]
    # (метка, mant_s, exp_s, mant_b, exp_b, signed_b, бит)
    schemes = [
        ("Q4K 6+6+d", None, None, None, None, None, 64),
        ("6+6 abs", None, None, None, None, None, 96),
        ("6u/4+b5s/4", 6, 4, 5, 4, True, 96),
        ("6u/4+b5u/4", 6, 4, 5, 4, False, 96),
        ("5u/8+b5u/8", 5, 8, 5, 8, False, 96),
        ("7u/2+b4u/2", 7, 2, 4, 2, False, 96),
        ("6u/6+b4u/6", 6, 6, 4, 6, False, 96),
        ("6u/4+b6u/2", 6, 4, 6, 2, False, 100),
    ]
    hdr = [s[0] for s in schemes]
    log(f"{'тензор':26s} " + " ".join(f"{h:>11s}" for h in hdr) + "   ovf%")
    det = {}
    for nm in names:
        t = by[nm]
        w, q0, s0, b0 = gemma_groups(t, nrows)
        ng = s0.size
        res = {}
        _, rec = req_asym(w, s0, b0, 4)
        res["Q4K 6+6+d"] = rel(w, rec)
        sd, _ = m_abs(np.abs(s0), 6)
        bb, _ = m_abs(b0, 6)
        _, rec = req_asym(w, np.abs(sd) + 1e-9, bb, 4)
        res["6+6 abs"] = rel(w, rec)
        # динамический размах s внутри тензора: 6-битное АБСОЛЮТНОЕ поле с одной константой
        # даёт относительную точность (s_max/s_min)/63 — вот цена отказа от d/dmin
        S_ = np.abs(s0)
        res["dyn"] = float(np.percentile(S_, 99.9) / max(np.percentile(S_, 0.1), 1e-30))
        for (lab, ms, es, mb, eb, sb_, bits) in schemes[2:]:
            sv, _ = m_bfp(np.abs(s0), ms, es, signed=False)
            bv, _ = m_bfp(b0, mb, eb, signed=sb_)
            _, rec = req_asym(w, np.abs(sv) + 1e-9, bv, 4)
            res[lab] = rel(w, rec)
        res["ovf"] = res.pop("dyn")
        det[nm] = res
        log(f"{nm:26s} " + " ".join(f"{res[h]:11.4f}" for h in hdr)
            + f"  {res['ovf']:5.0f}x")
    log("-" * 116)
    mean = {h: float(np.mean([det[n][h] for n in det])) for h in hdr}
    log(f"{'СРЕДНЕЕ':26s} " + " ".join(f"{mean[h]:11.4f}" for h in hdr))
    log("""   ВЫВОД: абсолютные 6+6 без супер-масштаба (d/dmin у Q4_K) — точность падает в 15-100 раз,
   переполнения нет, но нет и динамического диапазона. Сравнимая с Q4_K точность при 12 Б
   достигается только схемой «мантissa + pow2-экспонента на суперблок»: 6u+5u с 4+4 битами
   экспонент = ровно 96 бит. b должен быть ЗНАКОВЫМ (5 бит => 4 бита величины, 1/15) —
   лучшая найденная точка; 6u/6+6u/4 не влезает.""")
    out["H"] = det
    return det


def run_D(by, nrows, out):
    log("\n" + "=" * 116)
    log("3. RQ4-D: дельта-шкалы s_j = s0*(1+a*d_j) и разная битность scale/bias")
    log("=" * 116)
    names = ["token_embd.weight", "blk.0.ffn_gate.weight", "blk.10.ffn_down.weight"]
    log(f"{'тензор':26s} {'fp16':>8} {'d3':>8} {'d4':>8} {'d5':>8} {'d6':>8} "
        f"{'bfp6+5':>8} {'bfp5+5':>8} {'bfp6+4':>8} {'R':>6}")
    det = {}
    bpw_of = {"fp16": 5.000, "d3": 4.406, "d4": 4.469, "d5": 4.531, "d6": 4.594,
              "bfp6+5": 4.375, "bfp5+5": 4.375, "bfp6+4": 4.250}
    for nm in names:
        t = by[nm]
        w, q0, s0, b0 = gemma_groups(t, nrows)
        res = {}
        s16, b16, _ = m_fp16(np.abs(s0), b0)
        _, rec = req_asym(w, s16 + 1e-9, b16, 4)
        res["fp16"] = rel(w, rec)
        for db in (3, 4, 5, 6):
            sd, _ = m_delta(np.abs(s0), db)
            bd, _ = m_delta(np.abs(b0), db)
            _, rec = req_asym(w, np.abs(sd) + 1e-9, bd * np.sign(b0), 4)
            res[f"d{db}"] = rel(w, rec)
        for ms, mb in ((6, 5), (5, 5), (6, 4)):
            sv, _ = m_bfp(np.abs(s0), ms, 4, signed=False)
            bv, _ = m_bfp(np.abs(b0), mb, 4, signed=False)
            _, rec = req_asym(w, np.abs(sv) + 1e-9, bv * np.sign(b0), 4)
            res[f"bfp{ms}+{mb}"] = rel(w, rec)
        S = np.abs(s0).reshape(-1, SBG)
        res["R"] = float(np.median(S.max(1) / np.maximum(S.min(1), 1e-30)))
        det[nm] = res
        log(f"{nm:26s} {res['fp16']:8.4f} {res['d3']:8.4f} {res['d4']:8.4f} {res['d5']:8.4f} "
            f"{res['d6']:8.4f} {res['bfp6+5']:8.4f} {res['bfp5+5']:8.4f} {res['bfp6+4']:8.4f} "
            f"{res['R']:6.2f}")
    log("-" * 116)
    log("   bpw: fp16 5.000 | d3 4.406 | d4 4.469 | d5 4.531 | bfp6+5 4.375 | bfp5+5 4.375 | bfp6+4 4.250")
    log("""   ВЫВОД: дельта-схема (fp16-якорь s0 + d бит дельты + 4 бита кода a) проигрывает
   мантйсса-схеме при равных байтах: 16 бит якоря на 8 групп = 2 бита/группу впустую,
   а pow2-экспонента в bfp стоит 0.5 бита/группу. Сетка a (2^(c/2-6)) добавляет 8.75%
   ошибки на 3-битной дельте. Лучшее распределение бит при 12 Б — 6 бит scale и 5 бит
   bias (scale точнее, чем bias, потому что bias входит в эпилог аддитивно).""")
    out["D"] = det
    return det


def run_LUT(by, nrows, out):
    log("\n" + "=" * 116)
    log("4. RQ4-LUT: общая кодовая книга ncent пар fp16 (s,b) на плитку, индекс группе")
    log("=" * 116)
    log(f"{'тензор':26s} {'fp16(5.0)':>10} {'L16/1024':>9} {'L16/4096':>9} {'L32/4096':>9} "
        f"{'L64/4096':>9} {'L32/8192':>9} {'int8(4.6)':>10}")
    det = {}
    for nm in ["token_embd.weight", "blk.0.ffn_gate.weight", "blk.10.ffn_down.weight"]:
        t = by[nm]
        w, q0, s0, b0 = gemma_groups(t, nrows)
        res = {}
        s16, b16, _ = m_fp16(np.abs(s0), b0)
        _, rec = req_asym(w, s16 + 1e-9, b16, 4)
        res["fp16"] = (rel(w, rec), 5.0)
        si, bi, _ = m_int8_sb(np.abs(s0), b0)
        _, rec = req_asym(w, np.abs(si) + 1e-9, bi, 4)
        res["int8"] = (rel(w, rec), 4.625)
        for cents, tile, lab in ((16, 1024, "L16/1024"), (16, 4096, "L16/4096"),
                                 (32, 4096, "L32/4096"), (64, 4096, "L64/4096"),
                                 (32, 8192, "L32/8192")):
            tg = tile // G
            if s0.size % tg:
                res[lab] = (float("nan"), float("nan"))
                continue
            sd, bd, bpg = m_lut_q(q0, np.abs(s0), b0, tg, cents)
            _, rec = req_asym(w, np.abs(sd) + 1e-9, bd, 4)
            res[lab] = (rel(w, rec), (NIB_B + bpg) * 8 / G)
        det[nm] = res
        log(f"{nm:26s} {res['fp16'][0]:10.4f} {res['L16/1024'][0]:9.4f} {res['L16/4096'][0]:9.4f} "
            f"{res['L32/4096'][0]:9.4f} {res['L64/4096'][0]:9.4f} {res['L32/8192'][0]:9.4f} "
            f"{res['int8'][0]:10.4f}")
    log("-" * 116)
    log("   bpw: " + "  ".join(f"{k}={v[1]:.3f}" for k, v in det["token_embd.weight"].items()))
    log("""   ВЫВОД: 16-entry книга на 1024 веса (4.625 bpw) даёт 0.05-0.07 — в 5 раз хуже int8+SB256
   при ТОМ ЖЕ bpw. Чтобы догнать int8 по точности, нужно 64 записи, а это 4.688 bpw,
   т.е. дороже int8-схемы. Доминируется. Причина: книга абсолютная, а (s,b) внутри
   1024 весов разъезжаются на 2.8x по s — 16 значений покрывают только 1/16 диапазона.""")
    out["LUT"] = det
    return det


def run_35(by, nrows, out):
    log("\n" + "=" * 116)
    log("5. RQ3.5 / RQ4-B: сколько групп держат 8 уровней (3 бита) без роста ошибки")
    log("=" * 116)
    det = {}
    for nm in ["token_embd.weight", "blk.0.ffn_gate.weight", "blk.10.ffn_down.weight"]:
        t = by[nm]
        w, q0, s0, b0 = gemma_groups(t, nrows)
        s4, b4 = fit_asym(w, 4)
        s4d, b4d, _ = m_fp16(s4, b4)
        _, rec4 = req_asym(w, s4d, b4d, 4)
        s3, b3 = fit_asym(w, 3)
        s3d, b3d, _ = m_fp16(s3, b3)
        _, rec3 = req_asym(w, s3d, b3d, 3)
        e4g = ((w - rec4) ** 2).sum(1).astype(np.float64)
        e3g = ((w - rec3) ** 2).sum(1).astype(np.float64)
        ratio = e3g / np.maximum(e4g, 1e-30)
        order = np.argsort(ratio)
        den = float((w.astype(np.float64) ** 2).sum())
        det[nm] = dict(base=rel(w, rec4), ratio_med=float(np.median(ratio)),
                       ratio_p90=float(np.percentile(ratio, 90)),
                       frac_under_2=float(np.mean(ratio < 2.0)),
                       frac_under_1p5=float(np.mean(ratio < 1.5)))
        log(f"{nm:26s} err3/err4: медиана {np.median(ratio):5.2f} p90 {np.percentile(ratio,90):6.2f} "
            f"| доля групп с ratio<2: {100*np.mean(ratio<2.0):5.1f}%  <1.5: "
            f"{100*np.mean(ratio<1.5):5.1f}%  | 4-бит база {det[nm]['base']:.4f}")
        for meta_nm, meta_b in (("fp16", 4.0), ("int8+sb", 2.5)):
            line = []
            for frac in (0.0, 0.2, 0.3, 0.5, 0.7, 1.0):
                n3 = int(frac * ratio.size)
                e = e4g.copy()
                e[order[:n3]] = e3g[order[:n3]]
                bpw = (NIB_B * 8 + meta_b * 8) / G - frac * (8.0 / G)
                rr = float(np.sqrt(e.sum() / den))
                line.append((frac, bpw, rr))
            det[nm][f"curve_{meta_nm}"] = line
            log(f"   метаданные {meta_nm:8s} " + "  ".join(
                f"{int(f*100):3d}%->{b:.2f}bpw/{r:.4f}" for f, b, r in line))
    log("-" * 116)
    log("""   ВЫВОД: распределение отношения err3/err4 не позволяет «бесплатно» перевести группы
   в 3 бита: медиана ~2x, т.е. типичная группа теряет вдвое. Кривая ниже показывает,
   что при fp16-метаданных 3-битные группы окупаются только после ~55% групп, а к этому
   моменту ошибка уже в 1.4-1.8 раза выше 4-битной базы. С int8-метаданными (2.5 Б/группу)
   выигрыш есть уже при 30%, но это сравнение с ДРУГОЙ базой (4.53 bpw).""")
    out["RQ35"] = det
    return det


def run_O(by, nrows, out):
    log("\n" + "=" * 116)
    log("6. RQ4-O: INT3 + 1 fp16-выброс на 64 веса")
    log("=" * 116)
    log(f"{'тензор':26s} {'max/p95':>8} {'max/p50':>8} {'gr>3x':>7} {'gr>5x':>7} "
        f"{'INT4':>8} {'INT3':>8} {'INT3+out':>9} {'Δ vs INT4':>10}")
    det = {}
    for nm in ["token_embd.weight", "blk.0.ffn_gate.weight", "blk.10.ffn_down.weight"]:
        t = by[nm]
        w, q0, s0, b0 = gemma_groups(t, nrows)
        aw = np.abs(w)
        p95 = np.percentile(aw, 95, axis=1)
        p50 = np.percentile(aw, 50, axis=1)
        mx = aw.max(1)
        ratio = mx / np.maximum(p95, 1e-30)
        w64 = w.reshape(-1, 64)
        s4, b4 = fit_asym(w64, 4)
        s4d, b4d, _ = m_fp16(s4, b4)
        _, rec4 = req_asym(w64, s4d, b4d, 4)
        s3, b3 = fit_asym(w64, 3)
        s3d, b3d, _ = m_fp16(s3, b3)
        _, rec3 = req_asym(w64, s3d, b3d, 3)
        idx = np.argmax(np.abs(w64), 1)
        mask = np.ones_like(w64, bool)
        mask[np.arange(w64.shape[0]), idx] = False
        wm = np.where(mask, w64, 0.0)
        s3o, b3o = fit_asym(wm, 3)
        s3od, b3od, _ = m_fp16(s3o, b3o)
        _, reco = req_asym(wm, s3od, b3od, 3)
        reco[np.arange(w64.shape[0]), idx] = w64[np.arange(w64.shape[0]), idx]
        eI4, eI3, eO = rel(w64, rec4), rel(w64, rec3), rel(w64, reco)
        det[nm] = dict(max_over_p95=float(np.median(ratio)),
                       max_over_p50=float(np.median(mx / np.maximum(p50, 1e-30))),
                       gr3=float(np.mean(ratio > 3)), gr5=float(np.mean(ratio > 5)),
                       INT4=eI4, INT3=eI3, INT3O=eO)
        log(f"{nm:26s} {np.median(ratio):8.2f} {np.median(mx/np.maximum(p50,1e-30)):8.1f} "
            f"{100*np.mean(ratio>3):6.1f}% {100*np.mean(ratio>5):6.1f}% "
            f"{eI4:8.4f} {eI3:8.4f} {eO:9.4f} {100*(eO/eI4-1):+9.1f}%")
    log("-" * 116)
    log("""   bpw: (24 Б INT3 + 2 Б fp16 + 1 Б индекс)/64 + 2.5 Б/группу метаданных = 4.000 bpw
   (та же схема метаданных, что у QB = 4.625 bpw с INT4).""")
    out["O"] = det
    return det


def run_pooled(by, nrows, out):
    log("\n" + "=" * 116)
    log("7. СВОДКА: pooled rel_rmse и bpw всех схем на одних и тех же группах")
    log("=" * 116)
    names = ["token_embd.weight", "blk.0.ffn_gate.weight", "blk.10.ffn_down.weight",
             "blk.0.attn_q.weight"]
    W, Q, S0, B0 = [], [], [], []
    for nm in names:
        w, q, s, b = gemma_groups(by[nm], nrows)
        W.append(w)
        Q.append(q)
        S0.append(s)
        B0.append(b)
    w = np.concatenate(W)
    q = np.concatenate(Q)
    s0 = np.concatenate(S0)
    b0 = np.concatenate(B0)
    w64 = w.reshape(-1, 64)
    ng = s0.size
    rows = []

    def add(label, rec, bpw, note=""):
        rows.append((label, bpw, rel(w, rec), note))

    add("Q4_K (as shipped)", q * s0[:, None] + b0[:, None], 4.500, "6+6 + fp16 d/dmin")
    s16, b16, _ = m_fp16(np.abs(s0), b0)
    _, r0 = req_asym(w, s16 + 1e-9, b16, 4)
    add("RQ4 (fp16 s,b)", r0, 5.000, "baseline, проиграл по байтам")
    s4, b4 = fit_asym(w, 4)
    s4d, b4d, _ = m_fp16(s4, b4)
    _, recF = req_asym(w, s4d, b4d, 4)
    add("INT4 asym, fit from scratch", recF, 5.000, "эталон 4-бит (тот же бюджет, что RQ4)")
    ss = fit_sym(w)
    ssd, _ = m_sym_fp16(ss)
    _, rs = req_sym(w, ssd)
    add("RQ4-S G32 (sym)", rs, 4.500, "s(q-8), нет b в эпилоге")
    s64 = np.clip(fit_sym(w64), 0, 65504).astype(np.float16).astype(np.float32)
    _, r64 = req_sym(w64, s64)
    add("RQ4-S G64 (sym)", r64, 4.250, "32 Б нибблов + 2 Б fp16 на 64")
    si, bi, _ = m_int8_sb(np.abs(s0), b0)
    _, rq = req_asym(w, np.abs(si) + 1e-9, bi, 4)
    add("QB (int8 s,b + fp16/256)", rq, 4.625, "4.625 bpw, ~1%")
    for (lab, ms, es, mb, eb, sgn, bits) in (("RQ4-H bfp6+5+4+4", 6, 4, 5, 4, True, 96),
                                             ("RQ4-H bfp6+5u+4+4", 6, 4, 5, 4, False, 96),
                                             ("bfp6+4 (4.25bpw)", 6, 4, 4, 4, False, 88)):
        sv, _ = m_bfp(np.abs(s0), ms, es, signed=False)
        bv, _ = m_bfp(b0 if sgn else np.abs(b0), mb, eb, signed=sgn)
        if not sgn:
            bv = bv * np.sign(b0)
        _, rh = req_asym(w, np.abs(sv) + 1e-9, bv, 4)
        bpw = (NIB_B * 8 + bits) / G
        add(lab, rh, bpw, "mant+pow2-exp на суперблок")
    for db in (3, 4, 6):
        sd_, _ = m_delta(np.abs(s0), db)
        bd_, _ = m_delta(np.abs(b0), db)
        _, rd = req_asym(w, np.abs(sd_) + 1e-9, bd_ * np.sign(b0), 4)
        add(f"RQ4-D delta d{db}", rd, {3: 4.406, 4: 4.469, 6: 4.594}[db],
            "fp16-якорь + d бит дельты")
    for cents, tile in ((16, 1024), (16, 4096), (64, 4096)):
        sd_, bd_, bpg = m_lut_q(q, np.abs(s0), b0, tile // G, cents)
        _, rl = req_asym(w, np.abs(sd_) + 1e-9, bd_, 4)
        add(f"RQ4-LUT {cents}@{tile}", rl, (NIB_B + bpg) * 8 / G, "общая книга пар fp16")
    s3, b3 = fit_asym(w, 3)
    s3d, b3d, _ = m_fp16(s3, b3)
    _, rec3 = req_asym(w, s3d, b3d, 3)
    e4g = ((w - recF) ** 2).sum(1).astype(np.float64)
    e3g = ((w - rec3) ** 2).sum(1).astype(np.float64)
    order = np.argsort(e3g / np.maximum(e4g, 1e-30))
    for frac in (0.3, 0.5):
        r_ = recF.copy()
        n3 = int(frac * w.shape[0])
        r_[order[:n3]] = rec3[order[:n3]]
        add(f"RQ3.5/RQ4-B {int(frac*100)}% + int8meta", r_,
            (NIB_B * 8 + 20.0) / G - frac * (8.0 / G), "смесь 3/4 бит")
    idx = np.argmax(np.abs(w64), 1)
    mask = np.ones_like(w64, bool)
    mask[np.arange(w64.shape[0]), idx] = False
    wm = np.where(mask, w64, 0.0)
    s3o, b3o = fit_asym(wm, 3)
    s3od, b3od, _ = m_fp16(s3o, b3o)
    _, reco = req_asym(wm, s3od, b3od, 3)
    reco[np.arange(w64.shape[0]), idx] = w64[np.arange(w64.shape[0]), idx]
    add("RQ4-O (INT3+1 fp16/64)", reco, 4.000, "+выброс+индекс, метаданные int8")
    s3g, b3g = fit_asym(w, 3)
    s3gd, b3gd, _ = m_fp16(s3g, b3g)
    _, r3g = req_asym(w, s3gd, b3gd, 3)
    add("INT3 plain G32 (ref only)", r3g, 3.625, "не формат, для масштаба ошибки")

    log(f"{'вариант':32s} {'bpw':>6} {'rel_rmse':>9} {'vs INT4fit':>10} {'vs Q4_K':>8}  примечание")
    base_fit = [r[2] for r in rows if r[0].startswith("INT4 asym")][0]
    base_q4k = max([r[2] for r in rows if r[0].startswith("Q4_K")][0], 1e-9)
    for label, bpw, e, note in rows:
        log(f"{label:32s} {bpw:6.3f} {e:9.4f} {100*(e/base_fit-1):+9.1f}% "
            f"{('%.1e' % (e/base_q4k)) if True else ''}  {note}")
    out["pooled"] = [dict(label=a, bpw=b, rel=e, note=d) for a, b, e, d in rows]
    log("\n   (rel_rmse — к fp32-декванту Q4_K; 'vs INT4fit' = во сколько раз хуже честного 4-бита)")
    return rows


def run_qwen(out):
    log("\n" + "=" * 116)
    log("8. КОНТРОЛЬ НА ДРУГОМ РАСПРЕДЕЛЕНИИ: Qwen2.5-0.5B fp16 (истина = fp16, ошибка абсолютная)")
    log("=" * 116)
    srcs, _ = R.open_safetensors(Path(QWEN))
    by = {t.name: t for t in srcs}
    names = ["model.embed_tokens.weight", "model.layers.10.mlp.gate_proj.weight",
             "model.layers.10.mlp.down_proj.weight", "model.layers.0.self_attn.q_proj.weight"]
    log(f"{'тензор':44s} {'INT4(4.6)':>9} {'S32(4.5)':>9} {'S64(4.25)':>10} "
        f"{'H(4.375)':>9} {'D4(4.47)':>9} {'INT3':>8} {'O(4.0)':>9}")
    det = {}
    for nm in names:
        if nm not in by:
            continue
        t = by[nm]
        nr = min(256, t.n_rows)
        wfull = np.ascontiguousarray(t.rows(0, nr), dtype=np.float32)
        K = wfull.shape[1]
        w = wfull[:, :(K // 64) * 64].reshape(-1, G)
        w64 = w.reshape(-1, 64)
        r = {}
        s4, b4 = fit_asym(w, 4)
        s4d, b4d, _ = m_fp16(s4, b4)
        _, ri4 = req_asym(w, s4d, b4d, 4)
        r["INT4"] = rel(w, ri4)
        s3, b3 = fit_asym(w, 3)
        s3d, b3d, _ = m_fp16(s3, b3)
        _, ri3 = req_asym(w, s3d, b3d, 3)
        r["INT3"] = rel(w, ri3)
        ss = fit_sym(w)
        ssd, _ = m_sym_fp16(ss)
        _, rs = req_sym(w, ssd)
        r["S32"] = rel(w, rs)
        s64 = np.clip(fit_sym(w64), 0, 65504).astype(np.float16).astype(np.float32)
        _, rs64 = req_sym(w64, s64)
        r["S64"] = rel(w, rs64)
        sv, _ = m_bfp(np.abs(s4), 6, 4, signed=False)
        bv, _ = m_bfp(b4, 5, 4, signed=True)
        _, rh = req_asym(w, np.abs(sv) + 1e-9, bv, 4)
        r["H"] = rel(w, rh)
        sd_, _ = m_delta(np.abs(s4), 4)
        bd_, _ = m_delta(np.abs(b4), 4)
        _, rd = req_asym(w, np.abs(sd_) + 1e-9, bd_ * np.sign(b4), 4)
        r["D4"] = rel(w, rd)
        idx = np.argmax(np.abs(w64), 1)
        mask = np.ones_like(w64, bool)
        mask[np.arange(w64.shape[0]), idx] = False
        wm = np.where(mask, w64, 0.0)
        s3o, b3o = fit_asym(wm, 3)
        s3od, b3od, _ = m_fp16(s3o, b3o)
        _, ro = req_asym(wm, s3od, b3od, 3)
        ro[np.arange(w64.shape[0]), idx] = w64[np.arange(w64.shape[0]), idx]
        r["O"] = rel(w, ro)
        det[nm] = r
        log(f"{nm:44s} {r['INT4']:9.4f} {r['S32']:9.4f} {r['S64']:10.4f} "
            f"{r['H']:9.4f} {r['D4']:9.4f} {r['INT3']:8.4f} {r['O']:9.4f}")
    out["qwen"] = det
    log("\n   (здесь ошибка АБСОЛЮТНАЯ относительно fp16: INT4 = 0.045-0.055 и есть 'пол' 4 бит.)")
    return det


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=192)
    ap.add_argument("--qwen", type=int, default=1)
    ap.add_argument("--out", default=str(HERE / "acc_variants.json"))
    a = ap.parse_args()
    np.random.seed(7)
    t0 = time.time()
    out = {}
    by = run_gemma(a.rows, out)
    run_H(by, a.rows, out)
    run_D(by, a.rows, out)
    run_LUT(by, a.rows, out)
    run_35(by, a.rows, out)
    run_O(by, a.rows, out)
    run_pooled(by, a.rows, out)
    if a.qwen:
        run_qwen(out)
    Path(a.out).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    log(f"\n# elapsed {time.time()-t0:.1f}s  rows={a.rows}  json={a.out}")
    (HERE / "acc_variants.log").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
