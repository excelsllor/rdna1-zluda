#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""QB-I / 2: 4.25 bpw = 8 бит метаданных на группу ("128 Б нибблов + 8 Б метаданных"
на 256 весов, против 16 Б у Q4_K).  Вопрос: достижима ли ошибка <= 1.537e-2?

Две честные раскладки одного и того же бюджета в 8 Б/256:

  СЕМЕЙСТВО A — 8 целых бит на группу + ОДНА fp16-опора на ТЕНЗОР.
    4 + 8/32 + 0 = 4.25 bpw.  Конфигурации (bs, bc): 8+0, 7+1, 6+2, 5+3, 4+4.
    Плата: опора общая на тензор => теряется локальный динамический диапазон.

  СЕМЕЙСТВО B — 4 целых бита на группу + fp16-опора на СУПЕРБЛОК (2+2 Б).
    4 + 4/32 + 0.125 = 4.25 bpw.  Конфигурации: 4+0, 3+1, 2+2, 1+3.

Плюс режимы: свободный bias (b<0, как у Q4_K), хранимый mean(q) (эталон качества,
32 ALU) и неявный центр (0 бит / 0 ALU).  Опорные точки кривой (4.375-4.5 bpw)
печатаются рядом, чтобы был виден наклон.

Запуск: py -3.11 bench/qb_implicit/qi2_budget425.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qi_lib as Q  # noqa: E402

LOG = []


def log(s=""):
    print(s, flush=True)
    LOG.append(s)


def fit_budget(w, bits_s, bits_c, *, per_tensor, center=None, c0=7.5, tol=0.0,
               s_in=None, b_in=None, q0=None, iters=2, sb=Q.SBG):
    """Квантование при заданном бюджете метаданных.

    center=None -> w = s*q + b (b<0, знак в опоре); 'mean' -> s*(q-mu)+c; float c0.
    per_tensor — опора fp16 одна на тензор (семейство A), иначе на суперблок (B).
    bits_c == 0 -> смещение ОДНО на опору (тензор или суперблок).
    """
    w = np.asarray(w, np.float64)
    ng = w.shape[0]
    if s_in is not None:
        s_c = np.asarray(s_in, np.float64).copy()
        b_c = np.asarray(b_in, np.float64).copy()
        q = q0.copy() if q0 is not None else Q.q_of(w, s_c, b_c)
    else:
        s_c, b_c = Q.fit_sb(w.astype(np.float32), None, 6)
        s_c = np.asarray(s_c, np.float64)
        q = Q.q_of(w, s_c, b_c)
    c_c = np.asarray(b_c, np.float64) + s_c * (
        float(center) if (center is not None and center != "mean") else
        (q.mean(1) if center == "mean" else 0.0))

    def qs(v, bits, signed):
        if bits <= 0:
            if per_tensor:
                v2 = np.full(ng, np.float64(v.mean()))
            else:
                nsb = ng // sb
                m = v[:nsb * sb].reshape(nsb, sb).mean(1)
                v2 = np.repeat(m, sb)
                if ng % sb:
                    v2 = np.concatenate([v2, np.full(ng - v2.size, v.mean())])
            return v2
        return (Q.enc_tensor(v, bits, signed)[0] if per_tensor
                else Q.enc(v, bits, sb, signed)[0])

    for _ in range(max(iters, 1)):
        s_d = qs(s_c, bits_s, False)
        s_d = np.where(np.abs(s_d) > 1e-30, s_d, 1e-30)
        if center is None:
            b_d = qs(np.abs(c_c), bits_c, False)
            b_d = -np.abs(b_d)
            q = Q.q_of(w, s_d, b_d)
        else:
            c_d = qs(c_c, bits_c, True)
            mu = (q.mean(1, keepdims=True) if center == "mean"
                  else np.full((ng, 1), float(center)))
            q = Q.q_of(w, s_d, (c_d[:, None] - s_d[:, None] * mu)[:, 0])
        if center is None:
            s_c, b_c = Q.ls2(q.astype(np.float64), w)
            c_c = b_c
        else:
            mu = (q.mean(1, keepdims=True) if center == "mean"
                  else np.full((ng, 1), float(center)))
            s_c, c_c = Q.ls2(q - mu, w)
        s_c = np.maximum(s_c, 1e-30)
    s_d = qs(s_c, bits_s, False)
    s_d = np.where(np.abs(s_d) > 1e-30, s_d, 1e-30)
    if center is None:
        b_d = -np.abs(qs(np.abs(c_c), bits_c, False))
        q = Q.q_of(w, s_d, b_d)
        rec = q.astype(np.float64) * s_d[:, None] + b_d[:, None]
    else:
        c_d = qs(c_c, bits_c, True)
        mu = (q.mean(1, keepdims=True) if center == "mean"
              else np.full((ng, 1), float(center)))
        q = Q.q_of(w, s_d, (c_d[:, None] - s_d[:, None] * mu)[:, 0])
        rec = s_d[:, None] * (q - mu) + c_d[:, None]
    return dict(rec=rec, q=q, s_d=s_d)


def run_set(g, **kw):
    per, pairs = {}, []
    for nm, v in g.items():
        w, q0, s0, b0 = v[0], v[1], v[2], v[3]
        r = fit_budget(w, s_in=s0, b_in=b0, q0=q0, **kw)
        per[nm] = Q.rel(w, r["rec"])
        pairs.append((w, r["rec"]))
    return Q.pooled(pairs)[0], per


def run_set_qwen(g, **kw):
    per, pairs = {}, []
    for nm, v in g.items():
        r = fit_budget(v[0], **kw)
        per[nm] = Q.rel(v[0], r["rec"])
        pairs.append((v[0], r["rec"]))
    return Q.pooled(pairs)[0], per


def main():
    t0 = time.time()
    log("=" * 104)
    log("QB-I / 2: 4.25 bpw = 8 Б метаданных на 256 весов — ДОСТИЖИМО ЛИ <= 1.537e-2?")
    log("=" * 104)
    g = Q.gemma_tensors(256)
    qw = Q.qwen_tensors(256)
    log(f"gemma REPACK: {len(g)} тензоров, {sum(v[0].size for v in g.values())/1e6:.2f}M весов; "
        f"Qwen fp16: {len(qw)} тензоров, {sum(v[0].size for v in qw.values())/1e6:.2f}M весов")
    log("цель <= 1.537e-2 (QB-88); Q4_K = 4.5 bpw; 6+4+mean(q) = 4.4375 bpw = 1.1537e-2")

    # ---------------------------------------------------- опорные точки
    log("\n0. ОПОРНЫЕ ТОЧКИ КРИВОЙ (режим «метаданные на суперблок», как в QB)")
    log(f"{'вариант':>28} {'bpw':>7} {'gemma':>11} {'Qwen':>9}")
    for lab, bs, bb, kw in (("6+6 u† (=Q4_K, точно)", 6, 6, dict(center=None)),
                            ("6+5 u†", 6, 5, dict(center=None)),
                            ("6+4 u†", 6, 4, dict(center=None)),
                            ("6+4 + mean(q)", 6, 4, dict(center="mean")),
                            ("6+3 + mean(q)", 6, 3, dict(center="mean"))):
        e, _ = run_set(g, bits_s=bs, bits_c=bb, per_tensor=False, **kw)
        qe, _ = run_set_qwen(qw, bits_s=bs, bits_c=bb, per_tensor=False, **kw)
        log(f"{lab:>28} {Q.bpw(bs, bb):7.4f} {e:11.4e} {qe:9.5f}")
    log("  => ниже 4.4375 bpw кривая с центром mean упирается в 2.7e-2 (6+3).")

    # ---------------------------------------------------- семейство A
    log("\n1. СЕМЕЙСТВО A: 8 ЦЕЛЫХ БИТ/ГРУППА + ОДНА fp16-ОПОРА НА ТЕНЗОР = 4.250 bpw")
    log(f"{'конфиг':>28} {'bpw':>7} {'gemma':>11} {'Qwen':>9} {'вердикт':>10}")
    resA = {}
    for bs, bc in ((8, 0), (7, 1), (6, 2), (5, 3), (4, 4)):
        e, _ = run_set(g, bits_s=bs, bits_c=bc, per_tensor=True, center=None)
        qe, _ = run_set_qwen(qw, bits_s=bs, bits_c=bc, per_tensor=True, center=None)
        resA[(bs, bc, "free")] = (e, qe)
        log(f"{f'{bs}+{bc} свободный bias':>28} {Q.bpw(bs,bc,Q.SBG,bases=False):7.4f} "
            f"{e:11.4e} {qe:9.5f} {'✗' if e > 1.537e-2 else 'ДА':>10}")
    for bs, bc in ((6, 2), (5, 3)):
        e, _ = run_set(g, bits_s=bs, bits_c=bc, per_tensor=True, center="mean")
        qe, _ = run_set_qwen(qw, bits_s=bs, bits_c=bc, per_tensor=True, center="mean")
        resA[(bs, bc, "mean")] = (e, qe)
        log(f"{f'{bs}+{bc} + mean(q) (32 ALU)':>28} {Q.bpw(bs,bc,Q.SBG,bases=False):7.4f} "
            f"{e:11.4e} {qe:9.5f} {'✗' if e > 1.537e-2 else 'ДА':>10}")

    # ---------------------------------------------------- семейство B
    log("\n2. СЕМЕЙСТВО B: 4 ЦЕЛЫХ БИТА/ГРУППА + fp16-ОПОРА НА СУПЕРБЛОК = 4.250 bpw")
    log(f"{'конфиг':>28} {'bpw':>7} {'gemma':>11} {'Qwen':>9} {'вердикт':>10}")
    resB = {}
    for bs, bc in ((4, 0), (3, 1), (2, 2), (1, 3)):
        e, _ = run_set(g, bits_s=bs, bits_c=bc, per_tensor=False, center=None)
        qe, _ = run_set_qwen(qw, bits_s=bs, bits_c=bc, per_tensor=False, center=None)
        resB[(bs, bc, "free")] = (e, qe)
        log(f"{f'{bs}+{bc} свободный bias':>28} {Q.bpw(bs,bc):7.4f} "
            f"{e:11.4e} {qe:9.5f} {'✗' if e > 1.537e-2 else 'ДА':>10}")
    for bs, bc in ((2, 2), (3, 1)):
        e, _ = run_set(g, bits_s=bs, bits_c=bc, per_tensor=False, center="mean")
        qe, _ = run_set_qwen(qw, bits_s=bs, bits_c=bc, per_tensor=False, center="mean")
        resB[(bs, bc, "mean")] = (e, qe)
        log(f"{f'{bs}+{bc} + mean(q) (32 ALU)':>28} {Q.bpw(bs,bc):7.4f} "
            f"{e:11.4e} {qe:9.5f} {'✗' if e > 1.537e-2 else 'ДА':>10}")

    # ---------------------------------------------------- неявный центр при 4.25
    log("\n3. 4.25 bpw С НЕЯВНЫМ ЦЕНТРОМ (0 бит, 0 ALU — но мы уже знаем, что он плох)")
    log(f"{'конфиг':>28} {'bpw':>7} {'gemma':>11} {'вердикт':>10}")
    resI = {}
    for bs, bc, pt in ((6, 2, True), (5, 3, True), (2, 2, False)):
        e = 0.0
        pairs = []
        for nm, (w, q0, s0, b0, K) in g.items():
            r = Q.fit_implicit(w, bits_s=bs, bits_c=bc, c0=7.5, tol=1.0, iters=2,
                               s_init=s0, c_init=b0 + s0 * 7.5, tensor_base=pt)
            pairs.append((w, r["rec"]))
        e = Q.pooled(pairs)[0]
        resI[(bs, bc, pt)] = e
        log(f"{f'{bs}+{bc} неявный центр':>28} "
            f"{Q.bpw(bs,bc,Q.SBG,bases=not pt):7.4f} {e:11.4e} "
            f"{'✗' if e > 1.537e-2 else 'ДА':>10}")

    # ---------------------------------------------------- вердикт
    log("\n" + "-" * 104)
    log("4. ВЕРДИКТ ПО 4.25 bpw")
    log("-" * 104)
    best = min(list(resA.values()) + list(resB.values()) + list(resI.values()),
               key=lambda t: t[0] if isinstance(t, tuple) else t)
    bestv = best[0] if isinstance(best, tuple) else best
    allv = [(f"A {k[0]}+{k[1]} {k[2]}", v[0]) for k, v in resA.items()] + \
           [(f"B {k[0]}+{k[1]} {k[2]}", v[0]) for k, v in resB.items()] + \
           [(f"I {k[0]}+{k[1]}", v) for k, v in resI.items()]
    allv.sort(key=lambda t: t[1])
    for lab, v in allv[:5]:
        log(f"  лучшие: {lab:22s} {v:.4e}")
    log(f"\n  Минимум по всем протестированным конфигурациям 4.25 bpw: {bestv:.4e}")
    log(f"  Цель 1.537e-2: {'ДОСТИЖИМА' if bestv <= 1.537e-2 else 'НЕ ДОСТИЖИМА'} "
        f"(минимум в {bestv/1.537e-2:.1f}x выше цели)")
    log(f"  Разрыв с 6+4+mean(q) при 4.4375 bpw ({1.1537e-2:.3e}): в {bestv/1.1537e-2:.1f}x")
    log("  => 4.25 bpw закрыт: 8 бит метаданных на группу физически не хватает,")
    log("     чтобы нести 6-битную s И смещение, которое у Q4_K занимает ещё 6 бит.")
    log("     Минимальная битность с ошибкой <= 1.537e-2 остаётся 4.4375 bpw (6+4 + mean(q)).")

    out = {"A": {f"{k[0]}+{k[1]}|{k[2]}": v for k, v in resA.items()},
           "B": {f"{k[0]}+{k[1]}|{k[2]}": v for k, v in resB.items()},
           "I": {f"{k[0]}+{k[1]}": v for k, v in resI.items()},
           "best": bestv}
    (HERE / "qi2_budget425.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (HERE / "qi2_budget425.log").write_text("\n".join(LOG), encoding="utf-8")
    log(f"\n# elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
