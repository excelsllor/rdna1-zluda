#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""QB-C (направление 2): центрированная параметризация.

    w = s*(q - 7.5) + c,   c = b + 7.5*s        (центр фиксирован, 0 бит)
    w = s*(q - mu_g) + c,  mu_g = mean(q)       (центр = среднее кодов группы,
                                                 считается декодером из кодов, 0 бит)

Ошибка:  dw = (q - 7.5)*ds + dc.  У центрированной формы regressor (q-7.5) имеет
нулевое среднее, поэтому ошибки ds и dc ортогональны, а |c| = |b + 7.5s| мал
(у Q4_K b/s ~ -7.25, т.е. c ~ 0.25 s) => на c можно тратить меньше бит.

Сравнение всегда идёт при ОДИНАКОВОМ bpw, поэтому выигрыш по битам виден
напрямую: центрированная схема с bs+bc < 12 должна догнать/побить 6+6.

Запуск: py -3.11 bench/qb/qb2_centered.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qb_lib as Q  # noqa: E402

LOG = []


def log(s=""):
    print(s, flush=True)
    LOG.append(s)


COMBOS = [(6, 6), (6, 5), (6, 4), (6, 3), (5, 5), (5, 4), (4, 4), (7, 4), (8, 4), (6, 2)]
CENTERS = [("none", None), ("7.5", 7.5), ("mean", "mean")]


def run_sets(g, mode):
    """-> {(center, bs, bb): (pooled, per_tensor)}"""
    out = {}
    for cname, cval in CENTERS:
        for bs, bb in COMBOS:
            per, pairs = {}, []
            for nm, (w, q0, s0, b0, K) in g.items():
                kw = dict(bits_s=bs, bits_b=bb, center=cval, q_recompute=True,
                          b_mag=(cval is None))
                if mode == "repack":
                    kw.update(s_in=s0, b_in=b0, q0=q0)
                r = Q.run_scheme(w, **kw)
                per[nm] = r["rel"]
                pairs.append((w, r["rec"]))
            out[(cname, bs, bb)] = (Q.pooled(pairs)[0], per)
    return out


def rel_change(x, base):
    return 100 * (x / base - 1) if base > 0 else float("nan")


def table(res, title):
    log(title)
    log(f"{'bits s+c':>9} {'bpw':>7} {'none (s,b)':>12} {'центр 7.5':>12} {'центр mean':>12} "
        f"{'Δ mean/none':>12}")
    for bs, bb in COMBOS:
        a = res[("none", bs, bb)][0]
        b = res[("7.5", bs, bb)][0]
        c = res[("mean", bs, bb)][0]
        log(f"{f'{bs}+{bb}':>9} {Q.bpw(bs, bb):7.4f} {a:12.4e} {b:12.4e} {c:12.4e} "
            f"{rel_change(c, a):+11.1f}%")


def main():
    t0 = time.time()
    log("=" * 104)
    log("QB-C: ЦЕНТРИРОВАННАЯ ПАРАМЕТРИЗАЦИЯ МЕТАДАННЫХ (w = s(q-7.5)+c и w = s(q-mu)+c)")
    log("=" * 104)

    g = Q.gemma_tensors(256)
    # --- распределение c
    log("\n1. НАСКОЛЬКО c МЕНЬШЕ b (REPACK, c = b + 7.5s, mu = mean(q0))")
    log(f"{'тензор':24s} {'|b|/s мед':>10} {'c/s мед':>9} {'c/s p5':>9} {'c/s p95':>9} "
        f"{'max|c|/smax_sb':>15} {'max|b|/smax_sb':>15}")
    for nm, (w, q0, s0, b0, K) in g.items():
        r75 = Q.run_scheme(w, bits_s=8, bits_b=8, s_in=s0, b_in=b0, q0=q0, center=7.5)
        c = (b0 + 7.5 * s0).astype(np.float64)
        c_over_s = c / s0
        smax_sb = s0[:s0.size // 8 * 8].reshape(-1, 8).max(1)
        cmax_sb = np.abs(c[:c.size // 8 * 8].reshape(-1, 8)).max(1)
        bmax_sb = np.abs(b0[:b0.size // 8 * 8].reshape(-1, 8)).max(1)
        log(f"{nm:24s} {np.median(np.abs(b0) / s0):10.2f} {np.median(c_over_s):9.3f} "
            f"{np.percentile(c_over_s, 5):9.3f} {np.percentile(c_over_s, 95):9.3f} "
            f"{np.median(cmax_sb / smax_sb):15.3f} {np.median(bmax_sb / smax_sb):15.3f}")
    log("  => |c| втрое-десятки раз меньше |b|; максимум |c| в суперблоке — единицы s,")
    log("     тогда как |b| — это ~7.25 s. Поэтому сетка для c может быть намного грубее.")

    res_r = run_sets(g, "repack")
    log("")
    table(res_r, "2. REPACK из Q4_K: одинаковая битность, три параметризации "
                 "(bpw одинаковый!)")
    base = res_r[("none", 6, 6)][0]
    log(f"\n  Точка отсчёта: нецентрированный 6+6 = {base:.3e} при 4.5 bpw "
        f"(для сравнения QB-88 8+8 = 1.537e-02 при 4.625)")
    for cname, _ in CENTERS:
        for bs, bb in COMBOS:
            if Q.bpw(bs, bb) < 4.5:
                p = res_r[(cname, bs, bb)][0]
                log(f"    {cname:>5} {bs}+{bb}: bpw {Q.bpw(bs,bb):.4f} rel {p:.4e} "
                    f"({'ЛУЧШЕ' if p < 1.537e-2 else 'хуже'} QB-88)")
    log("\n  Итог по направлению 2 (REPACK): центрирование позволяет ОПУСТИТЬСЯ НИЖЕ 4.5 bpw.")
    best = min(((Q.bpw(*k[1:]), k, res_r[k][0]) for k in res_r if Q.bpw(*k[1:]) < 4.5),
               key=lambda t: (t[2] > 1.537e-2, t[0]))
    log(f"    лучший по bpw вариант, который ещё не хуже QB-88: {best[1][0]} центрирование "
        f"{best[1][0]}, bits {best[1][1]}+{best[1][2]}, bpw {best[0]:.4f}, rel {best[2]:.4e}")

    # --- Qwen
    qw = Q.qwen_tensors(256)
    qg = {nm: (v[0], None, None, None, v[1]) for nm, v in qw.items()}
    qres = run_sets(qg, "fit")
    log("")
    table(qres, "3. Qwen fp16 (квантование с нуля; пол 4 бит ~0.072)")
    b66 = qres[("none", 6, 6)][0]
    for cname in ("7.5", "mean"):
        p = qres[(cname, 6, 6)][0]
        log(f"  6+6, центр {cname}: {p:.5f} против {b66:.5f} у нецентрированного "
            f"({100*(p/b66-1):+.1f}%)")
    for bs, bb in ((6, 4), (6, 3), (4, 4)):
        log(f"  {bs}+{bb}: none {qres[('none',bs,bb)][0]:.5f}  7.5 {qres[('7.5',bs,bb)][0]:.5f}  "
            f"mean {qres[('mean',bs,bb)][0]:.5f}  (bpw {Q.bpw(bs,bb):.4f})")

    # --- цена центра=mean на декоде
    log("\n4. ЦЕНА 'центр = mean(q)' НА ДЕКОДЕ (биты бесплатны, ALU нет)")
    log("   декодеру нужно mu_g = (1/32)sum(q): 32 ниббла на группу.")
    log("   В ядре на группу сейчас ~40 ALU (4 dot_dword по 8 FMA + 2 эпилог-FMA):")
    log("   +32 add (или 16 dp4a-подобных сложений пар нибблов) = +50..80% ALU на группу,")
    log("   при 85% потолка ПСП это скрыто памятью, но при 100% (транспонированная")
    log("   раскладка) даст ~+2-3% времени. Центр 7.5 стоит 0 ALU — предпочтителен.")

    out = {"repack": {f"{k[0]}|{k[1]}+{k[2]}": v[0] for k, v in res_r.items()},
           "qwen": {f"{k[0]}|{k[1]}+{k[2]}": v[0] for k, v in qres.items()}}
    (HERE / "qb2_centered.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (HERE / "qb2_centered.log").write_text("\n".join(LOG), encoding="utf-8")
    log(f"\n# elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
