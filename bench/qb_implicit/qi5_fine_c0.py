#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""QB-I / 5: МЕЛКИЙ СВИП c0 (шаг 0.1) на основном наборе тензоров.

Грубый свип (шаг 0.5, 17 тензоров) дал лучший c0 = 7.5 при 0.0% выигрыша, но
сетка была слишком грубой: mean(q0) у gemma = 7.37-7.43, т.е. оптимум должен
лежать между 7.0 и 7.5.  Здесь: шаг 0.1 на основном наборе (те же 4 тензора
× 256 строк, что и в главной таблице), чтобы числа были сравнимы с 6.72e-2.

Запуск: py -3.11 bench/qb_implicit/qi5_fine_c0.py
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
FINE = tuple(round(6.6 + 0.1 * i, 1) for i in range(17))   # 6.6 .. 8.2


def log(s=""):
    print(s, flush=True)
    LOG.append(s)


def main():
    t0 = time.time()
    log("=" * 100)
    log("QB-I / 5: МЕЛКИЙ СВИП ЦЕНТРА (шаг 0.1), основной набор 4 тензора × 256 строк")
    log("=" * 100)
    g = Q.gemma_tensors(256)
    log(f"{len(g)} тензоров, {sum(v[0].size for v in g.values())/1e6:.2f}M весов, 6+4 = 4.4375 bpw")

    per, curves = {}, {}
    for nm, (w, q0, s0, b0, K) in g.items():
        e = {}
        pairs = []
        for c0 in FINE:
            r = Q.run_scheme(w, bits_s=6, bits_b=4, center=float(c0), q_recompute=True,
                             s_in=s0, b_in=b0, iters=1)
            e[c0] = Q.rel(w, r["rec"])
        curves[nm] = e
        per[nm] = dict(meanq=float(q0.mean()), stdq=float(q0.mean(1).std()),
                       med_c=float(np.median(b0 / s0)))
        log(f"  {nm:24s} mean(q)={per[nm]['meanq']:.3f} std_g={per[nm]['stdq']:.3f} "
            f"лучший c0={min(e, key=e.get):.1f} ({e[min(e, key=e.get)]:.4e}) "
            f"при 7.5: {e[7.5]:.4e}")

    log("\n" + "-" * 100)
    log("1. КРИВАЯ ПО c0 (pooled, как в главной таблице)")
    log("-" * 100)
    log(f"{'c0':>5} {'pooled rel':>12} {'Δ к 7.5':>10}   по тензорам (7.5 -> лучший)")
    P = {}
    for c0 in FINE:
        pairs = [(g[nm][0], Q.run_scheme(g[nm][0], bits_s=6, bits_b=4, center=float(c0),
                                         q_recompute=True, s_in=g[nm][2], b_in=g[nm][3],
                                         iters=1)["rec"]) for nm in g]
        P[c0] = Q.pooled(pairs)[0]
    best = min(P, key=P.get)
    for c0 in FINE:
        mark = "  <-" if c0 == best else ""
        log(f"{c0:5.1f} {P[c0]:12.5e} {100*(P[c0]/P[7.5]-1):+9.1f}%{mark}")
    log(f"\n  ЛУЧШИЙ c0 = {best:.1f}: {P[best]:.5e} против {P[7.5]:.5e} при 7.5 "
        f"({100*(P[best]/P[7.5]-1):+.1f}%)")

    # per-tensor best -> что дал бы «идеальный» c0 на тензор
    log("\n2. ИДЕАЛЬНЫЙ c0 НА ТЕНЗОР (если бы его знали заранее)")
    log(f"{'тензор':24s} {'c0*':>6} {'rel(c0*)':>10} {'rel(7.5)':>10} {'Δ':>8}")
    tot_sel, tot_75 = [], []
    for nm in g:
        c = min(curves[nm], key=curves[nm].get)
        tot_sel.append(curves[nm][c]); tot_75.append(curves[nm][7.5])
        log(f"{nm:24s} {c:6.1f} {curves[nm][c]:10.4e} {curves[nm][7.5]:10.4e} "
            f"{100*(curves[nm][c]/curves[nm][7.5]-1):+7.1f}%")
    log(f"  средний выигрыш по тензорам: {100*(np.mean(tot_sel)/np.mean(tot_75)-1):+.1f}%")
    log(f"  (кладём в главную таблицу: «центр на тензор: лучшее c0 {min(min(curves[nm], key=curves[nm].get) for nm in g):.1f}"
        f"..{max(min(curves[nm], key=curves[nm].get) for nm in g):.1f}, выигрыш "
        f"{abs(100*(np.mean(tot_sel)/np.mean(tot_75)-1)):.1f}%, 0 байт, 0 ALU»)")

    log("\n3. ПОЧЕМУ ВЫИГРЫШ МАЛ")
    log("  c = mean(w) + s*(c0 - mean(q_g)); 4-битное поле c покрывает max|c| ПО СУПЕРБЛОКУ")
    log("  (8 групп), а mean(q_g) гуляет по группам с std 1.2-2.0. Поэтому сдвиг c0 меняет")
    log("  max|c| на единицы процентов, и ошибка почти не двигается. ВЫИГРЫШ ДАЁТ НЕ")
    log("  средний центр, а УБИРАНИЕ ЧЛЕНА s*(c0-mean(q)) — т.е. центр НА ГРУППУ = mean(q).")
    json.dump({"curve": {str(k): v for k, v in P.items()},
               "per_tensor": {nm: {"meanq": per[nm]["meanq"],
                                   "best": float(min(curves[nm], key=curves[nm].get)),
                                   "rel_best": float(min(curves[nm].values())),
                                   "rel75": float(curves[nm][7.5]),
                                   "curve": {str(k): v for k, v in curves[nm].items()}}
                             for nm in g}},
              open(HERE / "qi5_fine_c0.json", "w", encoding="utf-8"), indent=1)
    (HERE / "qi5_fine_c0.log").write_text("\n".join(LOG), encoding="utf-8")
    log(f"\n# elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
