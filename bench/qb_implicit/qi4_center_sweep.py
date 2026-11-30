#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""QB-I / 4: СВИП ОБЩЕГО ЦЕНТРА НА ТЕНЗОР (c0) — дополнение к неявному центру.

Идея: 7.5 — только середина сетки 0..15; оптимальный центр зависит от
асимметрии распределения весов тензора.  Центр на ТЕНЗОР стоит 0 байт на
группу (аргумент ядра) и 0 ALU на декоде.

Свип c0 ∈ {5.0 ... 10.0} в двух режимах:
  (а) свободный bias: w = s*(q-c0) + c, c — 4-битное поле на суперблок;
      ограничения на Sum(q) НЕТ (c несёт рассогласование c0 с mean(q)).
  (б) неявный центр: Sum(q) = 32*c0 (tol=0), c = mean(w) — 0 бит центра.
Плюс корреляция лучшего c0 с простой статистикой тензора (скошенность,
mean(w)/rms(w), mean(q) при c0=7.5) — можно ли предсказать c0 без свипа.

Запуск: py -3.11 bench/qb_implicit/qi4_center_sweep.py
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
C0 = (5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0)
# 17 Q4_K-тензоров разных типов (по 128 строк)
TENSORS = (["token_embd.weight"] +
           [f"blk.{b}.{n}.weight" for b in (0, 5, 10, 17)
            for n in ("attn_q", "ffn_gate", "ffn_down", "ffn_up")])
ROWS = 128


def log(s=""):
    print(s, flush=True)
    LOG.append(s)


def skew(a):
    a = np.asarray(a, np.float64).ravel()
    m = a.mean()
    sd = a.std()
    if sd <= 0:
        return 0.0
    return float(((a - m) ** 3).mean() / sd ** 3)


def pearson(x, y):
    x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
    if x.std() <= 0 or y.std() <= 0:
        return float("nan")
    return float(((x - x.mean()) * (y - y.mean())).mean() / (x.std() * y.std()))


def main():
    t0 = time.time()
    log("=" * 104)
    log("QB-I / 4: ОБЩИЙ ЦЕНТР c0 НА ТЕНЗОР — свип 5.0..10.0, режимы «свободный bias» и «неявный центр»")
    log("=" * 104)
    g = Q.gemma_tensors(ROWS, names=TENSORS)
    log(f"gemma Q4_K: {len(g)} тензоров × {ROWS} строк, "
        f"{sum(v[0].size for v in g.values())/1e6:.2f}M весов")
    log("bpw фиксирован: 6+4 = 4.4375 (10 бит метаданных на группу).")

    stat, sweep_f, sweep_i = {}, {}, {}
    for nm, (w, q0, s0, b0, K) in g.items():
        w64 = w.astype(np.float64)
        stat[nm] = dict(meanq=float(q0.mean()), stdq=float(q0.mean(1).std()),
                        skew=skew(w64), mrms=float(w64.mean() / max(w64.std(), 1e-30)),
                        rms=float(np.sqrt((w64 ** 2).mean())))
        ef, ei = {}, {}
        for c0 in C0:
            r = Q.run_scheme(w, bits_s=6, bits_b=4, center=float(c0), q_recompute=True,
                             s_in=s0, b_in=b0, iters=1)
            ef[c0] = r["rel"]
            ri = Q.fit_implicit(w, bits_s=6, bits_c=4, c0=c0, tol=0.0, iters=2,
                                s_init=s0, c_init=b0 + s0 * c0)
            ei[c0] = ri["rel"]
        sweep_f[nm], sweep_i[nm] = ef, ei
        log(f"  {nm:26s} mean(q)={stat[nm]['meanq']:.3f} std_g={stat[nm]['stdq']:.3f} "
            f"skew={stat[nm]['skew']:+.3f} m/rms={stat[nm]['mrms']:+.3f} rms={stat[nm]['rms']:.3e}")

    # ---------------------------------------------------------------- 1
    log("\n" + "-" * 104)
    log("1. КРИВАЯ ПО c0 (СРЕДНЕЕ rel_rmse ПО ТЕНЗОРАМ; pooled см. в qi1/qi5)")
    log("-" * 104)
    log(f"{'c0':>6} {'свободный bias':>16} {'Δ к c0=7.5':>11} {'неявный центр':>15} "
        f"{'Δ к c0=7.5':>11}")
    P_f, P_i = {}, {}
    for c0 in C0:
        P_f[c0] = float(np.mean([sweep_f[nm][c0] for nm in g]))
        P_i[c0] = float(np.mean([sweep_i[nm][c0] for nm in g]))
    for c0 in C0:
        log(f"{c0:6.1f} {P_f[c0]:16.5e} {100*(P_f[c0]/P_f[7.5]-1):+10.1f}% "
            f"{P_i[c0]:15.5e} {100*(P_i[c0]/P_i[7.5]-1):+10.1f}%")
    best_f = min(P_f, key=P_f.get)
    best_i = min(P_i, key=P_i.get)
    log(f"\n  лучший c0 (свободный bias): {best_f:.1f} -> {P_f[best_f]:.4e} "
        f"({100*(P_f[best_f]/P_f[7.5]-1):+.1f}% к 7.5)")
    log(f"  лучший c0 (неявный центр):  {best_i:.1f} -> {P_i[best_i]:.4e} "
        f"({100*(P_i[best_i]/P_i[7.5]-1):+.1f}% к 7.5)")
    log(f"  Критерий 1.5e-2 при 4.4375: свободный bias {'ДА' if P_f[best_f]<=1.5e-2 else 'НЕТ'} "
        f"({P_f[best_f]/1.5e-2:.1f}x), неявный {'ДА' if P_i[best_i]<=1.5e-2 else 'НЕТ'} "
        f"({P_i[best_i]/1.5e-2:.1f}x)")

    # ---------------------------------------------------------------- 2
    log("\n" + "-" * 104)
    log("2. РАЗБРОС c0 ПО ТЕНЗОРАМ И СВЯЗЬ СО СТАТИСТИКОЙ")
    log("-" * 104)
    log(f"{'тензор':26s} {'best c0':>8} {'св. bias':>10} {'best c0':>8} {'неявн.':>10} "
        f"{'mean(q)':>8} {'skew':>7} {'m/rms':>7}")
    bf, bi = [], []
    for nm in g:
        c_f = min(sweep_f[nm], key=sweep_f[nm].get)
        c_i = min(sweep_i[nm], key=sweep_i[nm].get)
        bf.append(c_f); bi.append(c_i)
        log(f"{nm:26s} {c_f:8.1f} {sweep_f[nm][c_f]:10.4e} {c_i:8.1f} "
            f"{sweep_i[nm][c_i]:10.4e} {stat[nm]['meanq']:8.3f} {stat[nm]['skew']:+7.3f} "
            f"{stat[nm]['mrms']:+7.3f}")
    log(f"\n  разброс лучшего c0 (свободный bias): min {min(bf):.1f} max {max(bf):.1f} "
        f"std {np.std(bf):.2f}")
    log(f"  разброс лучшего c0 (неявный центр):  min {min(bi):.1f} max {max(bi):.1f} "
        f"std {np.std(bi):.2f}")
    mq = [stat[nm]["meanq"] for nm in g]
    sk = [stat[nm]["skew"] for nm in g]
    mr = [stat[nm]["mrms"] for nm in g]
    log("\n  корреляция Пирсона лучшего c0 со статистикой тензора:")
    for lab, v in (("mean(q) при c0=7.5", mq), ("скошенность w", sk), ("mean(w)/rms(w)", mr)):
        log(f"    {lab:24s} vs c0(своб.): {pearson(v, bf):+.3f}   vs c0(неявн.): {pearson(v, bi):+.3f}")
    log("  (при 17 тензорах |r| < 0.48 — статистически незначимо; см. вывод ниже)")

    # ---------------------------------------------------------------- 3
    log("\n" + "-" * 104)
    log("3. ЧТО ДАЁТ c0 ПРИ 4.4375 И МОЖНО ЛИ СПУСТИТЬСЯ ДО 6+3 (4.40625)")
    log("-" * 104)
    e_75 = P_f[7.5]
    log(f"  свободный bias 6+4: c0=7.5 {e_75:.4e} -> лучший c0 {best_f:.1f}: {P_f[best_f]:.4e} "
        f"({100*(P_f[best_f]/e_75-1):+.1f}%)")
    log(f"  для сравнения: 6+4 + mean(q) (32 ALU, 0 байт) = 1.1537e-02; QB-88 = 1.537e-02")
    log(f"  => перебор c0 НЕ закрывает разрыв: {P_f[best_f]/1.1537e-2:.1f}x до mean-центра.")
    # 6+3 при лучшем c0
    e63 = []
    for nm, (w, q0, s0, b0, K) in g.items():
        r = Q.run_scheme(w, bits_s=6, bits_b=3, center=float(best_f), q_recompute=True,
                         s_in=s0, b_in=b0, iters=1)
        e63.append(Q.rel(w, r["rec"]))
    log(f"  6+3 (4.40625 bpw) при лучшем c0={best_f:.1f}: {np.mean(e63):.4e} "
        f"(при 7.5: 8.75e-02) — до 1.5e-2 не дотягивает в {np.mean(e63)/1.5e-2:.1f}x")
    e63m = []
    for nm, (w, q0, s0, b0, K) in g.items():
        r = Q.run_scheme(w, bits_s=6, bits_b=3, center="mean", q_recompute=True,
                         s_in=s0, b_in=b0, q0=q0)
        e63m.append(Q.rel(w, r["rec"]))
    log(f"  6+3 + mean(q) (4.40625 bpw): {np.mean(e63m):.4e} — тоже нет "
        f"(в {np.mean(e63m)/1.5e-2:.1f}x от цели)")
    log("  => 6+3 не спасается ни центром на тензор, ни mean(q); минимум остаётся 6+4=4.4375.")

    # ---------------------------------------------------------------- 4
    log("\n" + "-" * 104)
    log("4. ВЫВОД ПО СВИПУ")
    log("-" * 104)
    log(f"  центр на тензор: лучшее c0 по тензорам {min(bf):.1f}..{max(bf):.1f} (медиана "
        f"{np.median(bf):.1f}), выигрыш {abs(100*(P_f[best_f]/e_75-1)):.1f}% (свободный bias) / "
        f"{abs(100*(P_i[best_i]/P_i[7.5]-1)):.1f}% (неявный), стоит 0 байт и 0 ALU.")
    log("  Причина малости: решает не среднее по тензору, а РАЗБРОС mean(q) по группам")
    log(f"  (std {np.mean([stat[nm]['stdq'] for nm in g]):.2f}); 4-битное поле c должно покрыть суперблок")
    log("  целиком, поэтому сдвиг центра на ±1 меняет max|c| всего на несколько %.")

    out = {"curve_free": {str(k): v for k, v in P_f.items()},
           "curve_impl": {str(k): v for k, v in P_i.items()},
           "best_c0_free": best_f, "best_c0_impl": best_i,
           "per_tensor": {nm: dict(best_free=min(sweep_f[nm], key=sweep_f[nm].get),
                                   best_impl=min(sweep_i[nm], key=sweep_i[nm].get),
                                   rel75=sweep_f[nm][7.5], **stat[nm]) for nm in g},
           "e63_best_c0": float(np.mean(e63)), "e63_mean": float(np.mean(e63m))}
    (HERE / "qi4_center_sweep.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (HERE / "qi4_center_sweep.log").write_text("\n".join(LOG), encoding="utf-8")
    log(f"\n# elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
