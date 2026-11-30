#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""QB-I, шаг 0: контрольные числа + статистика, от которой зависит неявный центр.

1. Воспроизводимость отправной точки (QB-88, 6+6, 6+5, 6+4, 6+3, 6+4+mean).
2. Распределение Sum(q0) - 240 у настоящих Q4_K-кодов: сколько шагов придётся
   «заплатить», чтобы среднее кодов стало ровно 7.5.
3. Насколько c = mean(w) мал по сравнению с b (и с max|c| в суперблоке):
   это и есть источник выигрыша центрирования.
4. Цена ограничения Sum(q) при точных метаданных (oracle s,c): чистая стоимость
   ограничения, отдельно от сеток.

Запуск: py -3.11 bench/qb_implicit/qi0_probe.py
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


def main():
    t0 = time.time()
    log("=" * 100)
    log("QB-I / 0: КОНТРОЛЬ ЧИСЕЛ И СТАТИСТИКА NEYAVNOGO ЦЕНТРА")
    log("=" * 100)

    g = Q.gemma_tensors(256)
    nw = sum(v[0].size for v in g.values())
    log(f"\ngemma-2b Q4_K_M: {len(g)} Q4_K-тензоров, {nw/1e6:.2f}M весов")
    for nm, (w, q0, s0, b0, K) in g.items():
        log(f"  {nm:24s} K={K:6d} групп={w.shape[0]:7d} s_med={np.median(s0):.3e}")

    # ---------------------------------------------------------------- 1
    log("\n1. КОНТРОЛЬ: повторяем отправную точку (REPACK, как bench/qb)")
    log(f"{'вариант':>22} {'bpw':>7} {'rel_rmse':>11}")
    ref = [("8+8 signed (QB-88)", dict(bits_s=8, bits_b=8, signed_s=True)),
           ("6+6 u†", dict(bits_s=6, bits_b=6, b_mag=True)),
           ("6+5 u†", dict(bits_s=6, bits_b=5, b_mag=True)),
           ("6+4 u† (a)", dict(bits_s=6, bits_b=4, b_mag=True)),
           ("6+3 u†", dict(bits_s=6, bits_b=3, b_mag=True))]
    res = {}
    for lab, o in ref:
        pairs = [(w, Q.run_scheme(w, s_in=s0, b_in=b0, q0=q0, **o)["rec"])
                 for w, q0, s0, b0, K in g.values()]
        res[lab] = Q.pooled(pairs)[0]
        log(f"{lab:>22} {Q.bpw(o['bits_s'], o['bits_b']):7.4f} {res[lab]:11.4e}")
    for lab, cval in (("6+4 + mean (b)", "mean"), ("6+4 + центр 7.5", 7.5)):
        pairs = [(w, Q.run_scheme(w, bits_s=6, bits_b=4, center=cval, s_in=s0, b_in=b0,
                                  q0=q0)["rec"]) for w, q0, s0, b0, K in g.values()]
        res[lab] = Q.pooled(pairs)[0]
        log(f"{lab:>22} {Q.bpw(6, 4):7.4f} {res[lab]:11.4e}")
    ok = (abs(res["8+8 signed (QB-88)"] - 1.537e-2) < 2e-4
          and res["6+6 u†"] == 0.0
          and abs(res["6+4 u† (a)"] - 6.920e-2) < 2e-4
          and abs(res["6+4 + mean (b)"] - 1.150e-2) < 2e-4)
    log(f"  контроль сходится с отправной точкой: {ok}")

    # ---------------------------------------------------------------- 2
    log("\n2. Sum(q0) - 240 У НАСТОЯЩИХ Q4_K-КОДОВ (сколько шагов нужно, чтобы mean(q)=7.5)")
    log(f"{'тензор':24s} {'mean(q0)':>9} {'std':>6} {'E[S-240]':>9} {'std[S-240]':>10} "
        f"{'p50|S-240|':>10} {'p95|S-240|':>10}")
    allS = []
    for nm, (w, q0, s0, b0, K) in g.items():
        S = q0.sum(1).astype(np.int64) - 240
        allS.append(S)
        mq = q0.mean(1)
        log(f"{nm:24s} {mq.mean():9.3f} {mq.std():6.3f} {S.mean():9.2f} {S.std():10.2f} "
            f"{np.percentile(np.abs(S), 50):10.1f} {np.percentile(np.abs(S), 95):10.1f}")
    allS = np.concatenate(allS)
    log(f"{'ВСЕ':24s} {'':9s} {'':6s} {allS.mean():9.2f} {allS.std():10.2f} "
        f"{np.percentile(np.abs(allS), 50):10.1f} {np.percentile(np.abs(allS), 95):10.1f}")
    log(f"  гистограмма |S-240|: 0:{np.mean(allS == 0)*100:.1f}%  <=2:{np.mean(np.abs(allS)<=2)*100:.1f}%"
        f"  <=4:{np.mean(np.abs(allS)<=4)*100:.1f}%  <=8:{np.mean(np.abs(allS)<=8)*100:.1f}%"
        f"  <=16:{np.mean(np.abs(allS)<=16)*100:.1f}%")
    log("  => mean(q0) уже ~7.25-7.4, т.е. до 7.5 нужно сдвинуть всего 2-5 кодов из 32.")

    # ---------------------------------------------------------------- 3
    log("\n3. ПОЧЕМУ ЦЕНТРИРОВАНИЕ РАБОТАЕТ: масштаб c vs b (REPACK)")
    log(f"{'тензор':24s} {'med|c|/s':>9} {'p95|c|/s':>9} {'max|c|/smax_sb':>15} "
        f"{'max|b|/smax_sb':>15} {'max|c|/smax (mean)':>18}")
    for nm, (w, q0, s0, b0, K) in g.items():
        ng = w.shape[0]
        s0f = s0.astype(np.float64); b0f = b0.astype(np.float64)
        sb_n = ng // 8 * 8
        smax = s0f[:sb_n].reshape(-1, 8).max(1)
        c75 = (b0f + 7.5 * s0f)
        mu = q0.mean(1)
        cmu = b0f + mu * s0f
        m75 = np.abs(c75[:sb_n].reshape(-1, 8)).max(1)
        mmu = np.abs(cmu[:sb_n].reshape(-1, 8)).max(1)
        mb = np.abs(b0f[:sb_n].reshape(-1, 8)).max(1)
        log(f"{nm:24s} {np.median(np.abs(c75)/s0f):9.3f} {np.percentile(np.abs(c75)/s0f,95):9.3f} "
            f"{np.median(m75/smax):15.3f} {np.median(mb/smax):15.3f} {np.median(mmu/smax):18.3f}")
    log("  max|c| в суперблоке (от него считается fp16-опора) у центра mean в ~2-3 раза")
    log("  меньше, чем у фиксированного 7.5, и в ~5 раз меньше, чем у b. Отсюда и выигрыш.")

    # ---------------------------------------------------------------- 4
    log("\n4. ЧИСТАЯ ЦЕНА ОГРАНИЧЕНИЯ Sum(q)=240 (оракульные s,c: fp32, без сеток)")
    log("   один и тот же Q4_K-тензор; q или свободные, или с Sum=240; c = mean(w).")
    log(f"{'тензор':24s} {'своб. q':>10} {'Sum=240':>10} {'Δ':>8} {'сдвиг S':>8}")
    tot = []
    for nm, (w, q0, s0, b0, K) in g.items():
        w = w.astype(np.float64)
        s_c = s0.astype(np.float64)[:, None]
        # оракульные параметры: s точный Q4_K, c = mean(w) (fp32)
        c_or = w.mean(1)
        x = (w - c_or[:, None]) / s_c + 7.5
        q_free = np.clip(np.rint(x), 0, 15).astype(np.uint8)
        rec_free = s_c * (q_free - 7.5) + c_or[:, None]
        q_con = Q.q_sum_constrained(x, 240.0, 0.0)
        rec_con = s_c * (q_con - 7.5) + c_or[:, None]
        e0, e1 = Q.rel(w, rec_free), Q.rel(w, rec_con)
        tot.append((e0, e1))
        log(f"{nm:24s} {e0:10.4e} {e1:10.4e} {100*(e1/e0-1):+7.1f}% "
            f"{np.median(np.abs(q_con.sum(1)-240)):8.1f}")
    log(f"{'ВСЕ (pooled)':24s} {np.mean([t[0] for t in tot]):10.4e} "
        f"{np.mean([t[1] for t in tot]):10.4e}")

    out = {"ref": res,
           "S240_mean": float(allS.mean()), "S240_std": float(allS.std()),
           "S240_p95abs": float(np.percentile(np.abs(allS), 95))}
    (HERE / "qi0_probe.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (HERE / "qi0_probe.log").write_text("\n".join(LOG), encoding="utf-8")
    log(f"\n# elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
