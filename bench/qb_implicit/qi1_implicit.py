#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""QB-I / 1: НЕЯВНЫЙ ЦЕНТР (главный эксперимент).

Гипотеза: вместо хранения mean(q) или его вычисления в ядре можно при
конвертации подобрать INT4-коды так, чтобы mean(q) = c0 (фиксированная
константа), и тогда c = mean(w) (мало), метаданных центра нет (0 бит) и
32 сложений в runtime нет (0 ALU).

Проверяем при одинаковом бюджете 4.4375 bpw (10 бит метаданных на группу):
  (а) 6+4 без центра        — 6.920e-2  (измерено ранее)
  (б) 6+4 + хранимый mean   — 1.150e-2  (эталон качества, 32 ALU)
  (7.5) 6+4 + фикс. центр   — 6.719e-2  (0 бит, 0 ALU, но центр «не тот»)
  (в) 6+4 + неявный центр   — ?  (Sum(q) = 240, tol = 0 / 0.5 / 1 / 2)

Дополнительно: диагностика (какое поле — s или c — даёт ошибку), чистая цена
ограничения на оракульных s,c и контроль на Qwen fp16.

Запуск: py -3.11 bench/qb_implicit/qi1_implicit.py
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
TOL = (0.0, 0.5, 1.0, 2.0)


def log(s=""):
    print(s, flush=True)
    LOG.append(s)


def repack_kw(v):
    w, q0, s0, b0 = v[:4]
    return dict(s_in=s0, b_in=b0, q0=q0)


def pool(g, fn):
    """fn(w, q0, s0, b0) -> rec; -> pooled rel + per-tensor dict"""
    per, pairs = {}, []
    for nm, v in g.items():
        rec = fn(*v[:4])
        per[nm] = Q.rel(v[0], rec)
        pairs.append((v[0], rec))
    return Q.pooled(pairs)[0], per


def main():
    t0 = time.time()
    log("=" * 104)
    log("QB-I / 1: НЕЯВНЫЙ ЦЕНТР — ограничение Sum(q) вместо хранения/счёта mean(q)")
    log("=" * 104)
    g = Q.gemma_tensors(256)
    nw = sum(v[0].size for v in g.values())
    log(f"\ngemma-2b Q4_K_M, REPACK: {len(g)} тензоров, {nw/1e6:.2f}M весов "
        f"({sum(v[0].shape[0] for v in g.values())} групп)")
    qw = Q.qwen_tensors(256)
    log(f"Qwen2.5-0.5B fp16 (контроль): {len(qw)} тензоров, "
        f"{sum(v[0].size for v in qw.values())/1e6:.2f}M весов")

    # ================================================================ 1
    log("\n" + "-" * 104)
    log("1. ОТКУДА БЕРЁТСЯ ВЫИГРЫШ ЦЕНТРИРОВАНИЯ: разложение по полям (6+4, gemma REPACK)")
    log("-" * 104)
    log(f"{'центр':>8} {'s':>7} {'c':>7} {'rel_rmse':>11}  смысл")
    rows = []
    for cname, cval in (("7.5", 7.5), ("mean", "mean")):
        for es, ec, note in ((False, False, "рабочий режим: оба поля на сетке"),
                             (False, True, "c оракульный -> цена ТОЛЬКО сетки s"),
                             (True, False, "s оракульный -> цена ТОЛЬКО сетки c"),
                             (True, True, "оба оракульные (fp32) -> floor семейства")):
            e, per = pool(g, lambda w, q0, s0, b0, cval=cval, es=es, ec=ec:
                          Q.fit_centered(w, 6, 4, center=cval, exact_s=es, exact_c=ec,
                                         iters=2, s_in=s0, b_in=b0, q0=q0)["rec"])
            rows.append(dict(center=cname, exact_s=es, exact_c=ec, rel=e))
            log(f"{cname:>8} {('fp32' if es else '6бит'):>7} {('fp32' if ec else '4бит'):>7} "
                f"{e:11.4e}  {note}")
    # floor «фиксированного/неявного центра» без квантования метаданных вообще
    log("  Смысл: при фиксированном центре ТОЧНОЕ представление существует (c несёт")
    log("  член s*(7.5-mean(q))), поэтому floor по метаданным = 0. Вся потеря — это")
    log("  ошибка 4-битной сетки c, которой приходится покрывать |c| ~ 2-4*s, тогда")
    log("  как при центре mean(q) |c| = |mean(w)| ~ 0.6*s. Один и тот же формат, разные")
    log("  требования к полю c => 5.7x по ошибке.")
    log("  ВЫВОД: при центре mean(q) ошибку даёт ТОЛЬКО 4-битное поле c (1.16e-2), s точна.")
    log("  При центре 7.5 точное представление есть (c fp32 -> 0), но 4-битная сетка c")
    log("  обязана покрыть |c| ~ 2-4*s и даёт 6.6e-2.")

    # ================================================================ 2
    log("\n" + "-" * 104)
    log("2. ГЛАВНАЯ ТАБЛИЦА: 4.4375 bpw = 6+4 (+0.125 fp16-опоры), tol = допуск |mean(q)-c0|")
    log("-" * 104)
    log(f"{'вариант':>34} {'bpw':>7} {'rel_rmse':>11} {'Δ к (а)':>9} {'Δ к (б)':>9} "
        f"{'сдвинуто кодов':>15} {'|S-240|':>8}")
    main_rows = []

    # (а) без центра
    ea, pera = pool(g, lambda w, q0, s0, b0: Q.run_scheme(
        w, bits_s=6, bits_b=4, b_mag=True, **repack_kw((w, q0, s0, b0)))["rec"])
    main_rows.append(("(а) 6+4 без центра", 4.4375, ea, None, None))
    log(f"{'(а) 6+4 без центра':>34} {4.4375:7.4f} {ea:11.4e} {'—':>9} "
        f"{100*(ea/ea-1):+8.1f}% {'—':>15} {'—':>8}")
    # (б) хранимый mean
    eb, perb = pool(g, lambda w, q0, s0, b0: Q.run_scheme(
        w, bits_s=6, bits_b=4, center="mean", q_recompute=True,
        s_in=s0, b_in=b0, q0=q0)["rec"])
    main_rows.append(("(б) 6+4 + хранимый mean(q)", 4.4375, eb, None, None))
    log(f"{'(б) 6+4 + хранимый mean(q)':>34} {4.4375:7.4f} {eb:11.4e} "
        f"{100*(eb/ea-1):+8.1f}% {0.0:+8.1f}% {'0 (mu из кодов)':>15} {'0':>8}")
    # (7.5) фиксированный центр без ограничения
    e75, per75 = pool(g, lambda w, q0, s0, b0: Q.run_scheme(
        w, bits_s=6, bits_b=4, center=7.5, q_recompute=True,
        s_in=s0, b_in=b0)["rec"])
    main_rows.append(("(7.5) 6+4 фикс. центр 7.5", 4.4375, e75, None, None))
    log(f"{'(7.5) 6+4 фикс. центр 7.5':>34} {4.4375:7.4f} {e75:11.4e} "
        f"{100*(e75/ea-1):+8.1f}% {100*(e75/eb-1):+8.1f}% {'0':>15} {'—':>8}")

    # (в) неявный центр
    imp = {}
    for bs, bc in ((6, 4), (5, 5)):
        for tol in TOL:
            per, pairs, tot, dev, sh, extra = {}, [], 0.0, 0, 0.0, 0.0
            for nm, (w, q0, s0, b0, K) in g.items():
                r = Q.fit_implicit(w, bits_s=bs, bits_c=bc, c0=7.5, tol=tol, iters=2,
                                   s_init=s0, c_init=b0 + s0 * 7.5)
                per[nm] = r["rel"]
                pairs.append((w, r["rec"]))
                dev += int(np.abs(r["sum_dev"]).sum())
                sh += r["shift"]["mean_abs_shift"] * w.shape[0]
                extra += r["shift"]["nshift"] * w.shape[0]
                tot += w.shape[0]
            e = Q.pooled(pairs)[0]
            imp[(bs, bc, tol)] = e
            lab = f"(в) {bs}+{bc} неявный центр, tol={tol}"
            main_rows.append((lab, 4.4375 if bs + bc == 10 else Q.bpw(bs, bc), e, None, None))
            log(f"{lab:>34} {Q.bpw(bs, bc):7.4f} {e:11.4e} {100*(e/ea-1):+8.1f}% "
                f"{100*(e/eb-1):+8.1f}% {100*extra/tot:14.1f}% {dev/tot:8.2f}")

    log("\n  сдвинуто кодов = доля кодов, которые ограничение сдвинуло относительно")
    log("  свободного округления; |S-240| = средний остаточный разброс суммы в окне.")

    # ================================================================ 3
    log("\n" + "-" * 104)
    log("3. ЧИСТАЯ ЦЕНА ОГРАНИЧЕНИЯ Sum(q)=240 (оракульные s,c в fp32, только коды)")
    log("-" * 104)
    log("   Сколько стоит сама идея «подкрутить коды»: s (из Q4_K) и c (МНК) точные,")
    log("   q либо свободны, либо с Sum(q)=240.  Это НЕ зависит от битов метаданных.")
    log(f"{'тензор':24s} {'своб. q':>10} {'Sum=240':>10} {'рост':>9} {'сдвиг/код':>10} "
        f"{'доля сдвинутых':>15}")
    cf = []
    for nm, (w, q0, s0, b0, K) in g.items():
        e0, e1, st = Q.oracle_constraint_cost(w.astype(np.float64), 7.5, 0.0,
                                             s0=s0.astype(np.float64), q0=q0)
        cf.append((e0, e1))
        gr = f"{100*(e1/e0-1):+7.1f}%" if e0 > 1e-12 else "   (0->X)"
        log(f"{nm:24s} {e0:10.4e} {e1:10.4e} {gr:>9} "
            f"{st['mean_abs_shift']:10.2f} {100*st['nshift']:14.1f}%")
    log(f"  => при fp32 s,c свободный прогон ТОЧЕН ({np.mean([c[0] for c in cf]):.1e}), а с")
    log(f"     ограничением Sum(q)=240 ошибка {np.mean([c[1] for c in cf]):.4e} — это чистый вклад")
    log("     «подкрутки среднего кодов», без всяких битов метаданных.")
    log("  Т.е. ограничение — НЕ бесплатная операция: оно тратит разрешение 4-битных")
    log("  кодов, которого и так впритык, и делает это хуже, чем экономит.")
    log("  Неявный центр — строгое подмножество режима «фиксированный центр 7.5»")
    log("  (тот же декодер + ограничение на q), поэтому его оптимум НЕ МОЖЕТ быть")
    log("  лучше 6.72e-2, а на практике он хуже (1.24e-1).")

    # ================================================================ 4
    log("\n" + "-" * 104)
    log("4. КОНТРОЛЬ НА Qwen fp16 (квантование с нуля; пол 4 бита ~0.072)")
    log("-" * 104)
    qg = {nm: (v[0], None, None, None, v[1]) for nm, v in qw.items()}
    qrows = []
    e_a = pool(qg, lambda w, q0, s0, b0: Q.run_scheme(w, bits_s=6, bits_b=4,
                                                      b_mag=True)["rec"])[0]
    e_b = pool(qg, lambda w, q0, s0, b0: Q.run_scheme(w, bits_s=6, bits_b=4,
                                                      center="mean")["rec"])[0]
    e_75 = pool(qg, lambda w, q0, s0, b0: Q.run_scheme(w, bits_s=6, bits_b=4,
                                                       center=7.5)["rec"])[0]
    log(f"{'(а) 6+4 без центра':>34} {4.4375:7.4f} {e_a:11.5f}")
    log(f"{'(б) 6+4 + хранимый mean(q)':>34} {4.4375:7.4f} {e_b:11.5f} "
        f"{100*(e_b/e_a-1):+8.1f}%")
    log(f"{'(7.5) 6+4 фикс. центр 7.5':>34} {4.4375:7.4f} {e_75:11.5f} "
        f"{100*(e_75/e_a-1):+8.1f}%")
    qimp = {}
    for tol in TOL:
        per, pairs, extra, tot = {}, [], 0., 0
        for nm, (w, K, nr) in qw.items():
            r = Q.fit_implicit(w, bits_s=6, bits_c=4, c0=7.5, tol=tol, iters=2)
            per[nm] = r["rel"]
            pairs.append((w, r["rec"]))
            extra += r["shift"]["nshift"] * w.shape[0]
            tot += w.shape[0]
        e = Q.pooled(pairs)[0]
        qimp[tol] = e
        log(f"{f'(в) 6+4 неявный центр, tol={tol}':>34} {4.4375:7.4f} {e:11.5f} "
            f"{100*(e/e_a-1):+8.1f}% (к (б): {100*(e/e_b-1):+7.1f}%) "
            f"сдвинуто {100*extra/tot:5.1f}%")

    # ================================================================ 5
    log("\n" + "-" * 104)
    log("5. ВЕРДИКТ ПО НЕЯВНОМУ ЦЕНТРУ")
    log("-" * 104)
    best = min(imp.items(), key=lambda kv: kv[1])
    log(f"  (в) лучший вариант: bits {best[0][0]}+{best[0][1]}, tol={best[0][2]}, "
        f"rel {best[1]:.4e}")
    log(f"  (а) 6+4 без центра {ea:.4e}; (б) хранимый mean {eb:.4e}; фикс. 7.5 {e75:.4e}")
    log(f"  критерий (в) <= 1.5e-2: {'ВЫПОЛНЕН' if best[1] <= 1.5e-2 else 'НЕ ВЫПОЛНЕН'} "
        f"(лучшее значение {best[1]:.3e}, это в {best[1]/1.5e-2:.1f}x выше критерия)")
    log("  Причина: mean(q) по группам уже НЕ 7.5 (std 1.2-2.0, медиана |Sum(q)-240| = 27")
    log("  шагов), поэтому ограничение двигает 67-76% кодов на целый шаг (раздел 3);")
    log("  один шаг стоит ~1*s^2, а вся экономия mean-центра — ~2.8e-3*s^2 на вес.")
    log("  Неявный центр не заменяет mean(q) — он его портит.")

    out = {"decomp": rows,
           "main": [{"lab": r[0], "bpw": r[1], "rel": r[2]} for r in main_rows],
           "implicit_gemma": {f"{k[0]}+{k[1]}|tol{k[2]}": v for k, v in imp.items()},
           "qwen": {"none": e_a, "mean": e_b, "fix75": e_75,
                    "implicit": {f"tol{k}": v for k, v in qimp.items()}},
           "oracle_constraint": cf}
    (HERE / "qi1_implicit.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (HERE / "qi1_implicit.log").write_text("\n".join(LOG), encoding="utf-8")
    log(f"\n# elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
