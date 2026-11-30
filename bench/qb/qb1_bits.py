#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""QB-56 (направление 1): РАЗНАЯ БИТНОСТЬ scale и bias на целочисленной сетке.

Схема: группа 32, код q 4 бита; на 256 весов — два глобальных fp16 (ds, db);
s и b каждой группы — целые коды шириной bits_s / bits_b (без padding).
bpw = 4 + (bs+bb)/32 + 2*16/256/32.

Каждая комбинация проверяется ЭКСПЕРИМЕНТАЛЬНО: настоящие (s,b) из Q4_K-блоков
кодируются на целочисленную сетку, декодируются, q пересчитывается, считается
rel_rmse к тому же fp32 (w = q0*s0+b0).

Запуск: py -3.11 bench/qb/qb1_bits.py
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


# label, bs, bb, opts
SPECS = [
    ("8+8 s", 8, 8, dict(signed_s=True)),                    # текущий QB-88
    ("8+8 u", 8, 8, dict(signed_s=False)),
    ("8+6 u", 8, 6, dict(signed_s=False)),
    ("8+4 u", 8, 4, dict(signed_s=False)),                   # INT8 scale + INT4 bias
    ("7+7 s", 7, 7, dict(signed_s=True)),
    ("7+7 u", 7, 7, dict(signed_s=False)),
    ("7+7 u†", 7, 7, dict(signed_s=False, b_mag=True)),
    ("7+5 u", 7, 5, dict(signed_s=False)),
    ("6+6 s", 6, 6, dict(signed_s=True)),
    ("6+6 u", 6, 6, dict(signed_s=False)),
    ("6+6 u†", 6, 6, dict(signed_s=False, b_mag=True)),
    ("6+4 u", 6, 4, dict(signed_s=False)),
    ("6+4 u†", 6, 4, dict(signed_s=False, b_mag=True)),
    ("5+5 u", 5, 5, dict(signed_s=False)),
    ("4+4 u", 4, 4, dict(signed_s=False)),
]


def run_all(g, mode):
    """mode: 'repack' | 'fit' -> {label: (pooled, mean, per_tensor)}"""
    res = {}
    for lab, bs, bb, o in SPECS:
        per, pairs = {}, []
        for nm, (w, q0, s0, b0, K) in g.items():
            kw = dict(bits_s=bs, bits_b=bb, q_recompute=True, **o)
            if mode == "repack":
                kw.update(s_in=s0, b_in=b0, q0=q0)
            r = Q.run_scheme(w, **kw)
            per[nm] = r["rel"]
            pairs.append((w, r["rec"]))
        p, me = Q.pooled(pairs)
        res[lab] = (p, me, per)
    return res


def show(res, title, base="8+8 s"):
    log(title)
    b = res[base][0]
    log(f"{'вариант':>8} {'bpw':>7} {'pooled rel_rmse':>16} {'mean rel_rmse':>14} "
        f"{'Δ к 8+8s':>9} {'token_embd':>11} {'blk10.ffn_down':>15}")
    for lab, bs, bb, o in SPECS:
        p, m, per = res[lab]
        tok = per.get("token_embd.weight", float("nan"))
        dn = per.get("blk.10.ffn_down.weight", float("nan"))
        d = f"{100 * (p / b - 1):+8.1f}%" if base in res else "        -"
        log(f"{lab:>8} {Q.bpw(bs, bb):7.4f} {p:16.5f} {m:14.5f} {d:>9} {tok:11.4f} {dn:15.4f}")
    log("   † — знак bias несёт fp16-опора db (коды |b| беззнаковые); для Q4_K это всегда верно.")


def main():
    t0 = time.time()
    log("=" * 104)
    log("QB-56: РАЗНАЯ БИТНОСТЬ scale/bias НА ЦЕЛОЧИСЛЕННОЙ СЕТКЕ (группа 32, суперблок 256)")
    log("=" * 104)
    log("bpw = 4 + (bs+bb)/32 + 0.125.  Ошибка — добавка к 4-битной базе (истина = Q4_K-деквант).")

    g = Q.gemma_tensors(256)
    log(f"\ngemma-2b Q4_K_M: {len(g)} Q4_K-тензоров, "
        f"{sum(v[0].size for v in g.values()) / 1e6:.2f}M весов")
    for nm, (w, q0, s0, b0, K) in g.items():
        log(f"  {nm:24s} K={K:6d} групп={w.shape[0]:7d} s_med={np.median(s0):.3e} "
            f"b/s={np.median(b0) / np.median(s0):+.3f} |b|/s p95={np.percentile(np.abs(b0) / s0, 95):.2f}")

    # что такое метаданные Q4_K: 6-битные целые sc,m на fp16-опоре
    log("\nПРОВЕРКА СТРУКТУРЫ МЕТАДАННЫХ Q4_K (ключ ко всей таблице):")
    for bits in (5, 6, 7, 8):
        errs = []
        for nm, (w, q0, s0, b0, K) in g.items():
            sd, _ = Q.enc(np.abs(s0), bits, signed=False)
            bd, _ = Q.enc(np.abs(b0), bits, signed=False)
            errs.append(max(np.abs(sd - np.abs(s0)).max(), np.abs(bd - np.abs(b0)).max()))
        log(f"  сетка {bits} бит unsigned: max|s_dec-s| = {max(errs):.3e}")
    log("  => s и b из Q4_K — это 6-битные целые (0..63) на общей fp16-опоре, причём")
    log("     в каждом суперблоке max(код) = 63. Поэтому сетка ровно на 64 уровня")
    log("     воспроизводит метаданные БЕЗ ОШИБКИ, а сетки 128/256 уровней (8 бит)")
    log("     с ней РАССОГЛАСОВАНЫ и добавляют шум. 7 бит signed = тоже 63 уровня.")

    # ---- 1) REPACK
    res_r = run_all(g, "repack")
    log("")
    show(res_r, "1. REPACK из Q4_K (путь реального репака файла; ошибка = только метаданные)")
    log("\n  Главное: 8+8 (текущий QB-88) — ХУЖЕ, чем 6+6 при меньшем bpw:")
    log(f"    8+8 signed 4.625 bpw: {res_r['8+8 s'][0]:.4e}")
    log(f"    6+6 unsigned 4.5 bpw: {res_r['6+6 u'][0]:.4e}  (с db<0: {res_r['6+6 u†'][0]:.4e})")
    log(f"    7+7 signed 4.5625:    {res_r['7+7 s'][0]:.4e}")

    # ---- 2) FIT (с нуля)
    res_f = run_all(g, "fit")
    log("")
    show(res_f, "2. FIT из весов gemma (с нуля; включает штраф повторного фита ~3e-2, README 4b)")
    log("  Здесь решётка Q4_K уже «размыта» фитом, и картина другая: 8 бит заметно лучше 6.")
    log("  Это цена квантования с нуля, а не свойство схемы метаданных.")

    # ---- 3) Qwen fp16
    qw = Q.qwen_tensors(256)
    qg = {nm: (v[0], None, None, None, v[1]) for nm, v in qw.items()}
    log(f"\nQwen2.5-0.5B fp16: {len(qg)} тензоров, "
        f"{sum(v[0].size for v in qg.values()) / 1e6:.2f}M весов (истина = fp16, "
        f"'пол' 4 бит = 0.072)")
    qres = run_all(qg, "fit")
    log("")
    show(qres, "3. Qwen fp16, квантование с нуля (ошибка АБСОЛЮТНАЯ к fp16)", base="8+8 u")
    # вклад самих метаданных: sqrt(total^2 - floor^2)
    floor = min(qres[l][0] for l in qres)
    log(f"\n  Пол 4-битного квантования (минимум по таблице) = {floor:.4f}.")
    log(f"{'вариант':>8} {'bpw':>7} {'total':>9} {'вклад метаданных':>17} {'Δ total':>9}")
    b0_ = qres["8+8 u"][0]
    for lab, bs, bb, o in SPECS:
        tot = qres[lab][0]
        meta = float(np.sqrt(max(tot * tot - floor * floor, 0.0)))
        log(f"{lab:>8} {Q.bpw(bs, bb):7.4f} {tot:9.5f} {meta:17.5f} "
            f"{100 * (tot / b0_ - 1):+8.1f}%")
    log("  => на fp16-весах выбор 6+6 стоит +3.8 % ПОЛНОЙ ошибки (метаданные 2.6e-2 против")
    log("     1.6e-2 у 8+8), т.е. в 12 раз меньше 4-битного пола 0.072. 8+4 (INT8+INT4) — +18 %.")

    # ---- 4) время
    log("")
    log("=" * 104)
    log("4. ВРЕМЯ НА ТЕНЗОР vs Q4_K (время ∝ bpw / ГБ/с)")
    log("=" * 104)
    log("  A row-major:  ГБ/с = 359.1 (замер QB-88); Q4_K = 326.8")
    log("  B transposed: ГБ/с = 421 (проба); Q4_K = 379")
    log(f"\n{'вариант':>8} {'bpw':>7} {'t/tens A':>9} {'порог A':>8} {'t/tens B':>9} {'порог B':>8}")
    seen = set()
    for lab, bs, bb, o in SPECS:
        if (bs, bb) in seen:
            continue
        seen.add((bs, bb))
        bwp = Q.bpw(bs, bb)
        log(f"{lab:>8} {bwp:7.4f} {bwp/359.1*326.8/4.5:9.3f} {326.8*bwp/4.5:8.1f} "
            f"{bwp/421.0*379.0/4.5:9.3f} {379.0*bwp/4.5:8.1f}")

    out = {
        "repack": {lab: res_r[lab][0] for lab in res_r},
        "repack_per_tensor": {lab: res_r[lab][2] for lab in res_r},
        "fit_gemma": {lab: res_f[lab][0] for lab in res_f},
        "qwen": {lab: qres[lab][0] for lab in qres},
    }
    p = HERE / "qb1_bits.json"
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    (HERE / "qb1_bits.log").write_text("\n".join(LOG), encoding="utf-8")
    log(f"\n# elapsed {time.time()-t0:.1f}s -> {p.name}")


if __name__ == "__main__":
    main()
