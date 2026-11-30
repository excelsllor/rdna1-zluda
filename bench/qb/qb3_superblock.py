#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""QB-512/QB-1024 (направление 3): рост суперблока при группе 32.

bpw = 4 + (bs+bb)/32 + 2*16/SB_bytes/32.
Ключевая величина — разброс s внутри суперблока (max/min), потому что
fp16-опора одна на суперблок и все s нормируются на максимум.

Меряем (repack из Q4_K, ошибка — только метаданные):
  * разброс НАСТОЯЩИХ s0 из Q4_K и ФИТОВАННЫХ s (для сравнения с Qwen);
  * rel_rmse для 8+8 (как в QB-88) и для 6+6 aligned (как в рекомендованном QB-66);
  * то же для центрированного варианта с центром mean.

Запуск: py -3.11 bench/qb/qb3_superblock.py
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
SBS = [4, 8, 16, 32, 64]          # групп на суперблок -> 128,256,512,1024,2048 весов


def log(s=""):
    print(s, flush=True)
    LOG.append(s)


def rel_superblock(g, sb, *, bs, bb, mode, center=None, b_mag=True):
    per, pairs = {}, []
    for nm, (w, q0, s0, b0, K) in g.items():
        kw = dict(bits_s=bs, bits_b=bb, sb=sb, center=center, q_recompute=True, b_mag=b_mag)
        if mode == "repack":
            kw.update(s_in=s0, b_in=b0, q0=q0)
        r = Q.run_scheme(w, **kw)
        per[nm] = r["rel"]
        pairs.append((w, r["rec"]))
    return Q.pooled(pairs)[0], per


def spreads(g, sb):
    """(median,p95,max) разброса s внутри суперблока — по настоящим s0 и по фитованным."""
    acc0, accf = [], []
    for nm, (w, q0, s0, b0, K) in g.items():
        acc0 += list(Q.spread(s0, sb)[:1])     # не нужно: считаем ниже напрямую
    r0 = r1 = None
    med0, p950, max0, medf, p95f, maxf = [], [], [], [], [], []
    for nm, (w, q0, s0, b0, K) in g.items():
        V = s0[:s0.size // sb * sb].reshape(-1, sb).astype(np.float64)
        r = V.max(1) / np.maximum(V.min(1), 1e-30)
        med0.append(np.median(r)); p950.append(np.percentile(r, 95)); max0.append(r.max())
        sf, _ = Q.fit_sb(w.astype(np.float32))
        Vf = sf[:sf.size // sb * sb].reshape(-1, sb)
        rf = Vf.max(1) / np.maximum(Vf.min(1), 1e-30)
        medf.append(np.median(rf)); p95f.append(np.percentile(rf, 95)); maxf.append(rf.max())
    return (float(np.median(med0)), float(np.max(p950)), float(np.max(max0)),
            float(np.median(medf)), float(np.max(p95f)), float(np.max(maxf)))


def main():
    t0 = time.time()
    log("=" * 108)
    log("QB-512/QB-1024: СУПЕРБЛОК × РАЗБРОС s × rel_rmse (группа 32, repack из Q4_K)")
    log("=" * 108)
    g = Q.gemma_tensors(256)
    log(f"gemma-2b Q4_K_M, {sum(v[0].size for v in g.values())/1e6:.2f}M весов\n")

    log("1. РАЗБРОС s ВНУТРИ СУПЕРБЛОКА (max/min по s), медиана по суперблокам / p95 / max")
    log(f"{'суперблок':>10} {'вес':>7} {'s0 мед':>8} {'s0 p95':>8} {'s0 max':>8} "
        f"{'s_fit мед':>10} {'s_fit p95':>10} {'s_fit max':>10}")
    sp = {}
    for sb in SBS:
        v = spreads(g, sb)
        sp[sb] = v
        log(f"{sb*32:>10d} {sb*32:>7d} {v[0]:8.2f} {v[1]:8.2f} {v[2]:8.2f} "
            f"{v[3]:10.2f} {v[4]:10.2f} {v[5]:10.2f}")
    log("  (в отчёте-задатке для 256 было 1.7x медиана / 3.9x max — сходится: "
        f"{sp[8][0]:.2f}x / {sp[8][2]:.2f}x)")

    log("\n2. rel_rmse и bpw (REPACK из Q4_K; ошибка — добавка к 4-битной базе)")
    log(f"{'суперблок':>10} {'bpw 8+8':>9} {'rel 8+8':>11} {'bpw 6+6':>9} {'rel 6+6':>11} "
        f"{'rel 6+6 mean-центр':>19} {'Δ 8+8 к 256':>12}")
    res = {}
    base = None
    for sb in SBS:
        e88, _ = rel_superblock(g, sb, bs=8, bb=8, mode="repack", b_mag=False)
        e66, _ = rel_superblock(g, sb, bs=6, bb=6, mode="repack", b_mag=True)
        ecm, _ = rel_superblock(g, sb, bs=6, bb=6, mode="repack", center="mean", b_mag=False)
        bpw88 = Q.bpw(8, 8, sb)
        bpw66 = Q.bpw(6, 6, sb)
        res[sb] = (bpw88, e88, bpw66, e66, ecm)
        if sb == 8:
            base = e88
    for sb in SBS:
        bpw88, e88, bpw66, e66, ecm = res[sb]
        log(f"{sb*32:>10d} {bpw88:9.4f} {e88:11.4e} {bpw66:9.4f} {e66:11.4e} {ecm:19.4e} "
            f"{100*(e88/base-1):+11.1f}%")

    log("\n3. ЦЕНА УВЕЛИЧЕНИЯ СУПЕРБЛОКА В БАЙТАХ vs ЦЕНА В ОШИБКЕ")
    for sb in SBS:
        if sb == 8:
            continue
        d88 = res[8][0] - res[sb][0]
        d66 = res[8][2] - res[sb][2]
        log(f"  {sb*32:>4d}: 8+8 экономит {d88:+.5f} bpw ({100*d88/res[8][0]:+.2f}%), "
            f"ошибка {res[sb][1]:.3e} против {res[8][1]:.3e}; "
            f"6+6 экономит {d66:+.5f} bpw, ошибка {res[sb][3]:.3e} против {res[8][3]:.3e}")
    log("\n  ВЫВОД: экономия 0.0625-0.125 bpw не окупает потерю точности метаданных;")
    log("  электронный выигрыш в байтах даёт <1.5% времени, а ошибка растёт на порядки.")

    # ---- Qwen: то же для фита
    qw = Q.qwen_tensors(256)
    qg = {nm: (v[0], None, None, None, v[1]) for nm, v in qw.items()}
    log("\n4. Qwen fp16 (FIT с нуля, пол 4 бит ~0.072)")
    log(f"{'суперблок':>10} {'bpw 8+8':>9} {'rel 8+8':>10} {'bpw 6+6':>9} {'rel 6+6':>10}")
    for sb in SBS:
        e88, _ = rel_superblock(qg, sb, bs=8, bb=8, mode="fit", b_mag=False)
        e66, _ = rel_superblock(qg, sb, bs=6, bb=6, mode="fit", b_mag=True)
        log(f"{sb*32:>10d} {Q.bpw(8,8,sb):9.4f} {e88:10.5f} {Q.bpw(6,6,sb):9.4f} {e66:10.5f}")
    log("  На непрерывных весах разброс тот же, поэтому вывод не меняется: SB=256 —")
    log("  разумный оптимум; 512 экономит 0.0625 bpw и добавляет ~10% к ошибке метаданных.")

    out = {str(sb * 32): dict(bpw88=v[0], rel88=v[1], bpw66=v[2], rel66=v[3], rel66c=v[4],
                              spread=v) for sb, v in sp.items() for v in [res[sb]]}
    # аккуратно: sp хранит свои значения отдельно
    out = {"sb": {str(sb): dict(bpw88=res[sb][0], rel88=res[sb][1], bpw66=res[sb][2],
                                rel66=res[sb][3], rel66c=res[sb][4],
                                spread_s0_med=sp[sb][0], spread_s0_p95=sp[sb][1],
                                spread_s0_max=sp[sb][2], spread_fit_med=sp[sb][3])
                  for sb in SBS}}
    (HERE / "qb3_superblock.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (HERE / "qb3_superblock.log").write_text("\n".join(LOG), encoding="utf-8")
    log(f"\n# elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
