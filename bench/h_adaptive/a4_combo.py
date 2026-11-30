#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""4. Combination of the winners: rotation + centre + 6+6 -> bpw / error / time.

Per-shape time model for gemma-2b: Q4_K row-major 326.8 GB/s (measured),
QB-88 359.1 GB/s (85.3% of the 421 GB/s ceiling), transposed Q4_K 379 GB/s.
tok/s via Amdahl (matvec = 58% of the 6.96 ms decode, base 143.7 tok/s).

Run: py -3.11 a4_combo.py [--rows 384]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import ha_lib as H
import qb_lib as Q

HERE = Path(__file__).resolve().parent
LOG = []
BLOCK = 128
BAR = 421.0
QB88 = 359.1
TENSORS = [("g", "token_embd.weight", "tok"), ("g", "blk.0.ffn_gate.weight", "gate"),
           ("g", "blk.10.ffn_down.weight", "down"), ("g", "blk.0.attn_q.weight", "q"),
           ("q", "model.embed_tokens.weight", "tok"),
           ("q", "model.layers.10.mlp.gate_proj.weight", "gate"),
           ("q", "model.layers.10.mlp.down_proj.weight", "down"),
           ("q", "model.layers.0.self_attn.q_proj.weight", "q")]
# (name, N, K, count, Q4_K GB/s measured on that shape)
# (name, N, K, count, Q4_K GB/s, QB-88 GB/s measured on the same shape)
SHAPES = [("lm_head", 256000, 2048, 1, 326.8, 359.1),
          ("ffn_gate+up", 16384, 2048, 36, 317.3, 321.8),
          ("ffn_down", 2048, 16384, 18, 338.3, 350.7),
          ("attn_qkv", 2560, 2048, 18, 326.8, 389.1),
          ("attn_out", 2048, 2048, 18, 326.8, 389.1)]


def log(s=""):
    print(s, flush=True)
    LOG.append(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=384)
    ap.add_argument("--out", default=str(HERE / "a4_combo.json"))
    a = ap.parse_args()
    t0 = time.time()
    seeds = {}
    p = HERE / "a1b_rotation_input.json"
    if p.exists():
        j = json.loads(p.read_text(encoding="utf-8"))
        for k, v in j.items():
            seeds[k] = v["D128"]["best_seed"]
    log("=" * 150)
    log("4. КОМБИНАЦИЯ: вращение H(128) + центр + 6+6  (4-бит asym G32)")
    log(f"   {a.rows} строк; ошибка rel_rmse (gemma = к Q4_K-декванту, Qwen = к fp16)")
    log("=" * 150)
    data = [(tag, name, role, H.load(tag, name, a.rows)) for tag, name, role in TENSORS]
    VAR = {}

    def run_variant(label, bpw, fn):
        per, nums, dens = {}, {"g": 0.0, "q": 0.0}, {"g": 0.0, "q": 0.0}
        for tag, name, role, w in data:
            r = fn(tag, name, w)
            per[f"{tag}|{role}"] = r["rel"]
            nums[tag] += r["num"]
            dens[tag] += r["den"]
        VAR[label] = dict(bpw=bpw, per=per,
                          pooled=H.sse_rel(nums["g"] + nums["q"], dens["g"] + dens["q"]),
                          gemma=H.sse_rel(nums["g"], dens["g"]),
                          qwen=H.sse_rel(nums["q"], dens["q"]))

    def qb88(tag, name, w):
        wg = np.ascontiguousarray(w.reshape(-1, 32))
        r = Q.run_scheme(wg, bits_s=8, bits_b=8, b_mag=True, q_recompute=True)
        d = (wg.astype(np.float64) - r["rec"]) ** 2
        return dict(rel=r["rel"], num=float(d.sum()),
                    den=float((wg.astype(np.float64) ** 2).sum()))

    def rot(w, seed=None):
        X = w if seed is None else w * H.signs(seed, w.shape[1])
        return H.fwht_block(X, BLOCK)

    def ctr(X, mode="code6", mu=7.5, bits=4, sb=6, cb=6):
        wg = np.ascontiguousarray(X.reshape(-1, 32))
        r = H.q_center(wg, bits=bits, mode=mode, mu_mode=mu, s_bits=sb, c_bits=cb)
        return dict(rel=r["rel"], num=r["num"], den=r["den"])

    run_variant("Q4_K (база)", 4.5, lambda t, n, w: dict(rel=0.0, num=0.0, den=1e-300))
    run_variant("QB-88 int8 s,b / 256", 4.625, qb88)
    run_variant("без вращения + 6+6 7.5", 4.5,
                lambda t, n, w: ctr(w, mode="code6", mu=7.5))
    run_variant("H + 4-бит asym, fp16 s,b", 5.0,
                lambda t, n, w: (lambda r: dict(rel=r[1], num=r[5], den=r[6]))(
                    H.qasym(rot(w), 4, 4, 3)))
    run_variant("H + центр 7.5, 6+6", 4.5,
                lambda t, n, w: ctr(rot(w), mode="code6", mu=7.5))
    run_variant("H + mean(q), 6+6", 4.5,
                lambda t, n, w: ctr(rot(w), mode="mean", mu="mean"))
    run_variant("H + без центра, s8", 4.3125,
                lambda t, n, w: ctr(rot(w), mode="nocent", mu=7.5, sb=8))
    run_variant("H + seed(D) на тензор, 6+6", 4.5,
                lambda t, n, w: ctr(rot(w, seeds.get(f"{t}|{n}")), mode="code6", mu=7.5))
    log(f"\n{'вариант':34s} {'bpw':>6} {'pooled':>9} {'gemma':>9} {'Qwen':>9} | "
        "per-tensor Qwen (tok/gate/down/q)")
    for k, v in VAR.items():
        qq = " ".join(f"{v['per'].get(f'q|{x}', float('nan')):.4f}" for x in ("tok", "gate", "down", "q"))
        log(f"{k:34s} {v['bpw']:6.3f} {v['pooled']:9.5f} {v['gemma']:9.5f} {v['qwen']:9.5f} | {qq}")

    # ---------------------------------------------------------------- time model
    log("")
    log("=" * 150)
    log("4b. ВРЕМЯ НА ТЕНЗОР (t ∝ bpw / ГБ/с); вариант = тот же GB/s, что у QB-88 (359.1)")
    log("=" * 150)
    tot_b = sum(N * K * 4.5 / 8 * c for _, N, K, c, _, _ in SHAPES)
    log(f"{'форма':12s} {'вес, МБ':>8} {'Q4_K мс':>8} {'вар мс':>8} {'Δ':>7} | "
        f"{'Q4K трансп мс':>13} {'вар трансп мс':>13} {'Δ':>7}")
    rows = []
    for nm, N, K, cnt, gb, gbq in SHAPES:
        b = N * K * 4.5 / 8 * cnt
        t_q = b / (gb * 1e9) * 1e3
        # variant: QB-88 bytes scaled by 4.5/4.625 at the *measured* QB GB/s of the shape
        t_v = b * (4.5 / 4.625) / (gbq * 1e9) * 1e3
        gbT = gb * (421.7 / 364.5)
        t_qT = b / (gbT * 1e9) * 1e3
        gbVT = gbq * (421.7 / 364.5)
        t_vT = b * (4.5 / 4.625) / (gbVT * 1e9) * 1e3
        rows.append((nm, b, t_q, t_v, t_qT, t_vT))
        log(f"{nm:12s} {b/1e6:8.1f} {t_q:8.3f} {t_v:8.3f} {t_v/t_q-1:+6.1%} | "
            f"{t_qT:13.3f} {t_vT:13.3f} {t_vT/t_qT-1:+6.1%}")
    Tq = sum(r[2] for r in rows)
    Tv = sum(r[3] for r in rows)
    TqT = sum(r[4] for r in rows)
    TvT = sum(r[5] for r in rows)
    log(f"{'ИТОГО':12s} {tot_b/1e6:8.1f} {Tq:8.3f} {Tv:8.3f} {Tv/Tq-1:+6.1%} | "
        f"{TqT:13.3f} {TvT:13.3f} {TvT/TqT-1:+6.1%}")
    log(f"\n  T_rel row-major к Q4_K row-major : {Tv/Tq:.3f}")
    log(f"  T_rel transposed к Q4_K трансп. : {TvT/TqT:.3f}")
    log(f"  вариант row-major против Q4_K трансп.: {Tv/TqT:.3f}")
    for lab, tr in (("row-major vs Q4_K row", Tv / Tq),
                    ("transposed vs Q4_K transposed", TvT / TqT),
                    ("row-major vs Q4_K transposed", Tv / TqT)):
        dec = 6.96 - 4.05 * (1.0 - tr)
        log(f"  {lab:32s} T_rel {tr:.3f} -> decode {dec:.3f} мс -> "
            f"{143.7*6.96/dec:.1f} tok/s ({100*(143.7*6.96/dec/143.7-1):+.1f}%)")
    n_in = 18 * 4 + 1
    log(f"\n  вращение: {n_in} входов/токен, 3.33M add/sub (100% ALU = 1.4 µs; 10% = 14 µs); "
        f"слито в norm: 0.3-3% от 4.05 мс матвека; отдельными ядрами "
        f"{n_in}×3.5 µs = {n_in*3.5/1000:.2f} мс — недопустимо")
    Path(a.out).write_text(json.dumps(VAR, indent=1, default=float), encoding="utf-8")
    (HERE / "a4_combo.log").write_text("\n".join(LOG), encoding="utf-8")
    log(f"\n# elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
