#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""1. Adaptive rotation: R = H*D*P, C candidates per tensor.

For each tensor: 4-bit asymmetric G32 quantisation (free fp16 s,b) of
  none | H (fixed) | H+fixed-signs | best of C seeds (D) | best of C (D+P)
Selection is done on the first 128 rows, the selected rotation is then
evaluated on the disjoint next 128 rows (honest held-out check).

Also: per-input-granularity check (q/k/v share x, gate/up share x).

Run: py -3.11 a1_rotation.py [--rows 128] [--cands 16,64,128] [--models g,q]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import ha_lib as H

HERE = Path(__file__).resolve().parent
LOG = []

TENSORS = {
    "g": [("token_embd.weight", "tok/lm_head"), ("blk.0.ffn_gate.weight", "gate"),
          ("blk.10.ffn_down.weight", "down"), ("blk.0.attn_q.weight", "q")],
    "q": [("model.embed_tokens.weight", "tok/lm_head"),
          ("model.layers.10.mlp.gate_proj.weight", "gate"),
          ("model.layers.10.mlp.down_proj.weight", "down"),
          ("model.layers.0.self_attn.q_proj.weight", "q")],
}
GRAN = {   # per-input-group experiment: (tag, [(name, role)])
    "g": [("blk.10.attn_q.weight", "q"), ("blk.10.attn_k.weight", "k"),
          ("blk.10.attn_v.weight", "v")],
    "q": [("model.layers.10.mlp.gate_proj.weight", "gate"),
          ("model.layers.10.mlp.up_proj.weight", "up")],
}
BLOCK = 128


def log(s=""):
    print(s, flush=True)
    LOG.append(s)


def qf(X, starts=2, iters=3):
    return H.qasym(X, 4, iters=iters, starts=starts)


def full_rel(X):
    return H.qasym(X, 4, iters=4, starts=3)[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=128, help="rows per split")
    ap.add_argument("--cands", default="16,64,128")
    ap.add_argument("--models", default="g,q")
    ap.add_argument("--out", default=str(HERE / "a1_rotation.json"))
    a = ap.parse_args()
    cands = [int(x) for x in a.cands.split(",")]
    t0 = time.time()
    out = {}
    log("=" * 170)
    log("1. АДАПТИВНОЕ ВРАЩЕНИЕ  R = H(128) * D * P,  4-бит asym G32 (fp16 s,b = 5.0 bpw)")
    log(f"   отбор на {a.rows} строках, проверка на следующих {a.rows} строках; кандидаты {cands}")
    log("=" * 170)
    for tag in ("g", "q"):
        if tag not in a.models:
            continue
        model = "gemma-2b Q4_K" if tag == "g" else "Qwen2.5-0.5B fp16"
        for name, role in TENSORS[tag]:
            w = H.load(tag, name, 2 * a.rows)
            K = w.shape[1]
            ws, we = w[:a.rows], w[a.rows:]
            Xs, Xe = H.fwht_block(ws, BLOCK), H.fwht_block(we, BLOCK)
            log("")
            log("-" * 170)
            log(f"{model}  {name}  [{role}]  {w.shape[0]}x{K}")
            r = {}
            # ---- baselines
            rel_none = qf(ws)[1]
            rel_none_f = full_rel(ws)
            rel_Hs = qf(Xs)[1]
            rel_Hf = full_rel(Xs)
            d11 = H.signs(11, K)
            rel_fixsgn = qf(H.rotate(Xs, d11, None))[1]
            f3n = H.frac3(ws)
            f3H = H.frac3(Xs)
            ev_none = full_rel(we)
            ev_H = full_rel(H.fwht_block(we, BLOCK))
            log(f"  none : rel {rel_none:.6f} (full {rel_none_f:.6f})   "
                f">3 {100*f3n[0]:5.2f}%  >5 {100*f3n[1]:4.2f}%  med {f3n[2]:.2f}")
            log(f"  H    : rel {rel_Hs:.6f} (full {rel_Hf:.6f})   "
                f">3 {100*f3H[0]:5.2f}%  >5 {100*f3H[1]:4.2f}%  med {f3H[2]:.2f}")
            r["none"] = dict(sel=rel_none, full=rel_none_f, eval=ev_none, frac3=f3n[0])
            r["H"] = dict(sel=rel_Hs, full=rel_Hf, eval=ev_H, frac3=f3H[0])
            r["Hfix"] = dict(sel=rel_fixsgn)
            log(f"  H+signs(11): rel {rel_fixsgn:.6f}  (фикс. seed — не лучше H)")
            # ---- candidate sweep
            for kind in ("D", "DP"):
                series = []
                t1 = time.time()
                for sd in range(max(cands)):
                    d = H.signs(sd, K)
                    p = H.perm(sd, K) if kind == "DP" else None
                    series.append(qf(H.rotate(Xs, d, p))[1])
                series = np.array(series)
                for C in cands:
                    ss = series[:C]
                    best = int(np.argmin(ss))
                    # selected rotation evaluated on the held-out split (full fit)
                    d = H.signs(best, K)
                    p = H.perm(best, K) if kind == "DP" else None
                    ev = full_rel(H.rotate(Xe, d, p))
                    key = f"{kind}{C}"
                    r[key] = dict(best_seed=best, sel=float(ss[best]),
                                  full=float(qf(H.rotate(Xs, d, p), 1, 4)[1]),
                                  eval=float(ev),
                                  gain_vs_H=100 * (ev / ev_H - 1) if kind == "D" else None,
                                  mean=float(series.mean()), std=float(series.std()),
                                  frac3=H.frac3(H.rotate(Xs, d, p))[0])
                log(f"  best of {cands} ({kind:2s}): " +
                    "  ".join(f"C={C}: {r[f'{kind}{C}']['sel']:.6f}"
                              f"(seed {r[f'{kind}{C}']['best_seed']}, held-out {r[f'{kind}{C}']['eval']:.6f})"
                              for C in cands))
                log(f"     spread over {max(cands)} seeds: mean {series.mean():.6f} "
                    f"std {series.std():.6f} ({100*series.std()/series.mean():.2f}%) "
                    f"min {series.min():.6f} max {series.max():.6f}  [{time.time()-t1:.1f}s]")
                r[f"{kind}_series"] = [float(x) for x in series]
            out[f"{tag}|{name}"] = r
    # ---------------------------------------------------------------- granularity
    log("")
    log("=" * 170)
    log("1b. ГРАНУЛЯРНОСТЬ: одно вращение на общий вход (qkv / gate+up) vs своё на тензор")
    log("=" * 170)
    gout = {}
    for tag in ("g", "q"):
        if tag not in a.models:
            continue
        items = GRAN[tag]
        n = a.rows
        Xh, sel_note = [], []
        for name, role in items:
            w = H.load(tag, name, n)
            Xh.append(H.fwht_block(w, BLOCK))
            sel_note.append((name, role, w.shape[0], w.shape[1]))
        K = Xh[0].shape[1]
        C = 64
        # per-tensor best seed and its SSE
        per = []
        for i, X in enumerate(Xh):
            best = (1e9, -1)
            sses = []
            for sd in range(C):
                sse, rel, sd_, bd_, q, num, den = H.qasym(H.rotate(X, H.signs(sd, K), None), 4, 3, 2)
                sses.append(num)
                if num < best[0]:
                    best = (num, sd)
            per.append((np.array(sses), best))
        # shared seed: minimise pooled SSE over the group
        pooled = sum(p[0] for p in per)
        shared = int(np.argmin(pooled))
        log(f"{'тензор':38s} {'строк':>6s} {'свой seed':>9s} {'rel свои':>10s} "
            f"{'rel общий':>10s} {'Δ':>7s}")
        gp = {"per": [], "shared": []}
        for i, (name, role, nr, k) in enumerate(sel_note):
            sses, (bsse, bsd) = per[i]
            # rel for shared seed on this tensor: need its SS; recompute quickly
            sse_sh = H.qasym(H.rotate(Xh[i], H.signs(shared, K), None), 4, 3, 2)
            den = float((Xh[i].astype(np.float64) ** 2).sum())
            rel_own = float(np.sqrt(per[i][0][bsd] / den))
            rel_sh = float(np.sqrt(sse_sh[5] / den))
            gp["per"].append(per[i][0][bsd])
            gp["shared"].append(sse_sh[5])
            log(f"{name:38s} {nr:6d} {bsd:9d} {rel_own:10.6f} {rel_sh:10.6f} "
                f"{100*(rel_sh/rel_own-1):+6.2f}%")
        rel_per = float(np.sqrt(sum(gp["per"]) / sum(float((x.astype(np.float64) ** 2).sum()) for x in Xh)))
        rel_sh = float(np.sqrt(sum(gp["shared"]) / sum(float((x.astype(np.float64) ** 2).sum()) for x in Xh)))
        log(f"  pooled: свои seed'ы {rel_per:.6f} против общего {rel_sh:.6f} "
            f"({100*(rel_sh/rel_per-1):+.2f}%) — общий вход стоит почти ничего")
        gout[tag] = dict(rel_per=rel_per, rel_shared=rel_sh, shared_seed=shared,
                         per_seed=[int(p[1][1]) for p in per])
    out["granularity"] = gout
    # ---------------------------------------------------------------- cost model
    log("")
    log("=" * 170)
    log("1c. ОНЛАЙН-СТОИМОСТЬ ВРАЩЕНИЯ (одно H на вход, D/P — офлайн)")
    log("=" * 170)
    rows = [("attn qkv", 2560, 2048), ("attn out", 2048, 2048),
            ("ffn gate+up", 32768, 2048), ("ffn down", 2048, 16384),
            ("lm_head", 256000, 2048)]
    log(f"{'вход':14s} {'N строк':>8s} {'K':>6s} {'H add/sub':>11s} {'знаки':>7s} "
        f"{'вес. байт@4.5':>13s} {'t веса µs':>10s} {'t H+знаки µs':>13s} {'доля':>6s}")
    tot_ops = tot_bytes = 0.0
    for nm, N, K in rows:
        nblk = K // BLOCK
        hops = K * int(np.log2(BLOCK))
        sops = K
        b = N * K * 4.5 / 8.0
        tw = b / 421e9 * 1e6
        # 20 CU x 64 lanes x 1.81 GHz, 1 add/sub per lane-cycle
        th = (hops + sops) / (20 * 64 * 1.81e9) * 1e6
        tot_ops += (hops + sops) * 0 + 0  # counted per layer below
        log(f"{nm:14s} {N:8d} {K:6d} {hops:11d} {sops:7d} {b/1e6:13.2f} "
            f"{tw:10.2f} {th:13.3f} {100*th/tw:5.2f}%")
    # full model per token: 18 layers x (qkv, attn_out, gate_up, down) + lm_head
    ops = 18 * ((2048 + 2048 + 2048 + 16384) * 7 + (3 * 2048 + 2048 + 2048 + 16384)) + 2048 * 7 + 2048
    byt = 18 * ((2560 + 4096 + 32768 + 2048) * 2048 * 4.5 / 8) + 256000 * 2048 * 4.5 / 8
    th = ops / (20 * 64 * 1.81e9) * 1e6
    log(f"\n  gemma-2b за токен: {ops/1e6:.2f}M add/sub; время весов {byt/421e9*1e6/1000:.2f} мс; "
        f"H+знаки при 100% ALU {th:.1f} µs = {100*th/1000/(byt/421e9*1e6):.2f}% от времени весов; "
        f"на 1 токен при 143.7 tok/s бюджет {1000/143.7:.2f} мс")
    out["cost"] = dict(ops_per_token=ops, bytes_per_token=byt, t_alu_us=th)
    Path(a.out).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (HERE / "a1_rotation.log").write_text("\n".join(LOG), encoding="utf-8")
    log(f"\n# elapsed {time.time()-t0:.1f}s -> {a.out}")


if __name__ == "__main__":
    main()
