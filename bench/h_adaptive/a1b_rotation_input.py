#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""1b. Adaptive rotation, *input-side* randomisation:  W' = (W * D * P) H.

This is the family that actually changes the quantisation problem:
  post-H signs  (W H) D  only flip the sign of each Hadamard coefficient inside
  its group, and the asymmetric grid with a free b is closed under negation,
  so the achievable error is *exactly* invariant (the tiny spread seen in a1 is
  fit-optimiser noise).  Input-side signs change the linear functional that
  each coefficient computes, so they genuinely change the tails.

Online: x' = H P^T D x  -> D folds into the norm weight (free), P is a gather
(costly), H is one block-Hadamard.  We therefore test D only and D+P for
reference, and recommend D (free) with P = identity.

Run: py -3.11 a1b_rotation_input.py [--rows 128] [--cands 16,64,128]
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
BLOCK = 128


def log(s=""):
    print(s, flush=True)
    LOG.append(s)


def qf(X, starts=2, iters=3):
    return H.qasym(X, 4, iters=iters, starts=starts)


def rot_in(W, d, p):
    """W' = (W * d * P) H  — signs/permutation on the input channels."""
    X = W * d
    if p is not None:
        X = X[:, p]
    return H.fwht_block(X, BLOCK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=128)
    ap.add_argument("--cands", default="16,64,128")
    ap.add_argument("--models", default="g,q")
    ap.add_argument("--out", default=str(HERE / "a1b_rotation_input.json"))
    a = ap.parse_args()
    cands = [int(x) for x in a.cands.split(",")]
    cmax = max(cands)
    t0 = time.time()
    out = {}
    log("=" * 176)
    log("1b. АДАПТИВНОЕ ВРАЩЕНИЕ С ВХОДНЫМИ ЗНАКАМИ:  W' = (W*D*P) H(128)")
    log("    (seed выбирается по ошибке 4-бит asym G32; отбор на 128 строках,")
    log("     проверка на следующих 128; для сравнения — фикс. H и «без вращения»)")
    log("=" * 176)
    for tag in ("g", "q"):
        if tag not in a.models:
            continue
        for name, role in TENSORS[tag]:
            w = H.load(tag, name, 2 * a.rows)
            K = w.shape[1]
            ws, we = w[:a.rows], w[a.rows:]
            rel_none = qf(ws)[1]
            rel_none_f = H.qasym(ws, 4, 4, 3)[1]
            XH_s = H.fwht_block(ws, BLOCK)
            XH_e = H.fwht_block(we, BLOCK)
            rel_H = qf(XH_s)[1]
            rel_Hf = H.qasym(XH_s, 4, 4, 3)[1]
            ev_H = H.qasym(XH_e, 4, 4, 3)[1]
            f3n = H.frac3(ws)
            f3H = H.frac3(XH_s)
            log("")
            log("-" * 176)
            log(f"{'gemma-2b Q4_K' if tag=='g' else 'Qwen2.5-0.5B fp16'}  {name}  [{role}]  "
                f"{w.shape[0]}x{K}")
            log(f"  none : rel {rel_none:.6f} (full {rel_none_f:.6f})  >3 {100*f3n[0]:5.2f}%  "
                f">5 {100*f3n[1]:4.2f}%  med {f3n[2]:.2f}")
            log(f"  H    : rel {rel_H:.6f} (full {rel_Hf:.6f})  >3 {100*f3H[0]:5.2f}%  "
                f">5 {100*f3H[1]:4.2f}%  med {f3H[2]:.2f}   held-out {ev_H:.6f}")
            r = dict(none=dict(sel=rel_none, full=rel_none_f, frac3=f3n[0]),
                     H=dict(sel=rel_H, full=rel_Hf, eval=ev_H, frac3=f3H[0]))
            for kind in ("D", "DP"):
                series = []
                t1 = time.time()
                for sd in range(cmax):
                    d = H.signs(sd, K)
                    p = H.perm(sd, K) if kind == "DP" else None
                    series.append(qf(rot_in(ws, d, p))[1])
                series = np.array(series)
                keys = []
                for C in cands:
                    ss = series[:C]
                    best = int(np.argmin(ss))
                    d = H.signs(best, K)
                    p = H.perm(best, K) if kind == "DP" else None
                    ev = H.qasym(rot_in(we, d, p), 4, 4, 3)[1]
                    f3 = H.frac3(rot_in(ws, d, p))[0]
                    key = f"{kind}{C}"
                    r[key] = dict(best_seed=best, sel=float(ss[best]), eval=float(ev),
                                  frac3=f3, gain_vs_H=100 * (ev / ev_H - 1))
                    keys.append((C, ss[best], ev, best, f3))
                log(f"  best of {cands} ({kind:2s}): " + "  ".join(
                    f"C={C}: {s:.6f}(seed {b}, held {e:.6f}, >3 {100*f:4.2f}%)"
                    for C, s, e, b, f in keys))
                log(f"     spread over {cmax}: mean {series.mean():.6f} "
                    f"std {series.std():.6f} ({100*series.std()/series.mean():.2f}%) "
                    f"min {series.min():.6f} max {series.max():.6f}  [{time.time()-t1:.1f}s]")
                r[f"{kind}_series"] = [float(x) for x in series]
            out[f"{tag}|{name}"] = r
    Path(a.out).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (HERE / "a1b_rotation_input.log").write_text("\n".join(LOG), encoding="utf-8")
    log(f"\n# elapsed {time.time()-t0:.1f}s -> {a.out}")


if __name__ == "__main__":
    main()
