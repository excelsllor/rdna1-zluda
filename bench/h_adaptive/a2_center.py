#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""2. Centre without ALU: four variants at the same budget.

  A  fixed centre 7.5,  6+6 codes + fp16 anchors per superblock   4.500 bpw
  B  one fp16 centre per superblock 256 (shared by 8 groups)     4.3125 bpw
  C  4-bit index into a 16-centre table of t = c/s (per tensor)  4.4375 bpw
  D  centre = mean(q) computed from the codes (0 bits, 32 add)   4.500 bpw
  D' same but the mean stored as fp16 per group (+0.5 bpw, 0 ALU)
plus the bit sweeps and the QB-88 reference (4.625) on the same rows.

Run: py -3.11 a2_center.py [--rows 384]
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
TENSORS = [("g", "token_embd.weight", "tok", 256000),
           ("g", "blk.0.ffn_gate.weight", "gate", 16384),
           ("g", "blk.10.ffn_down.weight", "down", 2048),
           ("g", "blk.0.attn_q.weight", "q", 2048),
           ("q", "model.embed_tokens.weight", "tok", 151936),
           ("q", "model.layers.10.mlp.gate_proj.weight", "gate", 4864),
           ("q", "model.layers.10.mlp.down_proj.weight", "down", 896),
           ("q", "model.layers.0.self_attn.q_proj.weight", "q", 896)]


def log(s=""):
    print(s, flush=True)
    LOG.append(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=384)
    ap.add_argument("--out", default=str(HERE / "a2_center.json"))
    a = ap.parse_args()
    t0 = time.time()
    log("=" * 150)
    log("2. ЦЕНТР БЕЗ ALU: 4 варианта, 4-бит asym G32, суперблок 256 (8 групп)")
    log(f"   {a.rows} строк на тензор; ошибка — rel_rmse к истине (gemma Q4_K / Qwen fp16)")
    log("=" * 150)

    data = []
    for tag, name, role, nrows in TENSORS:
        w = H.load(tag, name, a.rows)
        data.append((tag, name, role, w))

    def run(fn, label, bpw_note=""):
        per = {}
        num = den = 0.0
        nums = {"g": 0.0, "q": 0.0}
        dens = {"g": 0.0, "q": 0.0}
        bpws = []
        for tag, name, role, w in data:
            r = fn(w)
            per[f"{tag}|{role}"] = r["rel"]
            num += r["num"]
            den += r["den"]
            nums[tag] += r["num"]
            dens[tag] += r["den"]
            bpws.append(r["bpw"])
        return dict(label=label, pooled=H.sse_rel(num, den), per=per,
                    gemma=H.sse_rel(nums["g"], dens["g"]),
                    qwen=H.sse_rel(nums["q"], dens["q"]),
                    bpw=float(np.mean(bpws)), note=bpw_note)

    VAR = []

    # ---------------- references
    def qref_free(w):
        sse, rel, sd, bd, q, num, den = H.qasym(w, 4, 4, 3)
        return dict(rel=rel, num=num, den=den, bpw=5.0)

    VAR.append(run(qref_free, "4-bit asym, fp16 s+b (5.0 bpw) — отсчёт"))

    def qb88_run():
        num = den = 0.0
        nums = {"g": 0.0, "q": 0.0}
        dens = {"g": 0.0, "q": 0.0}
        per = {}
        for tag, name, role, w in data:
            wg = np.ascontiguousarray(w.reshape(-1, 32))
            r = Q.run_scheme(wg, bits_s=8, bits_b=8, b_mag=True, q_recompute=True)
            rec = r["rec"]
            d = (wg.astype(np.float64) - rec) ** 2
            num += float(d.sum())
            den += float((wg.astype(np.float64) ** 2).sum())
            nums[tag] += float(d.sum())
            dens[tag] += float((wg.astype(np.float64) ** 2).sum())
            per[f"{tag}|{role}"] = r["rel"]
        return dict(label="QB-88 int8 s + int8 b + fp16/256 (4.625) — цель",
                    pooled=H.sse_rel(num, den), per=per, bpw=4.625, note="",
                    gemma=H.sse_rel(nums["g"], dens["g"]),
                    qwen=H.sse_rel(nums["q"], dens["q"]))

    VAR.append(qb88_run())

    VAR.append(run(lambda w: H.q_center(np.ascontiguousarray(w.reshape(-1, 32)),
                                        mode="code6", mu_mode=7.5, s_bits=6, c_bits=6),
                   "A фикс 7.5, 6+6 (4.500)"))
    VAR.append(run(lambda w: H.q_center(np.ascontiguousarray(w.reshape(-1, 32)),
                                        mode="mean", mu_mode="mean", s_bits=6, c_bits=6),
                   "D mean(q) из кодов, 6+6 (4.500, +32 add)"))
    for sb in (6, 7, 8, 9):
        VAR.append(run(lambda w, sb=sb: H.q_center(np.ascontiguousarray(w.reshape(-1, 32)),
                                                   mode="shared", s_bits=sb),
                       f"B общий fp16 c/SB256, s{sb}+anchor"))
    for sb in (6, 7, 8, 9):
        VAR.append(run(lambda w, sb=sb: H.q_center(np.ascontiguousarray(w.reshape(-1, 32)),
                                                   mode="cb", s_bits=sb, tbits=4,
                                                   n_weights=w.size),
                       f"C индекс INT4 -> 16 центров t=c/s, s{sb}+anchor"))
    for bs, bc in ((6, 5), (5, 5), (5, 4), (6, 4)):
        VAR.append(run(lambda w, bs=bs, bc=bc: H.q_center(np.ascontiguousarray(w.reshape(-1, 32)),
                                                          mode="mean", mu_mode="mean",
                                                          s_bits=bs, c_bits=bc),
                       f"D mean(q), {bs}+{bc}"))
    for bs, bc in ((6, 5), (5, 5), (5, 4)):
        VAR.append(run(lambda w, bs=bs, bc=bc: H.q_center(np.ascontiguousarray(w.reshape(-1, 32)),
                                                          mode="code6", mu_mode=7.5,
                                                          s_bits=bs, c_bits=bc),
                       f"A' 7.5, {bs}+{bc}"))

    log(f"\n{'вариант':52s} {'bpw':>7} {'pooled':>10} | " +
        " ".join(f"{t:>7}" for t in ("gemma tok", "gate", "down", "q",
                                     "Qwen tok", "gate", "down", "q")))
    for v in VAR:
        if v is None:
            continue
        row = " ".join(f"{v['per'].get(k, float('nan')):7.4f}" for k in
                       ("g|tok", "g|gate", "g|down", "g|q",
                        "q|tok", "q|gate", "q|down", "q|q"))
        log(f"{v['label']:52s} {v['bpw']:7.4f} {v['pooled']:10.5f} | {row}")

    best = min((v for v in VAR if v and v["bpw"] <= 4.5001), key=lambda v: v["pooled"])
    log(f"\n  ЛУЧШИЙ при bpw<=4.5: {best['label']}  bpw {best['bpw']:.4f}  "
        f"pooled {best['pooled']:.5f}  против QB-88 "
        f"{VAR[1]['pooled']:.5f} ({100*(best['pooled']/VAR[1]['pooled']-1):+.1f}%)")
    Path(a.out).write_text(json.dumps({v["label"]: v for v in VAR if v},
                                      indent=1, default=float), encoding="utf-8")
    (HERE / "a2_center.log").write_text("\n".join(LOG), encoding="utf-8")
    log(f"\n# elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
