#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""3. INT3 after rotation: mixed INT4/INT3 curve + INT3 G16 points.

Groups selected for INT3 by the *smallest error increase* (sse3/sse4), not by
max/rms.  Metadata is the same QB-66 scheme (6-bit s + 6-bit c per group + one
fp16 anchor pair per superblock 256) for both 4- and 3-bit groups, so each INT3
group saves exactly 1 bit -> bpw = 4.5 - f.

INT3 G16: per-tensor anchors for s and t=c/s (12 or 16 bits per group of 16).

Run: py -3.11 a3_int3.py [--rows 384]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import ha_lib as H

HERE = Path(__file__).resolve().parent
LOG = []
G16 = 16
TENSORS = [("g", "token_embd.weight", "tok"), ("g", "blk.0.ffn_gate.weight", "gate"),
           ("g", "blk.10.ffn_down.weight", "down"), ("g", "blk.0.attn_q.weight", "q"),
           ("q", "model.embed_tokens.weight", "tok"),
           ("q", "model.layers.10.mlp.gate_proj.weight", "gate"),
           ("q", "model.layers.10.mlp.down_proj.weight", "down"),
           ("q", "model.layers.0.self_attn.q_proj.weight", "q")]
BLOCK = 128


def log(s=""):
    print(s, flush=True)
    LOG.append(s)


def fit_g16(Wg, bits, starts=(1.0, 0.9, 0.8), iters=6):
    """per-group asym LSQ for a g-wide group.  -> s, b (best of starts)."""
    qmax = float((1 << bits) - 1)
    lo, hi = Wg.min(1), Wg.max(1)
    wm = Wg.mean(1)
    best = None
    for sc in starts:
        s = ((hi - lo) / qmax * sc).astype(np.float32)
        s = np.where(s > 0, s, np.float32(1e-8))
        b = lo.astype(np.float32)
        for _ in range(iters):
            q = np.rint((Wg - b[:, None]) / s[:, None])
            np.clip(q, 0, qmax, out=q)
            qm = q.mean(1)
            dq = q - qm[:, None]
            den = (dq * dq).sum(1)
            s = np.where(den > 0, (dq * (Wg - wm[:, None])).sum(1) /
                         np.maximum(den, 1e-30), s).astype(np.float32)
            np.maximum(s, 1e-9, out=s)
            b = (wm - s * qm).astype(np.float32)
        q = np.rint((Wg - b[:, None]) / s[:, None])
        np.clip(q, 0, qmax, out=q)
        sse = ((Wg - (q * s[:, None] + b[:, None])) ** 2).sum(1)
        if best is None or sse.sum() < best[0]:
            best = (float(sse.sum()), s, b)
    return best[1], best[2]


def q_g16(X, bits, s_bits, t_bits):
    """3/4-bit asym with G16 and 2*(s_bits) bits of per-group metadata."""
    Wg = np.ascontiguousarray(X.reshape(-1, G16))
    w = Wg.astype(np.float64)
    qmax = float((1 << bits) - 1)
    mu = float((1 << (bits - 1)) - 0.5)
    s, b = fit_g16(Wg, bits)
    s = s.astype(np.float64)
    c = b.astype(np.float64) + s * mu
    for _ in range(3):
        q = np.clip(np.rint((w - c[:, None]) / s[:, None] + mu), 0, qmax)
        d = q - mu
        n = d.shape[1]
        su, suu = d.sum(1), (d * d).sum(1)
        sw, suw = w.sum(1), (d * w).sum(1)
        det = n * suu - su * su
        ok = det > 1e-12 * np.maximum(n * suu, 1.0)
        s = np.where(ok, (n * suw - su * sw) / np.where(ok, det, 1.0), s)
        c = (sw - s * su) / n
        s = np.maximum(s, 1e-12)
    # per-tensor anchors
    smax = float(np.abs(s).max())
    sstep = smax / float((1 << s_bits) - 1)
    sd = np.rint(s / sstep) * sstep
    t = c / np.maximum(s, 1e-30)
    tmin, tmax = np.percentile(t, [0.1, 99.9])
    tstep = (tmax - tmin) / float((1 << t_bits) - 1)
    td = tmin + np.rint((t - tmin) / tstep) * tstep
    cd = sd * td
    q = np.clip(np.rint((w - cd[:, None]) / sd[:, None] + mu), 0, qmax)
    rec = sd[:, None] * (q - mu) + cd[:, None]
    d = w - rec
    num = float((d * d).sum())
    den = float((w ** 2).sum())
    n_w = float(w.size)
    bpw = bits + (s_bits + t_bits) / G16 + 2 * 16.0 / n_w
    return dict(rel=H.sse_rel(num, den), num=num, den=den, bpw=bpw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=384)
    ap.add_argument("--out", default=str(HERE / "a3_int3.json"))
    a = ap.parse_args()
    t0 = time.time()
    log("=" * 150)
    log("3. КРИВАЯ INT3 ПОСЛЕ ВРАЩЕНИЯ H(128) — группы в INT3 по МИНИМАЛЬНОМУ приросту ошибки")
    log(f"   {a.rows} строк; метаданные 6+6 на группу + fp16-опоры на суперблок (QB-66)")
    log("=" * 150)
    out = {}
    fracs = [0.0, 0.1, 0.2, 0.3, 0.5]
    for tag, name, role in TENSORS:
        w = H.load(tag, name, a.rows)
        X = H.fwht_block(w, BLOCK)
        Xg = np.ascontiguousarray(X.reshape(-1, 32))
        r4 = H.q_center(Xg, bits=4, mode="code6", mu_mode=7.5, s_bits=6, c_bits=6)
        r3 = H.q_center(Xg, bits=3, mode="code6", mu_mode=None, s_bits=6, c_bits=6)
        sse4, sse3 = r4["sse"], r3["sse"]
        ratio = sse3 / np.maximum(sse4, 1e-30)
        order = np.argsort(ratio)
        den = r4["den"]
        f3 = H.frac3(X)
        # selection by max/rms (the wrong way, for reference)
        Wg = X.reshape(-1, 32)
        rms = np.sqrt((Wg.astype(np.float64) ** 2).mean(1))
        mx = np.abs(Wg).max(1)
        order_mr = np.argsort(-(mx / np.maximum(rms, 1e-30)))
        log("")
        log("-" * 150)
        log(f"{'gemma-2b Q4_K' if tag=='g' else 'Qwen2.5-0.5B fp16'}  {name}  [{role}]  "
            f"{w.shape[0]}x{w.shape[1]}  групп {sse4.size}")
        log(f"  INT4 6+6: {r4['rel']:.5f} @ {r4['bpw']:.4f}   INT3 6+6: {r3['rel']:.5f} @ {r3['bpw']:.4f}")
        log(f"  отношение sse3/sse4: медиана {np.median(ratio):.2f}  p10 {np.percentile(ratio,10):.2f}  "
            f"p90 {np.percentile(ratio,90):.2f}  min {ratio.min():.2f}  max {ratio.max():.2f}")
        rows = []
        for f in fracs:
            n3 = int(round(f * sse4.size))
            sel = order[:n3]
            sse = sse4.sum() - sse4[sel].sum() + sse3[sel].sum()
            rel = float(np.sqrt(sse / den))
            n3m = n3
            selm = order_mr[:n3m]
            ssem = sse4.sum() - sse4[selm].sum() + sse3[selm].sum()
            relm = float(np.sqrt(ssem / den))
            rows.append(dict(f=f, bpw=4.5 - f, rel=rel, rel_maxrms=relm,
                             num=float(sse), den=den))
            log(f"  f={f:4.2f}  bpw {4.5-f:.4f}  ошибка {rel:.5f} ({100*(rel/r4['rel']-1):+5.1f}% к INT4)"
                f"   [отбор по max/rms: {relm:.5f}]")
        g16 = {}
        for sb, tb, bwp in ((6, 6, 3.75), (8, 8, 4.00)):
            r = q_g16(X, 3, sb, tb)
            g16[f"{sb}+{tb}"] = r
            log(f"  INT3 G16 {sb}+{tb}b метаданные: bpw {r['bpw']:.4f}  ошибка {r['rel']:.5f}")
        # reference: INT4 G16 with 16-bit metadata (for the same-bpw comparison)
        r4g = q_g16(X, 4, 8, 8)
        log(f"  INT4 G16 8+8b метаданные: bpw {r4g['bpw']:.4f}  ошибка {r4g['rel']:.5f}")
        out[f"{tag}|{role}"] = dict(name=name, int4=r4["rel"], int3=r3["rel"],
                                    int4_num=r4["num"], den=r4["den"],
                                    int3_num=r3["num"],
                                    ratio_med=float(np.median(ratio)), curve=rows,
                                    g16=g16, int4g16=r4g, frac3=f3[0])
    # pooled
    log("")
    log("=" * 150)
    log("СВОДКА (pooled по 8 тензорам, взвешено по сумме квадратов весов)")
    log("=" * 150)
    log(f"{'точка':30s} {'bpw':>7} {'pooled':>10} {'Δ к INT4 G32':>13}")
    base = H.sse_rel(sum(v["int4_num"] for v in out.values()),
                     sum(v["den"] for v in out.values()))
    log(f"{'INT4 G32 6+6':30s} {4.5:7.4f} {base:10.5f} {0.0:+12.1f}%")
    for f in fracs:
        n = sum([r for r in v["curve"] if r["f"] == f][0]["num"] for v in out.values())
        d = sum(v["den"] for v in out.values())
        rel = H.sse_rel(n, d)
        log(f"{'INT4/INT3 mix, f=' + f'{f:.2f}':30s} {4.5-f:7.4f} {rel:10.5f} "
            f"{100*(rel/base-1):+12.1f}%")
    n3 = sum(v["int3_num"] for v in out.values())
    d = sum(v["den"] for v in out.values())
    log(f"{'INT3 G32 6+6':30s} {3.5:7.4f} {H.sse_rel(n3, d):10.5f} "
        f"{100*(H.sse_rel(n3,d)/base-1):+12.1f}%")
    for key in ("6+6", "8+8"):
        n = sum(v["g16"][key]["num"] for v in out.values())
        d = sum(v["den"] for v in out.values())
        rel = H.sse_rel(n, d)
        log(f"{'INT3 G16 ' + key + 'b':30s} {out[list(out)[0]]['g16'][key]['bpw']:7.4f} "
            f"{rel:10.5f} {100*(rel/base-1):+12.1f}%")
    n = sum(v["int4g16"]["num"] for v in out.values())
    log(f"{'INT4 G16 8+8b':30s} {out[list(out)[0]]['int4g16']['bpw']:7.4f} "
        f"{H.sse_rel(n, d):10.5f} {100*(H.sse_rel(n,d)/base-1):+12.1f}%")
    Path(a.out).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (HERE / "a3_int3.log").write_text("\n".join(LOG), encoding="utf-8")
    log(f"\n# elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
