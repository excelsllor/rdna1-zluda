#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""analyze.py - best-config table + gemma-2b decode cost model from a sweep log.

Reads logs/s2.log (rq4_mmvq.cpp --shapes), picks the best config per
(shape, variant), then rebuilds the per-token decode time of gemma-2b:
the Q4_K part replaces Q4_K -> RQ4 (5.0 bpw), the Q6_K part is left alone in
one scenario and re-quantised to RQ4 in the other.

usage: python analyze.py logs/s2.log
"""
import re
import sys
from collections import defaultdict

PEAK = 421.0
SHAPE_KEYS = {
    "lm_head": "lm_head",
    "ffn_gate": "ffn_gate",
    "ffn_down": "ffn_down",
    "attn_q": "attn_q",
}
# per-token tensor budget of gemma-2b-it Q4_K_M (weights only, see results.md)
# (name, shape key, n_weights, bytes_at_4.5bpw, bytes_at_q6k_if_any)
GROUPS = [
    ("lm_head",        "lm_head",  256000 * 2048, 4.5, None),
    ("ffn_gate/up",    "ffn_gate",  36 * 16384 * 2048, 4.5, None),
    ("ffn_down Q4_K",  "ffn_down",  10 * 2048 * 16384, 4.5, None),
    ("ffn_down Q6_K",  "ffn_down",   8 * 2048 * 16384, 6.5, 6.5),
    ("attn_q/out",     "attn_q",    36 * 2048 * 2048, 4.5, None),
    ("attn_k/v",       "attn_q",    36 * 256 * 2048, 4.5, None),
]
RQ4_BPW = 5.0


def parse(path):
    raw = open(path, "rb").read()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = raw.decode("utf-16")          # PowerShell Out-File default
    else:
        text = raw.decode("utf-8", "replace")
    rows = []
    shape = None
    for line in text.splitlines():
        m = re.match(r"^### (\S+)", line)
        if m:
            shape = m.group(1).split("/")[0]
            continue
        m = re.match(r"^\s+(\S+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)%\s+([\d.]+)\s+(-?[\d.e+-]+)\s+([\d.e+-]+)", line)
        if m and shape:
            rows.append(dict(shape=shape, var=m.group(1), nw=int(m.group(2)), rw=int(m.group(3)),
                             ms=float(m.group(4)), gbs=float(m.group(5)), pct=float(m.group(6)),
                             rel=float(m.group(8)), maxabs=float(m.group(9))))
    return rows


def best(rows):
    b = {}
    for r in rows:
        k = (r["shape"], r["var"])
        if k not in b or r["gbs"] > b[k]["gbs"]:
            b[k] = r
    return b


def main():
    rows = parse(sys.argv[1])
    b = best(rows)
    shapes = ["lm_head", "ffn_gate", "ffn_down", "attn_q"]
    vars_ = ["Q4K", "LITE", "RQ4-V0", "RQ4-V2", "RQ4-Vh", "QB", "PROBE"]
    print("# best config per (shape, variant) -", sys.argv[1])
    print(f"{'variant':8s} " + " ".join(f"{s:>24s}" for s in shapes))
    for v in vars_:
        cells = []
        for s in shapes:
            r = b.get((s, v))
            cells.append(f"{r['gbs']:7.1f} {r['pct']:5.1f}% ({r['nw']},{r['rw']})" if r else " " * 20)
        print(f"{v:8s} " + " ".join(f"{c:>24s}" for c in cells))

    print("\n# time per tensor (ms) and per-token cost model")
    for label, pick in (("Q4K", "Q4K"), ("RQ4", "RQ4-V0")):
        print(f"\n{label}:")
        tot = 0.0
        for name, skey, nw_, bpw, q6 in GROUPS:
            if label == "Q4K":
                bpw_eff = q6 if q6 else bpw
                r = b[(skey, "Q4K")]
            else:
                bpw_eff = RQ4_BPW
                r = b[(skey, "RQ4-V0")]
            if skey == "attn_q":
                # 2.2/0.25 MB tensors fit the 4 MB L2 -> burst measurement is
                # L2-resident; use the same-K DRAM-bound ffn_gate rate instead
                r = b[("ffn_gate", r["var"])]
            nbytes = nw_ * bpw_eff / 8.0
            ms = nbytes / 1e6 / (r["gbs"] * 1e3) * 1e3
            tot += ms
            print(f"   {name:15s} {nbytes/1e6:7.1f} MB at {r['gbs']:6.1f} GB/s ({r['nw']},{r['rw']}) = {ms:6.3f} ms")
        print(f"   {'matvec total':15s} {'':7s}    {'':6s}          = {tot:6.3f} ms")

    # ---- component model against the measured baseline ----
    # results.md: 143.7 tok/s = 6.96 ms/token = 4.05 Q4_K matvec + 0.73 Q6_K
    # matvec + 2.18 everything else
    other = 2.18
    def part(label, q6_as_rq4):
        tot = 0.0
        for name, skey, nw_, bpw, q6 in GROUPS:
            if q6 and not q6_as_rq4:
                continue
            r = b[(skey, label)]
            if skey == "attn_q":
                r = b[("ffn_gate", r["var"])]
            bpw_eff = RQ4_BPW if label == "RQ4-V0" else (q6 if q6 else bpw)
            tot += nw_ * bpw_eff / 8.0 / 1e6 / (r["gbs"] * 1e3) * 1e3
        if not q6_as_rq4:
            tot += 0.73          # Q6_K ffn_down stays as it is
        return tot
    t_q4k = part("Q4K", False) + other
    t_rq4_q4only = part("RQ4-V0", False) + other
    t_rq4_all = part("RQ4-V0", True) + other
    print(f"\n# per-token: Q4_K baseline (Q4_K matvec + Q6_K 0.73 + other {other}) = {t_q4k:.3f} ms "
          f"-> {1000.0/t_q4k:.1f} tok/s")
    print(f"# per-token: RQ4 replaces only the Q4_K tensors                = {t_rq4_q4only:.3f} ms "
          f"-> {1000.0/t_rq4_q4only:.1f} tok/s ({1000.0/t_rq4_q4only/(1000.0/t_q4k)-1:+.1%})")
    print(f"# per-token: RQ4 replaces Q4_K and Q6_K tensors                = {t_rq4_all:.3f} ms "
          f"-> {1000.0/t_rq4_all:.1f} tok/s ({1000.0/t_rq4_all/(1000.0/t_q4k)-1:+.1%})")
    print(f"# measured reference: 143.7 tok/s (6.96 ms)")

    # ---- the lead's byte-blind Amdahl, for comparison ----
    s_meas = b[("lm_head", "RQ4-V0")]["gbs"] / b[("lm_head", "Q4K")]["gbs"]
    print(f"\n# Amdahl, byte-blind (S = 1/(0.83/s + 0.17)), s_measured(lm_head) = {s_meas:.3f}:")
    for s in (1.2, 1.5, 2.0, s_meas):
        S = 1.0 / (0.83 / s + 0.17)
        print(f"#   s={s:.3f}: S={S:.3f} -> {143.7*S:.1f} tok/s")
    print("# Amdahl, byte-corrected (RQ4 is 5.0/4.5 = 1.111x the bytes of Q4_K):")
    for s in (1.2, 1.5, 2.0, s_meas):
        sb = s * 4.5 / 5.0
        S = 1.0 / (0.83 / sb + 0.17)
        print(f"#   s={s:.3f} -> s_bytes={sb:.3f}: S={S:.3f} -> {143.7*S:.1f} tok/s")


if __name__ == "__main__":
    main()
