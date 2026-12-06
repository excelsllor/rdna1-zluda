#!/usr/bin/env python3
"""Compare two tokid runs: token sequences, top-5 logits, and optional full logit dumps.

usage: py -3.11 cmp_tokid.py base.log cand.log [base.bin cand.bin]
"""
import re
import sys
import struct
from pathlib import Path

TOK = re.compile(r"^\s*(\d+)\s+tok\s+(-?\d+)\s+top:(.*)$")
TOP = re.compile(r"\s*(-?\d+):([-0-9.eE+]+)")


def parse(path):
    """-> (list of (step, token, [(id, logit), ...]), final token list)"""
    steps = []
    final = None
    for line in Path(path).read_text(errors="replace").splitlines():
        m = TOK.match(line)
        if m:
            tops = [(int(a), float(b)) for a, b in TOP.findall(m.group(3))]
            steps.append((int(m.group(1)), int(m.group(2)), tops))
            continue
        if line.startswith("tokens:"):
            final = [int(x) for x in line.split()[1:]]
    return steps, final


def read_floats(path):
    raw = Path(path).read_bytes()
    return struct.unpack("<%df" % (len(raw) // 4), raw)


def main():
    a, b = sys.argv[1], sys.argv[2]
    sa, ta = parse(a)
    sb, tb = parse(b)

    print(f"steps: base={len(sa)} cand={len(sb)}")
    diff = [(x[0], x[1], y[1]) for x, y in zip(sa, sb) if x[1] != y[1]]
    print(f"token id mismatches: {len(diff)}")
    for d in diff[:10]:
        print(f"  step {d[0]}: base {d[1]} cand {d[2]}")
    if ta is not None and tb is not None:
        print(f"token sequences identical: {ta == tb}  (n={len(ta)})")
        if ta != tb:
            for i, (x, y) in enumerate(zip(ta, tb)):
                if x != y:
                    print(f"  first divergence at index {i}: {x} vs {y}")
                    break

    # top-5 logits: how close are the values behind the argmax?
    worst = 0.0
    worst_rel = 0.0
    n = 0
    n_id_diff = 0
    for (i, ta_, topa), (j, tb_, topb) in zip(sa, sb):
        for (ia, va), (ib, vb) in zip(topa, topb):
            if ia != ib:
                n_id_diff += 1
            worst = max(worst, abs(va - vb))
            if abs(va) > 1e-9:
                worst_rel = max(worst_rel, abs(va - vb) / abs(va))
            n += 1
    print(f"top-5 logits: {n} values compared, max |diff| = {worst:.3e}, max rel = {worst_rel:.3e}, top-5 id order diffs = {n_id_diff}")

    if len(sys.argv) > 4:
        fa = read_floats(sys.argv[3])
        fb = read_floats(sys.argv[4])
        if len(fa) != len(fb):
            print(f"logit vectors differ in length: {len(fa)} vs {len(fb)}")
            return
        amax_a = max(range(len(fa)), key=lambda k: fa[k])
        amax_b = max(range(len(fb)), key=lambda k: fb[k])
        d = [abs(x - y) for x, y in zip(fa, fb)]
        nz = sum(1 for x in d if x != 0.0)
        print(f"step-0 logits: n={len(fa)} argmax {amax_a} vs {amax_b} (equal={amax_a == amax_b})")
        print(f"step-0 logits: max |diff| = {max(d):.3e}  mean |diff| = {sum(d)/len(d):.3e}  "
              f"differing values = {nz}/{len(d)} ({100.0*nz/len(d):.2f}%)")
        rel = [abs(x - y) / max(abs(x), 1e-6) for x, y in zip(fa, fb)]
        print(f"step-0 logits: max rel diff = {max(rel):.3e}")


if __name__ == "__main__":
    main()
