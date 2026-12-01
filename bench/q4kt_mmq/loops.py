#!/usr/bin/env python3
"""loops.py -- list every backward-branch loop of one kernel in a gfx1010 .s dump.

isa_count2.py picks only the largest loop; for the MMQ skeleton we need to know
which of (kb, sub, cl, token, fill) loops survived unrolling, and what the real
per-(32 weights x 1 token) instruction count of the fully unrolled body is.
"""
import re
import sys
from collections import Counter

FUNC = re.compile(r"^(_Z\S+):")
LABEL = re.compile(r"^(\.LBB\S+):")
INSTR = re.compile(r"^([a-z][a-z0-9_]*)\b")


def parse(path):
    funcs, cur = {}, None
    for raw in open(path, encoding="utf-8", errors="replace"):
        line = raw.rstrip("\n")
        m = FUNC.match(line)
        if m:
            cur = m.group(1)
            funcs[cur] = []
            continue
        if cur is None:
            continue
        if line.startswith(".Lfunc_end") or line.lstrip().startswith(".size"):
            cur = None
            continue
        funcs[cur].append(line)
    return funcs


def insns(body):
    out = []
    for i, line in enumerate(body):
        s = line.split(";")[0].strip()
        if not s or s.startswith(".") or s.startswith("}"):
            continue
        if s.endswith(":"):
            continue
        m = INSTR.match(s)
        if m:
            out.append((i, m.group(1)))
    return out


def main(argv):
    path, filt = argv[1], argv[2]
    body = None
    for k, v in parse(path).items():
        if filt in k:
            body = v
            break
    if body is None:
        raise SystemExit("no kernel matching %r" % filt)
    labels = {}
    for i, line in enumerate(body):
        m = LABEL.match(line)
        if m:
            labels[m.group(1)] = i
    ins = insns(body)
    print("kernel %s : %d lines, %d instructions" % (filt, len(body), len(ins)))
    loops = []
    for i, line in enumerate(body):
        s = line.split(";")[0].strip()
        m = re.match(r"^(s_cbranch\S*|s_branch)\s+(\.LBB\S+)", s)
        if m and m.group(2) in labels and labels[m.group(2)] < i:
            a, b = labels[m.group(2)], i
            n = sum(1 for j, _ in ins if a <= j <= b)
            loops.append((n, m.group(2), a, b))
    loops.sort(reverse=True)
    for n, lab, a, b in loops:
        h = Counter(m for j, m in ins if a <= j <= b)
        print("  loop %-10s lines %5d..%5d  %5d insns   top: %s"
              % (lab, a, b, n, ", ".join("%s×%d" % (k, v) for k, v in h.most_common(6))))
    h = Counter(m for _, m in ins)
    print("  whole kernel: %s" % ", ".join("%s×%d" % (k, v) for k, v in h.most_common(12)))
    for pat in ("v_fma_mix_f32", "v_pk_fma_f16", "v_pk_add_f16", "v_and_or_b32",
                "ds_read_b128", "ds_read_b32", "ds_write_b128", "global_load_dwordx4",
                "v_fmac_f32", "v_fma_f32"):
        print("    %-20s %d" % (pat, h.get(pat, 0)))


if __name__ == "__main__":
    main(sys.argv)
