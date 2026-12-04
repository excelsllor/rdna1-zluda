#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dyn.py -- static footprint + exact dynamic instruction count of one gfx1010
`clang -S` dump, for kernels whose inner loops are rolled (isa_count2.py only
measures the *static* body, which is the footprint but not the executed count).

Model: every backward-branch loop inside the kernel is a loop with a known trip
count (all of them here are 2: p/hh/wp token-chains and the LDS fill), nested
arbitrarily.  The dynamic count is evaluated recursively over that nesting, and
is *validated* against the fma budget: a k-block body must issue exactly
8 groups * M_TILE tokens * 32 MAC = 32 v_fma_mix_f32 per (group*token), so
dynamic fma / (32 * 8 * M_TILE) must be 1.00.  If that ratio is not 1.00 the
loop model is wrong and the number is not reported as trusted.

  python dyn.py <asm.s> --func SUBSTR --tokens 16 [--trips 2]
"""
import re
import sys
from collections import Counter

FUNC = re.compile(r"^(_Z\S+):")
LABEL = re.compile(r"^(\.LBB\S+):")
INSTR = re.compile(r"^([a-z][a-z0-9_]*)\b")
BR = re.compile(r"^(s_cbranch\S*|s_branch)\s+(\.LBB\S+)")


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


def real_insns(body, a, b):
    n = 0
    nf = 0
    out = Counter()
    for line in body[a:b + 1]:
        s = line.split(";")[0].strip()
        if not s or s.startswith(".") or s.endswith(":"):
            continue
        m = INSTR.match(s)
        if not m:
            continue
        n += 1
        out[m.group(1)] += 1
        if m.group(1) == "v_fma_mix_f32":
            nf += 1
    return n, nf, out


def find_loops(body):
    labels = {}
    for i, line in enumerate(body):
        m = LABEL.match(line)
        if m:
            labels[m.group(1)] = i
    loops = []
    for i, line in enumerate(body):
        s = line.split(";")[0].strip()
        m = BR.match(s)
        if m and m.group(2) in labels and labels[m.group(2)] < i:
            a = labels[m.group(2)]
            n, nf, _ = real_insns(body, a, i)
            loops.append(dict(lab=m.group(2), a=a, b=i, n=n, fma=nf))
    return loops


def main(argv):
    path = argv[1]
    filt = ""
    tokens = 16
    trips = 2
    i = 2
    while i < len(argv):
        if argv[i] == "--func":
            filt = argv[i + 1]; i += 2
        elif argv[i] == "--tokens":
            tokens = int(argv[i + 1]); i += 2
        elif argv[i] == "--trips":
            trips = int(argv[i + 1]); i += 2
        else:
            i += 1
    body = None
    for k, v in parse(path).items():
        if filt in k:
            body = v
            break
    if body is None:
        print("no kernel matching %r" % filt)
        return 1
    loops = find_loops(body)
    if not loops:
        print("no loop found")
        return 1
    # several branches can target the same label (rotated loops): keep one
    uniq = {}
    for l in loops:
        uniq.setdefault((l["a"], l["b"]), l)
    loops = list(uniq.values())
    # the k-block loop: the span that contains the most real instructions
    root = max(loops, key=lambda l: l["n"])

    def children(l):
        out = [c for c in loops if c is not l and l["a"] <= c["a"] and c["b"] <= l["b"]
               and not (c["n"] >= 0.95 * l["n"])]   # same loop, second back-edge
        # keep only the topmost ones (drop those nested in another child)
        top = []
        for c in sorted(out, key=lambda c: c["a"]):
            if not top or not (top[-1]["a"] <= c["a"] and c["b"] <= top[-1]["b"]):
                top.append(c)
        return top

    def cost(l):
        kids = children(l)
        own = l["n"] - sum(k["n"] for k in kids)
        fown = l["fma"] - sum(k["fma"] for k in kids)
        ct = cf = 0
        mix = Counter()
        _, _, mx = real_insns(body, l["a"], l["b"])
        for k in kids:
            _, _, kmx = real_insns(body, k["a"], k["b"])
            mx.subtract(kmx)
        mix.update({k: v for k, v in mx.items() if v > 0})
        for k in kids:
            a, b, km = cost(k)
            ct += a
            cf += b
            mix.update(km)
        return trips * (own + ct), trips * (fown + cf), Counter({k: trips * v for k, v in mix.items()})

    kids = children(root)
    outside = root["n"] - sum(k["n"] for k in kids)
    foutside = root["fma"] - sum(k["fma"] for k in kids)
    _, _, omix = real_insns(body, root["a"], root["b"])
    for k in kids:
        _, _, kmx = real_insns(body, k["a"], k["b"])
        omix.subtract(kmx)
    mix = Counter({k: v for k, v in omix.items() if v > 0})
    dyn = outside
    fdyn = foutside
    for k in kids:
        a, b, km = cost(k)
        dyn += a
        fdyn += b
        mix.update(km)
    whole, whole_fma, _ = real_insns(body, 0, len(body) - 1)
    budget = 32.0 * 8.0 * tokens
    print("  kernel %-46s whole %5d (%6.1f KB)" % (filt[:46], whole, whole * 8 / 1024.0))
    print("  static k-block body %5d insns (%6.1f KB)    dynamic %6d  ->  %.1f instr/(32w*tok)"
          % (root["n"], root["n"] * 8 / 1024.0, dyn, dyn / (8.0 * tokens)))
    print("  fma budget check: %d/(%.0f) = %.3f %s"
          % (fdyn, budget, fdyn / budget, "OK" if abs(fdyn / budget - 1.0) < 1e-9 else "** MODEL WRONG **"))
    print("  loops (trip %d): %s" % (trips, ", ".join("%s:%d" % (l["lab"], l["n"]) for l in kids)))
    top = [f"{k}×{v/(8.0*tokens):.2f}" for k, v in mix.most_common(10)]
    print("  dynamic mix /(32w*tok): " + ", ".join(top))
    if "--all" in argv:
        for k, v in mix.most_common():
            print("    %-24s %7.3f" % (k, v / (8.0 * tokens)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
