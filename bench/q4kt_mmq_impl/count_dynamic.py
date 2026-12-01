#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""count_dynamic.py -- per-(32 weights x 1 token) instruction count of a
clang `-S` gfx1010 dump, accounting for the loops that survived unrolling.

isa_count2.py takes only the largest loop; that is exact for a fully unrolled
body (our MMQ kernel, modulo the small fill loop) but undercounts a kernel whose
token loop is still rolled (the shipped MMV: 2 tokens per iteration, 4
iterations).  Here the nested fma-bearing loop is multiplied out.

  python count_dynamic.py <asm.s> --func SUBSTR --tokens T --m_tile M

units per k-block body = 8 groups * tokens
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


def insns(body, a, b):
    c = Counter()
    for line in body[a:b + 1]:
        s = line.split(";")[0].strip()
        if not s or s.startswith(".") or s.endswith(":"):
            continue
        m = INSTR.match(s)
        if m:
            c[m.group(1)] += 1
    return c


def main(argv):
    path = argv[1]
    filt = ""
    tokens = 8
    i = 2
    while i < len(argv):
        if argv[i] == "--func":
            filt = argv[i + 1]; i += 2
        elif argv[i] == "--tokens":
            tokens = int(argv[i + 1]); i += 2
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

    labels = {}
    for n, line in enumerate(body):
        m = LABEL.match(line)
        if m:
            labels[m.group(1)] = n
    loops = []
    for n, line in enumerate(body):
        s = line.split(";")[0].strip()
        m = re.match(r"^(s_cbranch\S*|s_branch)\s+(\.LBB\S+)", s)
        if m and m.group(2) in labels and labels[m.group(2)] < n:
            loops.append((labels[m.group(2)], n))
    if not loops:
        print("no backward branch found")
        return 1

    outer = max(loops, key=lambda ab: ab[1] - ab[0])
    oc = insns(body, *outer)
    otot = sum(oc.values())
    whole = sum(insns(body, 0, len(body) - 1).values())

    inner = [ab for ab in loops if ab[0] > outer[0] and ab[1] < outer[1]
             and insns(body, *ab).get("v_fma_mix_f32", 0) > 0]
    units_total = 8.0 * tokens            # (32 weights x 1 token) units per k-block

    if inner:
        # The dynamic fma budget of one k-block body is the invariant that
        # pins the trip count: 8 groups * tokens * 32 MAC == 32 fma each.
        # Several nested loops can carry the same fma block (LLVM emits a
        # rotated one-pass guard around the real loop); the innermost one is the
        # real loop, the outer ones then run once and cancel out of the
        # (otot - ttot + trips*ttot) expression below.
        need_fma = 8.0 * tokens * 32.0
        cand = []
        for ab in inner:
            c = insns(body, *ab)
            cand.append((ab, sum(c.values()), c.get("v_fma_mix_f32", 0)))
        fmax = max(c[2] for c in cand)
        same = [c for c in cand if c[2] == fmax]
        same.sort(key=lambda c: c[1])            # innermost first
        tok, ttot, tfma = same[0]
        trips = max(1.0, round(need_fma / tfma))
        dyn = otot + (trips - 1.0) * ttot
        print("%-28s k-block loop %5d, token loop %5d (%d fma), trips %.0f (fma budget %.0f/%d)"
              % (filt[:28], otot, ttot, tfma, trips, need_fma, fmax))
    else:
        # fully unrolled: only the small fill loop can still be rolled
        fill = [ab for ab in loops if ab is not outer]
        dyn = otot
        extra = 0
        for ab in fill:
            n = sum(insns(body, *ab).values())
            if n < 200:                    # the fill loop, not a k-body copy
                extra += 0                      # handled by the caller (see RESULTS.md)
        print("%-28s fully unrolled k-block loop %5d (kernel %d, %d other small loops)"
              % (filt[:28], otot, whole, len(fill)))

    print("  -> %.1f instr per (32 weights x 1 token)   [%d fma in body]"
          % (dyn / units_total, oc.get("v_fma_mix_f32", 0)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
