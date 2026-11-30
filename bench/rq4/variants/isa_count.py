#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""isa_count.py - static ISA mix of the rq4_mmvq gfx1010 kernels.

Parses the assembly emitted by
  hipcc --offload-arch=gfx1010 -O3 --cuda-device-only -S rq4_mmvq.cpp
and, for every kernel, finds the innermost hot loop (the backward branch with
the largest body inside the function's first loop nest) and counts the
instructions inside it by category:
  VALU   v_*            (includes v_fma_mix_f32, v_and_or_b32, v_pk_add_f16)
  SALU   s_*            (s_mov, s_cbranch, s_and, ...)
  VMEM   global_* / scratch_* / buffer_*
  LDS    ds_*
  OTHER  everything else (waitcnt, s_clause, ...)

Usage: python isa_count.py rq4_mmvq_gfx1010.s [func_filter]
"""
import re
import sys
from collections import Counter, OrderedDict

CAT = OrderedDict([
    ("VALU", re.compile(r"^\s*(v_[a-z0-9_]+)")),
    ("SALU", re.compile(r"^\s*(s_[a-z0-9_]+)")),
    ("VMEM", re.compile(r"^\s*((?:global|scratch|buffer|flat)_[a-z0-9_]+)")),
    ("LDS", re.compile(r"^\s*(ds_[a-z0-9_]+)")),
])


def category(line):
    for name, rx in CAT.items():
        if rx.match(line):
            return name
    return "OTHER"


def parse_functions(path):
    funcs = OrderedDict()
    cur = None
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"^(_Z\S+):\s*;", line)
        if m:
            cur = m.group(1)
            funcs[cur] = []
            continue
        if cur is not None:
            if line.startswith(".Lfunc_end") or line.strip().startswith(".size"):
                cur = None
                continue
            funcs[cur].append(line.rstrip("\n"))
    return funcs


def find_loops(body):
    """Return list of (label, start_idx, end_idx) for backward branches."""
    labels = {}
    for i, line in enumerate(body):
        m = re.match(r"^(\.LBB\d+_\d+):", line)
        if m:
            labels[m.group(1)] = i
    loops = []
    for i, line in enumerate(body):
        m = re.search(r"\b(s_cbranch\S*|s_branch)\s+(\.LBB\d+_\d+)", line)
        if m and m.group(2) in labels and labels[m.group(2)] < i:
            loops.append((m.group(2), labels[m.group(2)], i))
    return loops


def count(body, a, b):
    c = Counter()
    for line in body[a:b + 1]:
        c[category(line)] += 1
    return c


def demangle(name):
    """very rough: keep the template args of the rq4 kernels"""
    for key in ("rq4_mmvq", "probe_mmvq", "qb_mmvq", "mul_mat_vec_q4_K_1", "mul_mat_vec_lite_1"):
        if key in name:
            args = re.findall(r"Li(\d+)E", name)
            return key + ("<" + ",".join(args) + ">" if args else "")
    return name


def main():
    path = sys.argv[1]
    filt = sys.argv[2] if len(sys.argv) > 2 else ""
    funcs = parse_functions(path)
    print(f"# {len(funcs)} device functions in {path}\n")
    rows = []
    for name, body in funcs.items():
        if filt and filt not in name:
            continue
        loops = find_loops(body)
        if not loops:
            continue
        # outermost loop = the one whose body contains the others; report the
        # largest backward-branch body (the k-loop) and the smallest (inner)
        loops.sort(key=lambda x: x[2] - x[1])
        inner = loops[0]
        outer = loops[-1]
        ci = count(body, inner[1], inner[2])
        co = count(body, outer[1], outer[2])
        rows.append((demangle(name), inner, ci, outer, co))
    for name, inner, ci, outer, co in rows:
        tot_i = sum(ci.values())
        tot_o = sum(co.values())
        print(f"{name}")
        print(f"   inner loop @ {inner[0]}  lines {inner[1]}..{inner[2]}: "
              f"total {tot_i:3d} = " + " ".join(f"{k}={ci[k]}" for k in list(CAT) + ["OTHER"]))
        print(f"   outer loop @ {outer[0]}  lines {outer[1]}..{outer[2]}: "
              f"total {tot_o:3d} = " + " ".join(f"{k}={co[k]}" for k in list(CAT) + ["OTHER"]))
        print()


if __name__ == "__main__":
    main()
