#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""isa_weighted.py -- naive AND throughput-weighted instruction cost per group.

The naive count (1 slot per instruction) is an optimistic lower bound on ALU
time: on gfx10 several classes do NOT retire one instruction per lane per cycle.
Class costs used below (scheduler slots per instruction, i.e. 1/throughput):

  v_mul_i32_i24, v_mad_i32_i24, v_mul_hi_i32  4   (integer 24-bit multiply, 1/4)
  v_cvt_*                                     4   (conversions, 1/4)
  v_fma_mix*, v_mix*, v_pk_*                  2   (VOP3P mixed/packed, 1/2)
  everything else v_*                         1
  s_* / global_* / ds_*                       1   (one issue slot each)

The rates are the GCN/RDNA "one instruction per 4 cycles" family table; they are
NOT load-bearing for the verdict (see RESULTS.md: the two transposed kernels
share 48 of their 94 instructions -- the emulated dp4a core -- so their ranking
is rate-model independent).  They ARE load-bearing for "where is the ALU
ceiling", and they calibrate well: this model predicts 0.95 alu/mem for row-major
Q4_K on lm_head, and the measured 332.5 GB/s is exactly 0.79 of the 421 GB/s
ceiling.

Usage: python isa_weighted.py <kernel=asm:func:groups> ...
"""
import json
import re
import sys

COST4 = re.compile(r"^(v_mul_i32_i24|v_mad_i32_i24|v_mul_hi_i32|v_mul_u32_u24|"
                   r"v_cvt_[a-z0-9_]+|v_cndmask_b32)$")
COST2 = re.compile(r"^(v_fma_mix[a-z0-9_]*|v_mix[a-z0-9_]*|v_pk_[a-z0-9_]+|"
                   r"v_perm_b32)$")

INSTR = re.compile(r"^([a-z][a-z0-9_]*)\b")
FUNC = re.compile(r"^(_Z\S+):")
LABEL = re.compile(r"^(\.LBB\S+):")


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


def loop_body(body):
    labels = {}
    for i, line in enumerate(body):
        m = LABEL.match(line)
        if m:
            labels[m.group(1)] = i
    best = None
    for i, line in enumerate(body):
        s = line.split(";")[0].strip()
        m = re.match(r"^(s_cbranch\S*|s_branch)\s+(\.LBB\S+)", s)
        if m and m.group(2) in labels and labels[m.group(2)] < i:
            n = 0
            for j in range(labels[m.group(2)], i + 1):
                t = body[j].split(";")[0].strip()
                if t and not t.startswith(".") and not t.endswith(":") and INSTR.match(t):
                    n += 1
            if best is None or n > best[0]:
                best = (n, labels[m.group(2)], i)
    return best


def cost(m):
    if COST4.match(m):
        return 4
    if COST2.match(m):
        return 2
    return 1


def analyze(path, func, groups):
    funcs = parse(path)
    keys = [k for k in funcs if func in k]
    if not keys:
        raise SystemExit("no %r in %s" % (func, path))
    body = funcs[keys[0]]
    n, a, b = loop_body(body)
    hist = {}
    for j in range(a, b + 1):
        t = body[j].split(";")[0].strip()
        if not t or t.startswith(".") or t.endswith(":"):
            continue
        m = INSTR.match(t)
        if not m:
            continue
        hist[m.group(1)] = hist.get(m.group(1), 0) + 1
    naive = sum(hist.values()) / groups
    weighted = sum(v * cost(k) for k, v in hist.items()) / groups
    return dict(func=keys[0], groups=groups, loop_insns=n, naive=naive,
                weighted=weighted, hist={k: v for k, v in sorted(hist.items(), key=lambda x: -x[1])},
                ratio=weighted / naive)


def main(argv):
    kernels = {
        "Q4_K row-major <4,4>": ("qb_var_gfx1010.s", "q4_K_1ILi4ELi4", 4.0),
        "Q4_K-T": ("q4kt.hsaco.s", "mul_mat_vec_q4kt_kernelILi4", 8.0),
        "QB-66 row-major <4,4>": ("qb_var_gfx1010.s", "qb45_mmvqILi4ELi4ELi0", 4.0),
        "QB-66-T c32": ("qb66t_gfx1010.s", "qb66t_mmvqILi4", 8.0),
        "QB-66-T q4korder": ("qb66t_gfx1010.s", "qb66t_mmvq_q4korderILi4", 8.0),
        "QB-66-T f16": ("qb66t_gfx1010.s", "qb66t_mmvq_f16ILi4", 8.0),
    }
    out = {}
    print("%-24s %8s %8s %8s %6s" % ("kernel", "naive/g", "weighted/g", "x", "loop"))
    for name, (asm, fn, g) in kernels.items():
        try:
            r = analyze(asm, fn, g)
        except SystemExit as e:
            print("%-24s  SKIP (%s)" % (name, e))
            continue
        out[name] = r
        print("%-24s %8.1f %8.1f %8.2f %6d" % (name, r["naive"], r["weighted"], r["ratio"], r["loop_insns"]))
    json.dump(out, open("isa_weighted.json", "w"), indent=2)
    print("\nwrote isa_weighted.json")
    for name, r in out.items():
        print("\n# %s  (top classes /%d weights)" % (name, 32))
        for k, v in list(r["hist"].items())[:16]:
            print("   %6.2f %-28s cost %d" % (v / r["groups"], k, cost(k)))


if __name__ == "__main__":
    main(sys.argv)
