#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""isa_count2.py -- strict per-group ISA mix of gfx1010 MMVQ kernels.

Difference vs bench/rq4/variants/isa_count.py: the ASM text emitted by
`hipcc --cuda-device-only -S` interleaves comments (`; %bb.0:`), directives
(`.cfi_*`, `.set`, `.size`) and labels with the real instructions, so the old
counter inflated `total`/`OTHER`.  Here every line is filtered to a real
instruction (mnemonic + operands, comments stripped) before it is classified.

Categories (never summed -- different issue resources):
  VALU  v_*                 vector ALU
  SALU  s_*                 scalar ALU (includes s_cbranch, s_waitcnt)
  VMEM  global_*/buffer_*/flat_*/scratch_*   vector memory
  SMEM  s_load/s_store/s_buffer_*            scalar memory
  LDS   ds_*/v_readlane/v_writelane          LDS + lane shuffles
  OTHER residual

Usage:
  python isa_count2.py <asm.s> [--func SUBSTR] [--groups N] [--show] [--json out]
"""
import json
import re
import sys
from collections import OrderedDict

CATS = OrderedDict([
    # order matters: SMEM (s_load/s_store) must be tested before the generic s_*
    ("VALU", re.compile(r"^v_")),
    ("SMEM", re.compile(r"^(s_load|s_store|s_buffer_load|s_buffer_store|s_atomic|s_memtime)")),
    ("VMEM", re.compile(r"^(global_|buffer_|flat_|scratch_|image_|tbuffer_)")),
    ("LDS", re.compile(r"^(ds_|v_readlane|v_writelane|v_readfirstlane)")),
    ("SALU", re.compile(r"^s_[a-z]")),
])
CATNAMES = list(CATS) + ["OTHER"]
INSTR = re.compile(r"^([a-z][a-z0-9_]*)\b")
FUNC = re.compile(r"^(_Z\S+):")
LABEL = re.compile(r"^(\.LBB\S+):")


def classify(mnem):
    for name, rx in CATS.items():
        if rx.match(mnem):
            return name
    return "OTHER"


def parse(path):
    funcs = OrderedDict()
    cur = None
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
    """-> list of (index, mnemonic, full_line) for real instructions only."""
    out = []
    for i, line in enumerate(body):
        s = line.split(";")[0].strip()
        if not s or s.startswith(".") or s.startswith("}"):
            continue
        if s.endswith(":"):
            continue
        m = INSTR.match(s)
        if not m:
            continue
        out.append((i, m.group(1), s))
    return out


def loops(body):
    """backward branches -> (label, target_idx, branch_idx) over *line* indices."""
    labels = {}
    for i, line in enumerate(body):
        m = LABEL.match(line)
        if m:
            labels[m.group(1)] = i
    res = []
    for i, line in enumerate(body):
        s = line.split(";")[0].strip()
        m = re.match(r"^(s_cbranch\S*|s_branch)\s+(\.LBB\S+)", s)
        if m:
            tgt = labels.get(m.group(2))
            if tgt is not None and tgt < i:
                res.append((m.group(2), tgt, i))
    return res


def count(body, a, b):
    c = {k: 0 for k in CATNAMES}
    for i, mnem, _ in insns(body):
        if a <= i <= b:
            c[classify(mnem)] += 1
    return c


def demangle(name):
    key = name
    for k in ("qb45_mmvq", "mul_mat_vec_q4_K_1", "qb66t", "q4kt", "rq4t_mmvq", "mul_mat_vec_q4kt_kernel"):
        if k in name:
            args = re.findall(r"Li(\d+)E", name)
            return k + ("<" + ",".join(args) + ">" if args else "")
    return name[:60]


def main(argv):
    path = argv[1]
    filt = ""
    groups = 1.0
    show = False
    js = None
    i = 2
    while i < len(argv):
        if argv[i] == "--func":
            filt = argv[i + 1]; i += 2
        elif argv[i] == "--groups":
            groups = float(argv[i + 1]); i += 2
        elif argv[i] == "--show":
            show = True; i += 1
        elif argv[i] == "--json":
            js = argv[i + 1]; i += 2
        else:
            i += 1

    funcs = parse(path)
    rows = []
    for name, body in funcs.items():
        if filt and filt not in name:
            continue
        ls = loops(body)
        if not ls:
            continue
        ls.sort(key=lambda x: x[2] - x[1])
        rows.append((name, body, ls))
    if not rows:
        print("no kernel matched %r in %s (%d funcs)" % (filt, path, len(funcs)))
        return 1

    w = max(len(demangle(n)) for n, _, _ in rows)
    print("# %s  (per-group divisor = %g groups per loop body)" % (path, groups))
    hdr = "%-*s %8s %6s %6s %6s %5s %6s %6s" % (w, "kernel", "loop", "VALU", "SALU", "VMEM", "SMEM", "LDS", "OTHER")
    print(hdr)
    out = []
    for name, body, ls in rows:
        # the hot (k) loop: largest body by instruction count
        best = None
        for lab, a, b in ls:
            n = sum(1 for i, m, _ in insns(body) if a <= i <= b)
            if best is None or n > best[0]:
                best = (n, lab, a, b)
        n, lab, a, b = best
        c = count(body, a, b)
        g = {k: v / groups for k, v in c.items()}
        tot = sum(g.values())
        print("%-*s %8s %6.1f %6.1f %6.1f %5.1f %6.1f %6.1f  tot/grp %.1f  (loop: %d insns, lines %d..%d)"
              % (w, demangle(name), lab, g["VALU"], g["SALU"], g["VMEM"], g["SMEM"], g["LDS"],
                 g["OTHER"], tot, n, a, b))
        out.append(dict(kernel=demangle(name), mangled=name, loop=lab,
                        raw=c, per_group={k: v / groups for k, v in c.items()},
                        groups_per_body=groups, loop_insns=n,
                        lines=[a, b]))
        if show:
            print("    --- listing %s (%d..%d) ---" % (lab, a, b))
            for i, m, s in insns(body):
                if a <= i <= b:
                    print("    %s" % s)
            print("    --- end ---")
    if js:
        json.dump(out, open(js, "w"), indent=2)
        print("\nwrote %s" % js)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
