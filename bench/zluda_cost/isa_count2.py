#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""isa_count2.py - count the "instructions per 32-weight group" of one loop body
on two different ISAs, with the same categoriser, so the numbers are comparable.

  python isa_count2.py cost_sm86.ptx            # PTX / sm_86  (CUDA path)
  python isa_count2.py rq4_mmvq_gfx1010.s rq4   # AMDGCN / gfx1010 (HIP path)

Categories
  ALU   arithmetic on registers, the analog of AMDGCN's "VALU":
        PTX  add/sub/mul/fma/and/or/xor/shr/shl/lop3/cvt/mov.*/selp/min/max
        GCN  v_*
  MEM   ld/st (PTX) or global_/buffer_/scratch_/ds_/flat_ (GCN)
  SALU  s_* (GCN) or ld.param/mov from param (PTX: counted in ALU)
  CTL   branch/predicate bookkeeping (bra, setp, s_cbranch, ...)

A "loop" is the smallest backward branch span inside a function, which is what
bench/rq4/kernel/isa_count.py measured for the 96.0 VALU/group figure.
"""
import re
import sys
from collections import Counter, OrderedDict

PTX_ALU = re.compile(
    r"^(add|sub|mul|fma|and|or|xor|not|shr|shl|lop3|cvt|mov|selp|min|max|"
    r"neg|abs|setp|set|mad|div|rem|bfe|bfi|prmt|shf|brev|clz|popc)\b")
PTX_MEM = re.compile(r"^(ld|st|ldu|atom|red|prefetch|isspace)\b")
PTX_CTL = re.compile(r"^(@%p\d+\s+)?(bra|ret|call|exit|brx)")

GCN_VALU = re.compile(r"^\s*v_[a-z0-9_]+")
GCN_SALU = re.compile(r"^\s*s_[a-z0-9_]+")
GCN_MEM = re.compile(r"^\s*((?:global|scratch|buffer|flat|ds|s_buffer)_[a-z0-9_]+)")


def ptx_category(line):
    s = line.strip()
    if not s or s.startswith("//") or s.startswith("."):
        return None
    if PTX_MEM.match(s):
        return "MEM"
    if PTX_CTL.match(s):
        return "CTL"
    if PTX_ALU.match(s):
        return "ALU"
    return "OTHER"


def gcn_category(line):
    for name, rx in (("ALU", GCN_VALU), ("SALU", GCN_SALU), ("MEM", GCN_MEM)):
        if rx.match(line):
            return name
    s = line.strip()
    if s.startswith("s_branch") or s.startswith("s_cbranch") or s.startswith("s_endpgm"):
        return "CTL"
    if s.startswith(("s_waitcnt", "s_clause", "s_nop")):
        return "OTHER"
    return "OTHER"


def insn_key(line, isa):
    s = line.strip()
    m = re.match(r"^(@%p\d+\s+)?([a-z0-9_.]+)", s)
    return m.group(2) if m else s


# --------------------------------------------------------------------- filters
def ptx_functions(lines):
    """yield (name, start, end) for every function/entry body in a .ptx"""
    out = []
    i = 0
    n = len(lines)
    while i < n:
        m = re.match(r"^\.(?:visible\s+)?\.?(?:func|entry)\s+(?:\([^)]*\)\s*)?([\w$]+)\s*\(", lines[i]) \
            or re.match(r"^\.(?:visible\s+)?\.?(?:func|entry)\s+([\w$]+)", lines[i])
        if m:
            j = i
            while j < n and "{" not in lines[j]:
                j += 1
            depth = 0
            k = j
            while k < n:
                depth += lines[k].count("{") - lines[k].count("}")
                if depth <= 0 and k > j:
                    break
                k += 1
            out.append((m.group(1), j, min(k, n - 1)))
            i = k + 1
            continue
        i += 1
    return out


def gcn_functions(lines):
    out = []
    start = None
    name = None
    for i, line in enumerate(lines):
        m = re.match(r"^(_Z\S+):\s*;", line) \
            or re.match(r"^([A-Za-z_$][\w.$]*):\s*$", line)
        if m:
            if start is not None:
                out.append((name, start, i))
            name, start = m.group(1), i
            continue
        if start is not None and (line.startswith(".Lfunc_end") or line.strip().startswith(".size")):
            out.append((name, start, i))
            start = None
    if start is not None:
        out.append((name, start, len(lines) - 1))
    return out


def find_loops(body, isa):
    labels = {}
    for i, line in enumerate(body):
        m = re.match(r"^(\$L__BB\d+_\d+|\.LBB\d+_\d+):", line.strip())
        if m:
            labels[m.group(1)] = i
    loops = []
    for i, line in enumerate(body):
        if isa == "ptx":
            m = re.search(r"\bbra(?:\.uni)?\s+(\$L__BB\d+_\d+)", line)
        else:
            m = re.search(r"\b(s_cbranch\S*|s_branch)\s+(\.LBB\d+_\d+)", line)
        if not m:
            continue
        tgt = m.group(1) if isa == "ptx" else m.group(2)
        if tgt in labels and labels[tgt] < i:
            loops.append((tgt, labels[tgt], i))
    return loops


def count_span(body, a, b, isa):
    cat = ptx_category if isa == "ptx" else gcn_category
    keys = Counter()
    cats = Counter()
    for line in body[a:b + 1]:
        c = cat(line)
        if c is None:
            continue
        cats[c] += 1
        keys[insn_key(line, isa)] += 1
    return cats, keys


def report(path, filt="", isa=None):
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    if isa is None:
        isa = "gcn" if path.endswith(".s") else "ptx"
    funcs = ptx_functions(lines) if isa == "ptx" else gcn_functions(lines)
    print(f"# {path}: {len(funcs)} functions, isa={isa}\n")
    for name, s, e in funcs:
        if filt and filt not in name:
            continue
        body = lines[s:e + 1]
        loops = find_loops(body, isa)
        if loops:
            # hot loop = the backward-branch span with the most ALU work (the
            # smallest span is often a tail/epilogue block)
            best = None
            for tgt, a, b in loops:
                cats, keys = count_span(body, a, b, isa)
                if best is None or cats["ALU"] > best[3]["ALU"]:
                    best = (tgt, a, b, cats, keys)
            tgt, a, b, cats, keys = best
            label = "loop " + tgt
            if len(loops) > 1:
                label += f" (of {len(loops)})"
        else:
            a, b = 0, len(body) - 1
            label = "whole body"
            cats, keys = count_span(body, a, b, isa)
        tot = sum(cats.values())
        print(f"{name}")
        print(f"  {label}: {tot} instructions = "
              + " ".join(f"{k}={cats[k]}" for k in ("ALU", "MEM", "SALU", "CTL", "OTHER") if cats[k]))
        top = " ".join(f"{k}x{v}" for k, v in keys.most_common(14))
        print(f"    {top}\n")


if __name__ == "__main__":
    report(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "",
           sys.argv[3] if len(sys.argv) > 3 else None)
