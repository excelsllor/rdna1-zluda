#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""count_groups.py - instructions per 32-weight group, same unit for both ISAs.

  py -3.11 count_groups.py q4kt_sm86.ptx  mul_mat_vec_q4kt_multi_kernelILi2E
  py -3.11 count_groups.py dis.txt        mul_mat_vec_q4kt_multi_kernelILi2E gcn

What is counted
  The k-block loop body of the MMV kernel: the loop with the most ALU inside the
  requested symbol.  One iteration of it covers 8 qs granules = 8 * 32 weights
  for T tokens, i.e. 8*T "group-tokens", so

      ALU per group-token = ALU(loop) / (8*T)
      ALU per group       = ALU(loop) / 8          (all T tokens together)

  The LDS-fill loop nested inside it is reported separately and also subtracted
  ("compute only"), because it is the activation stage, not the dot product: it
  is O(T) and independent of the number of rows.

  A "group" is one 16-byte qs granule = 32 weights of one output row (half a
  32-value Q4_K sub-block), which is the unit the HIP 96.0 VALU/group figure was
  measured in.

Categories, identical to bench/zluda_cost/isa_count2.py so the numbers can be
compared with that report: ALU = arithmetic on registers, MEM = ld/st (or
global_/ds_/buffer_/...), CTL = branch/predicate, SALU/OTHER = the rest.
"""
import re
import sys
from collections import Counter

PTX_ALU = re.compile(
    r"^(add|sub|mul|fma|and|or|xor|not|shr|shl|lop3|cvt|mov|selp|min|max|"
    r"neg|abs|setp|set|mad|div|rem|bfe|bfi|prmt|shf|brev|clz|popc)\b")
PTX_MEM = re.compile(r"^(ld|st|ldu|atom|red|prefetch)\b")
PTX_CTL = re.compile(r"^(bra|ret|call|exit|brx)\b")

GCN_VALU = re.compile(r"^v_[a-z0-9_]+")
GCN_SALU = re.compile(r"^s_[a-z0-9_]+")
GCN_MEM = re.compile(r"^((?:global|scratch|buffer|flat|ds|s_buffer)_[a-z0-9_]+)")

OP_RE = re.compile(r"^(@!?%p\d+\s+)?([a-z][a-z0-9_.]*)")


def opcode(line):
    """Opcode of one PTX/GCN line, or None.

    PTX inline asm from cuda_fp16.hpp shows up as "{add.f16x2 %r1,%r2,%r3;" and
    "{.reg .f16 low,high;" / "cvt.f32.f16 %r1, low;}", so the leading brace has
    to be stripped and register-declaration lines skipped.
    """
    s = line.split("//")[0].strip()
    if not s:
        return None
    if s.startswith("{"):
        s = s.lstrip("{").strip()
        if not s or s.startswith("."):
            return None
    s = s.rstrip(";}").rstrip().rstrip(";")
    if not s or s.startswith(".") or s.startswith("$"):
        return None
    m = OP_RE.match(s)
    return m.group(2) if m else None


def ptx_lines(text):
    """(line_no, opcode) for every instruction of the PTX text."""
    out = []
    for i, raw in enumerate(text.splitlines()):
        s = raw.split("//")[0].strip()
        if not s:
            continue
        # inline-asm scope: "{.reg .f16 low,high;" declares registers, skip it
        if s.startswith("{"):
            s = s.lstrip("{").strip()
            if not s or s.startswith("."):
                continue
        s = s.rstrip(";").strip()
        if not s or s[0] in ".@}" or s.startswith("//"):
            if s[:2] == "@!" or s[:1] == "@":
                pass
            else:
                continue
        op = opcode(s)
        if op is None:
            continue
        out.append((i, op))
    return out


def gcn_lines(text):
    out = []
    for i, raw in enumerate(text.splitlines()):
        s = raw.split("//")[0]
        if not s.strip():
            continue
        if not s[0].isspace() and not s.lstrip().startswith(("s_", "v_", "buffer_",
                                                            "global_", "ds_", "flat_",
                                                            "scratch_", "s_buffer_")):
            continue          # label / directive
        op = opcode(s)
        if op is None or not op[0].isalpha():
            continue
        out.append((i, op))
    return out


def ptx_category(op):
    if PTX_MEM.match(op):
        return "MEM"
    if PTX_CTL.match(op):
        return "CTL"
    if PTX_ALU.match(op):
        return "ALU"
    return "OTHER"


def gcn_category(op):
    if GCN_VALU.match(op):
        return "ALU"
    if GCN_SALU.match(op):
        return "SALU"
    if GCN_MEM.match(op):
        return "MEM"
    if op.startswith(("s_branch", "s_cbranch", "s_endpgm")):
        return "CTL"
    return "OTHER"


def read_text(path):
    """Read a dump as text: llvm-objdump output on Windows is often UTF-16LE."""
    raw = open(path, "rb").read()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8", errors="replace")


def symbol_span(lines, needle, isa):
    """[start, end] line range of the function/entry whose name contains needle.

    The body end is found by brace depth, not by "a line that is just }": the
    CUDA headers implement __hadd2/__low2float as inline asm whose closing brace
    also sits at column 0.
    """
    for i, s in enumerate(lines):
        if needle in s and (s.startswith(".visible .entry") or s.startswith(".entry")
                            or s.startswith("_Z") or s.startswith(".func")
                            or (isa == "gcn" and s.rstrip().endswith(":"))):
            if isa == "gcn":
                sym_re = re.compile(r"^[0-9a-f]{6,16} <.*>:\s*$")
                for j in range(i + 1, len(lines)):
                    t = lines[j].strip()
                    if j > i + 2 and (sym_re.match(t) or t.startswith(".Lfunc_end")
                                      or t.startswith(".size")
                                      or t.startswith("Disassembly of section")):
                        return i, j - 1
                return i, len(lines) - 1
            # PTX: the signature ends with a line that is exactly "{"
            j = i
            while j < len(lines) and lines[j].strip() != "{":
                j += 1
            depth = 0
            k = j
            while k < len(lines):
                depth += lines[k].count("{") - lines[k].count("}")
                if depth == 0 and k > j:
                    return i, k
                k += 1
    raise SystemExit(f"symbol {needle!r} not found")


LABEL = re.compile(r"^(\$L__BB\d+_\d+|\.LBB\d+_\d+):")


def loops_in(span_lines, isa):
    """[(target_line, start, end)] for every backward branch inside the span."""
    labels = {}
    for i, s in enumerate(span_lines):
        m = LABEL.match(s.strip())
        if m:
            labels[m.group(1)] = i
    out = []
    for i, s in enumerate(span_lines):
        if isa == "ptx":
            m = re.search(r"\bbra(?:\.uni)?\s+(\$L__BB\d+_\d+)", s)
            tgt = m.group(1) if m else None
        else:
            m = re.search(r"\b(s_cbranch\S*|s_branch)\s+(\.LBB\d+_\d+)", s)
            tgt = m.group(2) if m else None
        if tgt and tgt in labels and labels[tgt] < i:
            out.append((tgt, labels[tgt], i))
    return out


def count(lines, a, b, isa):
    cat = ptx_category if isa == "ptx" else gcn_category
    cats = Counter()
    keys = Counter()
    for i in range(a, b + 1):
        s = lines[i]
        op = opcode(s)
        if op is None:
            continue
        c = cat(op)
        cats[c] += 1
        keys[op] += 1
    return cats, keys


def barrier_lines(body, isa):
    """Line numbers of the __syncthreads() that bracket every k-block iteration.

    The MMV kernel is
        for (kb = kb0; kb < kb1; ++kb) {
            __syncthreads();   // <- bar A
            q4kt_fill(...);    //    LDS staging of the T x 256 activations
            __syncthreads();   // <- bar B
            ... 8 granules x T tokens ...
        }
    so the span between two consecutive barriers is exactly one stage of one
    k-block, independent of how the compiler laid the loop out (clang emits
    several back-edges into the same body, which makes "the smallest backward
    branch span" ambiguous - this does not).
    """
    pat = r"\bbar\.sync\b" if isa == "ptx" else r"\bs_barrier\b"
    return [i for i, s in enumerate(body) if re.search(pat, s)]


def report(path, needle, isa=None, T=2):
    text = read_text(path)
    lines = text.splitlines()
    if isa is None:
        isa = "gcn" if path.endswith(".s") or "dis" in path else "ptx"
    s, e = symbol_span(lines, needle, isa)
    body = lines[s:e + 1]

    bars = barrier_lines(body, isa)
    if len(bars) >= 2:
        ends = [b for tgt, a, b in loops_in(body, isa) if a <= bars[0]]
        loop_end = max(ends) if ends else len(body) - 1
        # clang rotates the loop: [bar][dot][bar][fill][back-edge].  Which of the
        # two barrier-separated spans is the fill is decided by the shared-memory
        # store, not by order.
        cand = [(bars[0], bars[1]), (bars[1], loop_end)]
        store_re = r"\bst\.shared" if isa == "ptx" else r"\bds_write"
        is_fill = [any(re.search(store_re, body[k]) for k in range(a, b + 1))
                   for a, b in cand]
        if is_fill[0] == is_fill[1]:          # fall back to "the smaller one"
            is_fill = [sum(count(body, a, b, isa)[0].values()) <
                       sum(count(body, cand[1 - n][0], cand[1 - n][1], isa)[0].values())
                       for n, (a, b) in enumerate(cand)]
        fill = cand[0] if is_fill[0] else cand[1]
        comp = cand[1] if is_fill[0] else cand[0]
        how = (f"barrier pair {bars[0]}/{bars[1]}, loop end {loop_end}; "
               f"fill identified by the LDS store")
    else:                                     # kernels without barriers
        loops = loops_in(body, isa)
        scored = [(count(body, a, b, isa)[0]["ALU"], a, b) for _, a, b in loops]
        scored.sort()
        comp = (scored[-1][1], scored[-1][2])
        fill = (0, 0)
        how = "backward-branch span (no barriers in this kernel)"

    c_fill, k_fill = count(body, *fill, isa)
    c_comp, k_comp = count(body, *comp, isa)
    tot = c_comp + c_fill
    nt = 8 * T

    def fmt(c):
        return " ".join(f"{k}={c[k]}" for k in ("ALU", "MEM", "SALU", "CTL", "OTHER") if c[k])

    print(f"\n== {path} :: {needle}")
    print(f"   T={T}  isa={isa}  lines {s}..{e} ({len(body)})  unit: {how}")
    print(f"   per k-block, dot part ({comp[0]}..{comp[1]}) : {fmt(c_comp)}  total={sum(c_comp.values())}")
    print(f"   per k-block, LDS fill                : {fmt(c_fill)}  total={sum(c_fill.values())}")
    print(f"   per k-block, everything              : {fmt(tot)}  total={sum(tot.values())}")
    print(f"   ALU per group-token (32 weights x 1 token):")
    print(f"        dot only {c_comp['ALU']/nt:7.2f}   with fill {tot['ALU']/nt:7.2f}"
          f"   ({c_comp['ALU']}/{nt})")
    print(f"   ALU per group (all {T} tokens together)  : "
          f"dot only {c_comp['ALU']/8:7.2f}   with fill {tot['ALU']/8:7.2f}")
    print(f"   dot part, top: " + " ".join(f"{k}x{v}" for k, v in k_comp.most_common(14)))
    if sum(c_fill.values()):
        print(f"   fill part, top: " + " ".join(f"{k}x{v}" for k, v in k_fill.most_common(8)))
    return c_comp, k_comp, c_fill, k_fill


if __name__ == "__main__":
    path = sys.argv[1]
    needle = sys.argv[2] if len(sys.argv) > 2 else ""
    isa = sys.argv[3] if len(sys.argv) > 3 else None
    T = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    report(path, needle, isa, T)
