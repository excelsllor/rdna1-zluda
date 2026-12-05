#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""lds.py -- LDS-read / s_waitcnt structure of a gfx1010 `-S` dump of mmq-q4kt.cu.

body.py gives the loop-model counts (instructions per 32 weights x token).  This
one answers the question the token step is about: *how many of the 128-bit LDS
reads are issued while another one is still in flight*, and *which lgkmcnt
levels the waits use*.

    python lds.py <asm.s> [--func SUBSTR] [--tokens N]

For every kernel instance it prints, over the whole function text (the k-block
body is fully unrolled in tokens, so static == dynamic for the mix):

  reads        ds_read_b128 in the function
  back2back    reads that are immediately followed (next instruction line) by
               another ds_read_b128 -> the read is issued with one in flight
  run>1        longest run of consecutive reads
  waits        s_waitcnt instructions, and the lgkmcnt level distribution
  wait0        waits that drain *everything* (lgkmcnt(0)) -- each of those is a
               full LDS-latency stall

It also prints the same numbers per 32 weights x token.  The k-block body has
the `p` and `hh` loops *rolled* (2 trips each), so one static k-block body is
executed 4 times; the per-32-MAC column therefore multiplies the static count by
4 and divides by 8*M_TILE (one k-block = 8 groups of 32 weights per token), the
same divisor body.py uses.  The dynamic read count (4.00/32 MAC) is reproduced
exactly by that model, which is the check that the multiplier is right.
"""
import re
import sys

FUNC = re.compile(r"^(_ZL\S+|_Z\S+):")
INSTR = re.compile(r"^([a-z][a-z0-9_]*)\b")
WAIT = re.compile(r"s_waitcnt\s+lgkmcnt\((\d+)\)")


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
        funcs[cur].append(line.split(";")[0].strip())
    return funcs


def analyse(name, body, tokens):
    # opcode stream of real instructions only
    ops = []
    for s in body:
        if not s or s.startswith(".") or s.endswith(":"):
            continue
        m = INSTR.match(s)
        if m:
            ops.append((m.group(1), s))
    reads = sum(1 for op, _ in ops if op == "ds_read_b128")
    b2b = 0
    run = 1
    best = 0
    cur = 0
    for i, (op, _) in enumerate(ops):
        if op == "ds_read_b128":
            cur += 1
            best = max(best, cur)
            if i + 1 < len(ops) and ops[i + 1][0] == "ds_read_b128":
                b2b += 1
        else:
            cur = 0
    waits = 0
    lvl = {}
    for op, s in ops:
        if op == "s_waitcnt":
            waits += 1
            m = WAIT.search(s)
            if m:
                lvl[int(m.group(1))] = lvl.get(int(m.group(1)), 0) + 1
            else:
                lvl["other"] = lvl.get("other", 0) + 1
    k = 8.0 * tokens / 4.0      # static body executes 4x (p and hh loops rolled)
    print("  %-34s reads %3d (%.2f/32MAC)  back2back %3d (%5.1f%%)  run %d  "
          "waits %3d (%.2f/32MAC)  lgkmcnt %s"
          % (name, reads, reads / k, b2b, 100.0 * b2b / max(reads, 1), best,
             waits, waits / k,
             " ".join("%s:%d(%.2f)" % (a, b, b / k) for a, b in sorted(lvl.items(), key=lambda t: str(t[0])))))
    return reads, b2b, waits


def main(argv):
    path = argv[1]
    filt = ""
    tokens = None
    i = 2
    while i < len(argv):
        if argv[i] == "--func":
            filt = argv[i + 1]; i += 2
        elif argv[i] == "--tokens":
            tokens = int(argv[i + 1]); i += 2
        else:
            i += 1
    funcs = parse(path)
    for name, body in funcs.items():
        if "q4kt_kernel" not in name:
            continue
        if filt and filt not in name:
            continue
        args = [int(x) for x in re.findall(r"Li(\d+)E", name)]
        label = "q4kt<" + ",".join(str(a) for a in args) + ">"
        mt = args[1] if len(args) > 1 else 16
        analyse(label, body, tokens or mt)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
