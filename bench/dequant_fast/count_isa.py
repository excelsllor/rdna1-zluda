#!/usr/bin/env python3
"""Count gfx1010 instructions per thread inside each dequantise kernel in a .s dump
produced by `hipcc --offload-arch=gfx1010 -O3 --offload-device-only -S`.

Counting rule: every line between the kernel label and `s_endpgm` (inclusive) whose first
token is an instruction mnemonic (v_*, s_*, global_*, ds_*, buffer_*, flat_*, s_endpgm,
s_waitcnt, s_clause, ...).  `s_clause`/`s_waitcnt`/`s_endpgm` are kept because they occupy
issue slots; branches are reported separately.
"""
import re, sys

INST = re.compile(r"^\s+((?:v|s|global|ds|buffer|flat|tbuffer|scratch|exp)_[a-z0-9_]+)")
LABEL = re.compile(r"^_Z[0-9]+([A-Za-z0-9_]+)")
MEM = re.compile(r"^\s+(global|flat|ds|buffer|scratch)_")
BR = re.compile(r"^\s+(s_branch|s_cbranch|s_and_saveexec|s_andn2_saveexec|s_or_b32\s+exec)")

def main(path):
    rows = []
    cur = None; c = None
    for line in open(path, errors="replace"):
        m = LABEL.match(line)
        if m:
            cur = m.group(1); c = {"n":0,"mem":0,"alu":0,"br":0}; continue
        if cur is None: continue
        if INST.match(line):
            c["n"] += 1
            if MEM.match(line): c["mem"] += 1
            elif BR.match(line): c["br"] += 1
            else: c["alu"] += 1
        if re.match(r"^\s+s_endpgm", line):
            rows.append((cur, c)); cur = None
    print(f"# {path}")
    print("| kernel | thr/sb | insn/thread | insn/sb | insn/32w | mem | alu | br |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, c in rows:
        thr = 32 if ("q4_K" in name and "q5" not in name) else 64
        print(f"| {name} | {thr} | {c['n']} | {c['n']*thr} | {c['n']*thr/8:.0f} | {c['mem']} | {c['alu']} | {c['br']} |")

for p in sys.argv[1:]:
    main(p)
