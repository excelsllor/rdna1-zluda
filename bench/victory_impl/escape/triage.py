#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Triage a ZLUDA_DUMP_DIR: which compiled modules look risky, and a stable key
for each of them.

Why: a translation layer fails per *program*, not per process; the useful escape
hatch is therefore "this module is known bad -> refuse this one operation with a
readable message".  This tool builds the list.  Idea by motif of VIctory
(GPL-3.0) `VICTORY_*_SKIP` hash lists; algorithm rewritten, no code taken.

What it reads (all produced by ZLUDA_DUMP_DIR, see zluda/src/impl/module.rs):
  zluda_<id>_linked.ll   IR before optimisation  -> module identity + size
  zluda_<id>_opt.ll      IR after optimisation
  zluda_<id>_asm         final gfx1010 assembly  -> the instruction census
  zluda_<id>_o           object

Key: sha256 of `_opt.ll`.  It is stable for a given (PTX, compiler) pair and is
what a skip list should carry; a production gate would rather hash the incoming
PTX, which is available before translation (see docs in README).

Risk score: cross-lane and EXEC-mask traffic is where a PTX->AMDGCN translator
can be silently wrong (our own A3 was exactly that class: DPP/permlane/readlane
under a wave size the guest did not expect), so those weigh most.

  python triage.py [--dir DIR] [--json out.json] [--skip-list out.txt]
"""
import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

RISK = [
    # (name, regex, weight per instruction, cap)
    ("cross_lane", r"\b(ds_bpermute|ds_permute|ds_swizzle|v_permlane|v_readlane|v_writelane|v_readfirstlane|v_mbcnt)\b", 3.0, 60),
    ("dpp", r"\bv_[a-z0-9_]+_dpp\b", 1.0, 30),
    ("exec_mask", r"\b(s_and_saveexec|s_or_b32\s+exec|s_mov_b64\s+exec|s_cbranch_execz|s_cbranch_execnz)\b", 1.0, 20),
    ("lds", r"\bds_(read|write)", 0.25, 20),
    ("atomics", r"\b(global_atomic|buffer_atomic|ds_add|ds_sub|ds_inc|ds_dec)\b", 2.0, 20),
    ("spill", r"\bscratch_(load|store)", 2.0, 12),
    ("trap", r"\b(s_trap|llvm\.trap|__builtin_trap)\b", 5.0, 20),
]
INSTR = re.compile(r"^\s+([a-z][a-z0-9_.]*)\b")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def census(asm_path):
    counts = Counter()
    total = 0
    if not asm_path or not asm_path.exists():
        return total, counts
    for line in asm_path.read_text(errors="replace").splitlines():
        m = INSTR.match(line)
        if m:
            total += 1
        for name, rx, _w, _cap in RISK:
            if re.search(rx, line):
                counts[name] += 1
    return total, counts


def score(counts):
    s = 0.0
    detail = []
    for name, _rx, w, cap in RISK:
        n = counts.get(name, 0)
        if n:
            v = min(n * w, cap)
            s += v
            detail.append(f"{name}={n}({v:.0f})")
    return s, detail


def modules(directory):
    by_id = {}
    for p in sorted(directory.iterdir()):
        m = re.match(r"zluda_(\d+)_(.+)$", p.name)
        if not m:
            continue
        by_id.setdefault(m.group(1), {})[m.group(2)] = p
    return by_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.environ.get("ZLUDA_DUMP_DIR"))
    ap.add_argument("--json")
    ap.add_argument("--skip-list", help="write the hashes of HIGH modules to this file")
    ap.add_argument("--high", type=float, default=12.0, help="risk score that marks a module HIGH")
    args = ap.parse_args()
    if not args.dir or not Path(args.dir).is_dir():
        print("no dump directory (--dir or ZLUDA_DUMP_DIR)", file=sys.stderr)
        return 1
    d = Path(args.dir)
    rows = []
    for mid, files in modules(d).items():
        opt = files.get("opt.ll")
        key = sha256_file(opt) if opt else ""
        total, counts = census(files.get("asm"))
        s, detail = score(counts)
        lvl = "HIGH" if s >= args.high else ("MED" if s >= args.high / 3 else "LOW")
        rows.append(dict(id=mid, key=f"sha256:{key}", instrs=total,
                         bytes=(opt.stat().st_size if opt else 0),
                         score=round(s, 1), level=lvl, detail=",".join(detail)))
    rows.sort(key=lambda r: -r["score"])
    print(f"dump: {d}   modules: {len(rows)}")
    print(f"{'id':<6}{'score':>7}{'level':>6}{'instrs':>8}{'bytes':>9}  risk factors")
    print("-" * 96)
    for r in rows:
        print(f"{r['id']:<6}{r['score']:>7.1f}{r['level']:>6}{r['instrs']:>8}{r['bytes']:>9}  {r['detail']}")
        print(f"       {r['key']}")
    print("-" * 96)
    high = [r for r in rows if r["level"] == "HIGH"]
    print(f"HIGH: {len(high)} / {len(rows)}")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1), encoding="utf-8")
        print(f"wrote {args.json}")
    if args.skip_list:
        Path(args.skip_list).write_text(
            "# modules refused by the operation-level gate; key = sha256 of zluda_<id>_opt.ll\n"
            + "".join(r["key"] + "\n" for r in high), encoding="utf-8")
        print(f"wrote {args.skip_list} ({len(high)} entries)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
