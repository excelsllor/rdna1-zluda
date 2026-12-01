#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""scan_zluda_dumps.py - do ZLUDA-translated modules contain v_fma_mix_f32, and
is the fp16->fp32 widening gone (fused) or still there (v_cvt_f32_f16)?

Read-only scan over an existing ZLUDA_DUMP_DIR output tree; no GPU involved.

  python scan_zluda_dumps.py D:\\Ai_Progs\\Zluda\\.rocmlibs\\dumpwgp
"""
import glob
import os
import re
import sys

LABEL = re.compile(r"^([A-Za-z_.$][\w.$]*):\s*$")


def scan(path):
    stats = {}
    cur = "<prologue>"
    for line in open(path, encoding="utf-8", errors="replace"):
        m = LABEL.match(line.rstrip("\n"))
        if m:
            cur = m.group(1)
            stats.setdefault(cur, [0, 0, 0])
            continue
        s = stats.setdefault(cur, [0, 0, 0])
        if "v_fma_mix_f32" in line:
            s[0] += 1
        if "v_cvt_f32_f16" in line:
            s[1] += 1
        if "v_pk_fma_f16" in line:
            s[2] += 1
    return stats


def main():
    root = sys.argv[1]
    total = [0, 0, 0]
    for path in sorted(glob.glob(os.path.join(root, "*_asm"))):
        st = scan(path)
        rows = {k: v for k, v in st.items() if any(v)}
        if not rows:
            continue
        print("==", os.path.basename(path))
        for k, v in sorted(rows.items(), key=lambda kv: -kv[1][0])[:10]:
            print(f"   {k:<44} fma_mix={v[0]:5d}  cvt_f32_f16={v[1]:5d}  pk_fma_f16={v[2]}")
            for i in range(3):
                total[i] += v[i]
    print(f"\nTOTAL over all dumped modules: v_fma_mix_f32={total[0]}  "
          f"v_cvt_f32_f16={total[1]}  v_pk_fma_f16={total[2]}")


if __name__ == "__main__":
    main()
