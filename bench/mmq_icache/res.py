#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""res.py -- pull the per-kernel resource lines out of a gfx1010 `clang -S` dump.

The .s already carries the full amdgpu metadata (vgpr_count, sgpr_count,
vgpr_spill_count, private_segment_fixed_size), so no object/link step is needed
to check occupancy: exactly the fields kd_parse.py reads back from the hsaco.
"""
import re
import sys

FUNC = re.compile(r"^(_Z\S+):")
NAME = re.compile(r"^\s+\.name:\s+(\S+)")
FIELD = re.compile(r"^\s+\.(vgpr_count|sgpr_count|vgpr_spill_count|sgpr_spill_count|"
                   r"private_segment_fixed_size|group_segment_fixed_size):\s+(\d+)")


def demangle(n):
    for k in ("q4kt",):
        if k in n:
            args = re.findall(r"Li(\d+)E", n)
            return k + ("<" + ",".join(args) + ">" if args else "")
    return n[:60]


def main(path):
    lines = open(path, encoding="utf-8", errors="replace").read().split("\n")
    cur = None
    rows = []
    for ln in lines:
        m = NAME.match(ln)
        if m:
            cur = {"name": demangle(m.group(1)), "mangled": m.group(1)}
            rows.append(cur)
            continue
        m = FIELD.match(ln)
        if m and cur is not None:
            cur[m.group(1)] = int(m.group(2))
    print("%-28s %4s %4s %6s %6s %6s %6s" % ("kernel", "VGPR", "SGPR", "spill", "sspill", "priv_B", "LDS_B"))
    for r in rows:
        lds = {"Li16ELi128E": 16*128*2+16*4, "Li16ELi256E": 16*256*2+16*8,
               "Li8ELi128E": 8*128*2+8*4, "Li8ELi256E": 8*256*2+8*8}
        L = 0
        for pre, v in lds.items():
            if pre in r["mangled"]:
                L = v
        print("%-28s %4d %4d %6d %6d %6d %6d" % (
            r["name"], r.get("vgpr_count", -1), r.get("sgpr_count", -1),
            r.get("vgpr_spill_count", -1), r.get("sgpr_spill_count", -1),
            r.get("private_segment_fixed_size", -1), L))


if __name__ == "__main__":
    main(sys.argv[1])
