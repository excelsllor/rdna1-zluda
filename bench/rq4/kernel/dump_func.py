#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dump_func.py - print one device function from the gfx1010 .s dump.
usage: python dump_func.py rq4_mmvq_gfx1010.s <substr> [nlines]
"""
import re
import sys

path, sub = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 200
src = open(path, encoding="utf-8", errors="replace").read().splitlines()
start = None
for i, l in enumerate(src):
    m = re.match(r"^(_Z\S+):\s*;", l)
    if m and sub in m.group(1):
        start = i
        break
if start is None:
    sys.exit("not found")
for l in src[start:start + n]:
    print(l)
