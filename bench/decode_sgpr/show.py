#!/usr/bin/env python3
"""Print a slice of one kernel from a .s listing (relative to the kernel label).

usage: show.py <file.s> <kernel-substring> <from> <to> [--rel|--abs]
"""
import re
import sys

path, filt, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
lines = open(path, encoding='utf-8', errors='replace').read().splitlines()
start = None
for i, l in enumerate(lines):
    m = re.match(r'^(_Z\S+):\s*;', l)
    if m and filt in m.group(1):
        start = i
        break
for i in range(start + a, start + b + 1):
    print('%5d %s' % (i - start, lines[i]))
