#!/usr/bin/env python3
"""Print raw lines of one kernel's listing between two body offsets."""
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
for i in range(start + a, min(start + b, len(lines))):
    print('%6d %s' % (i - start, lines[i].rstrip()[:150]))
