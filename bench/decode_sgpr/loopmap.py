#!/usr/bin/env python3
"""Show the position of loads / waits / branches inside one kernel's hot loop.

usage: loopmap.py <file.s> <kernel-substring> [from] [to]
"""
import re
import sys

path, filt = sys.argv[1], sys.argv[2]
lines = open(path, encoding='utf-8', errors='replace').read().splitlines()
start = end = None
for i, l in enumerate(lines):
    m = re.match(r'^(_Z\S+):\s*;', l)
    if m and filt in m.group(1):
        start = i
    elif start is not None and re.match(r'^\.Lfunc_end', l):
        end = i
        break
end = end or len(lines) - 1
body = lines[start:end]
labels = {}
for i, l in enumerate(body):
    m = re.match(r'^(\.LBB\d+_\d+):', l.strip())
    if m:
        labels[m.group(1)] = i
loops = []
for i, l in enumerate(body):
    m = re.search(r'\bs_cbranch\S*\s+(\.LBB\d+_\d+)', l)
    if m and m.group(1) in labels and labels[m.group(1)] < i:
        loops.append((labels[m.group(1)], i))
a, b = sorted(set(loops))[0]
if len(sys.argv) > 3:
    a = int(sys.argv[3])
if len(sys.argv) > 4:
    b = int(sys.argv[4])
print('loop %d..%d' % (a, b))
for i in range(a, b + 1):
    s = body[i].split('//')[0].strip()
    if re.search(r'global_load|s_waitcnt|s_cbranch|global_store|scratch_', s):
        print('%5d  %s' % (i, s))
