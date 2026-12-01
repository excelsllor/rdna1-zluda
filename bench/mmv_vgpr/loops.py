#!/usr/bin/env python3
"""Loop structure + per-span opcode histogram for one kernel in an AMDGCN .s."""
import re
import sys
from collections import Counter

path, filt = sys.argv[1], sys.argv[2]
lines = open(path, encoding='utf-8', errors='replace').read().splitlines()
start = end = None
for i, l in enumerate(lines):
    m = re.match(r'^(_Z\S+):\s*;', l)
    if m and filt in m.group(1):
        start, name = i, m.group(1)
    elif start is not None and re.match(r'^\.Lfunc_end', l):
        end = i
        break
end = end or len(lines) - 1
body = lines[start:end]
print(name[:100], len(body), 'lines')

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
loops.sort()
print('loops (start,end,len):', [(a, b, b - a + 1) for a, b in loops])


def hist(a, b):
    c = Counter()
    for l in body[a:b + 1]:
        s = l.split('//')[0].strip()
        m = re.match(r'^(@!?vcc\w*\s+)?(?:@s\[?\d+\]?\s+)?([a-z0-9_]+)', s)
        if m:
            c[m.group(2)] += 1
    return c


a, b = max(loops, key=lambda t: t[1] - t[0]) if loops else (0, len(body) - 1)
h = hist(a, b)
tot = sum(h.values())
print('\nhot loop %d..%d: %d instructions' % (a, b, tot))
for k, v in h.most_common(30):
    print('  %-28s %5d' % (k, v))
# per-32-weight-group cost: k-block = 8 groups, T tokens
print('\nper (32 weights x token): %.2f    (T tokens per k-block assumed by caller)'
      % (tot / (8.0 * 8)))
