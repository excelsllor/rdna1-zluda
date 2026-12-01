#!/usr/bin/env python3
"""Print control-flow skeleton of one kernel: labels, branches, their spans."""
import re
import sys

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
print(name[:110], len(body), 'lines')

labels = {}
events = []
for i, l in enumerate(body):
    s = l.strip()
    m = re.match(r'^(\.LBB\d+_\d+):', s)
    if m:
        labels[m.group(1)] = i
        events.append((i, 'L', m.group(1)))
    m2 = re.search(r'\b(s_cbranch\S*|s_branch)\s+(\.LBB\d+_\d+)', s)
    if m2:
        events.append((i, 'B', m2.group(1) + ' -> ' + m2.group(2)))
for i, kind, txt in events:
    extra = ''
    if kind == 'B':
        tgt = txt.split('-> ')[1]
        if tgt in labels:
            extra = '  [backward, span=%d]' % (i - labels[tgt] + 1) if labels[tgt] < i else '  [forward]'
    print('%6d %s %-40s%s' % (i, kind, txt, extra))
