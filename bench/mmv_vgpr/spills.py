#!/usr/bin/env python3
"""Report spills/scratch traffic per kernel with the listing line numbers, and
whether they fall inside the innermost FMA loop."""
import re
import sys

path = sys.argv[1]
lines = open(path, encoding='utf-8', errors='replace').read().splitlines()
funcs = []
cur = None
for i, l in enumerate(lines):
    m = re.match(r'^(_Z\S+):\s*;', l)
    if m:
        if cur:
            funcs.append((cur[0], cur[1], i))
        cur = (m.group(1), i)
if cur:
    funcs.append((cur[0], cur[1], len(lines) - 1))

for n, a, b in funcs:
    if 'q4kt_kernel' not in n and 'q4kt_multi_kernel' not in n:
        continue
    body = lines[a:b]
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
    hot = None
    if loops:
        cand = [t for t in loops if any('v_fma_mix_f32' in x for x in body[t[0]:t[1] + 1])]
        if cand:
            hot = min(cand, key=lambda t: t[1] - t[0])
    nsp = [i for i, l in enumerate(body)
           if re.search(r'\b(buffer_store|buffer_load|scratch_store|scratch_load)\w*', l)]
    inside = sum(1 for i in nsp if hot and hot[0] <= i <= hot[1])
    print('%-70s scratch_ops=%3d  in_hot_loop=%3d  hot=%s' %
          (n[15:80], len(nsp), inside, hot))
    for i in nsp[:8]:
        print('      %6d %s' % (i, body[i].strip()[:110]))
