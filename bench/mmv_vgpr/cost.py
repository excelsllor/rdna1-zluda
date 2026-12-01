#!/usr/bin/env python3
"""Per-k-block cost model of the q4kt kernels in a listing.

The k-block body of the compute part is the innermost loop that contains the
v_fma_mix_f32 dot products.  A rolled chunk loop therefore costs
4 x (that loop body) + loop overhead, while an unrolled one is a single span.
We report, for each kernel:
  * inner loop span (instructions) and its FMA / LDS / waitcnt counts
  * total instructions of the compute region = 4 x span  (per k-block)
  * scratch (spill) traffic inside the compute region
  * instructions per (32 weights x token) with T from the symbol name
"""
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

OP = re.compile(r'^(@!?vcc\w*\s+)?(?:@s\[?\d+\]?\s+)?([a-z0-9_]+)')


def insns(a, b):
    out = []
    for l in lines[a:b + 1]:
        s = l.split('//')[0].strip()
        m = OP.match(s)
        if m and not s.startswith(('.', ';')):
            out.append((m.group(2), s))
    return out


print('%-34s %6s %6s %6s %6s %6s %6s %8s' %
      ('kernel', 'inner', 'FMA', 'LDS', 'wait', 'spill', 'per-kb', 'i/(32w.t)'))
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
    if not loops:
        continue
    # innermost loop with the dot products = smallest span containing v_fma_mix_f32
    cand = []
    for x, y in loops:
        ii = insns(x, y)
        f = sum(1 for o, _ in ii if o == 'v_fma_mix_f32')
        if f:
            cand.append((y - x, x, y, ii, f))
    if not cand:
        continue
    span, x, y, ii, f = min(cand, key=lambda t: t[0])
    big = max(cand, key=lambda t: t[0])
    lds = sum(1 for o, _ in ii if o.startswith('ds_read'))
    wait = sum(1 for o, _ in ii if o.startswith('s_waitcnt'))
    spill = sum(1 for o, _ in ii if o.startswith(('buffer_store', 'buffer_load',
                                                 'scratch_store', 'scratch_load')))
    m = re.search(r'ILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)E', n)
    T = int(m.group(1)) if m else 0
    per_kb = 4 * len(ii)
    CSTEP = int(m.group(5)) if (m and m.group(5)) else 4
    if CSTEP == 4:
        per_kb = len(big[3])
    print('%-34s %6d %6d %6d %6d %6d %6d %8.2f' %
          (n[15:49], len(ii), f, lds, wait, spill, per_kb,
           per_kb / (8.0 * max(T, 1))))
