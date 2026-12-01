#!/usr/bin/env python3
"""Per-loop-span instruction histogram for one kernel (all backward-branch spans)."""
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
OP = re.compile(r'^(@!?vcc\w*\s+)?(?:@s\[?\d+\]?\s+)?([a-z0-9_]+)')


def insns(a, b):
    out = []
    for l in body[a:b + 1]:
        s = l.split('//')[0].strip()
        m = OP.match(s)
        if m and not s.startswith(('.', ';')):
            out.append(m.group(2))
    return out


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
print(name[:100], len(body), 'lines;', len(loops), 'backward spans')
want_hist = '--hist' in sys.argv
for a, b in sorted(set(loops)):
    ii = insns(a, b)
    c = Counter(ii)
    print('  %5d..%-5d  %5d instr  fma=%4d lds=%3d wait=%3d  spill=%2d'
          % (a, b, len(ii), c['v_fma_mix_f32'],
             sum(v for k, v in c.items() if k.startswith('ds_read')),
             c['s_waitcnt'],
             sum(v for k, v in c.items() if k.startswith(('buffer_', 'scratch_')))))
    if want_hist and c['v_fma_mix_f32'] >= 500 and (b - a) < 2500:
        print('      top:', ' '.join('%s x%d' % (k, v) for k, v in c.most_common(22)))
