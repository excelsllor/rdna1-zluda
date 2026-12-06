#!/usr/bin/env python3
"""Per-kernel VGPR/SGPR/priv/LDS/group-segment from a gfx1010 .s listing.

Reads the .amdhsa_kernel metadata block that follows each kernel label, so the
mapping to the mangled name is exact (kd_parse may reorder).
"""
import re
import sys

path = sys.argv[1]
lines = open(path, encoding='utf-8', errors='replace').read().splitlines()
cur = None
out = []
for i, l in enumerate(lines):
    m = re.match(r'^(_Z\S+):\s*;', l)
    if m:
        cur = m.group(1)
        out.append({'name': cur})
    m = re.match(r'^\s*\.amdhsa_(next_free_vgpr|next_free_sgpr|private_segment_fixed_size|group_segment_fixed_size|kernarg_size)\s+(\d+)', l)
    if m and out:
        out[-1][m.group(1)] = int(m.group(2))
    m = re.match(r'^\s*\.amdhsa_wavefront_size32\s+(\d+)', l)
    if m and out:
        out[-1]['wave32'] = int(m.group(1))

print('%-72s %4s %4s %6s %5s %6s %5s' % ('kernel', 'VGPR', 'SGPR', 'priv', 'wave32', 'waves', 'lim'))
for k in out:
    if 'next_free_vgpr' not in k:
        continue
    vg = k['next_free_vgpr']
    sg = k['next_free_sgpr']
    vg_alloc = ((vg + 7) // 8) * 8
    wv = 32768 // (32 * vg_alloc) if vg_alloc else 20
    ws = 800 // sg if sg else 20
    w = min(wv, ws, 20)
    lim = 'VGPR' if wv < ws else 'SGPR'
    print('%-72s %4d %4d %6d %5d %3d/20 %5s' % (k['name'][:72], vg, sg,
          k.get('private_segment_fixed_size', 0), k.get('wave32', 1), w, lim))
