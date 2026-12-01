#!/usr/bin/env python3
"""Table of VGPR/SGPR/spill/waves for every q4kt kernel in a code object,
with the (T,R,MINW,CSTEP) template arguments decoded from the mangled name.
VGPR = exact count from the metadata, alloc = granulated value from the kernel
descriptor (what the occupancy model uses)."""
import json
import re
import subprocess
import sys

KDPARSE = r'D:\Ai_Progs\Zluda\bench\rga_study\kd_parse.py'
B = int(sys.argv[2]) if len(sys.argv) > 2 else 128
DSMEM = {2: 2*512 + 64, 4: 4*512 + 128, 8: 8*512 + 256, 16: 16*512 + 512}
out = subprocess.run([sys.executable, KDPARSE, sys.argv[1], '--block', str(B), '--json'],
                     capture_output=True, text=True, encoding='utf-8')
txt = out.stdout
d = json.loads(txt[txt.index('{'):])

rows = []
for k in d['kernels']:
    n = k['name']
    occ = k['occupancy'][str(B)]
    m = re.search(r'q4kt_multi_kernelILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)E(?:Li(\d+)E)?', n)
    old = re.search(r'mul_mat_vec_q4kt_kernelILi(\d+)E', n)
    T = 0
    if m:
        T, R, NW, MINW = (int(m.group(i) or 0) for i in (1, 2, 3, 4))
        CS = int(m.group(5)) if m.group(5) else 0
        label = 'multi T=%-2d R=%d MINW=%-2d CS=%s' % (T, R, MINW, CS or '-')
        dsm = DSMEM.get(T, 0)
        lds_blk = 65536 // dsm if dsm else 999
    elif old:
        label = 'legacy-mmv T=%s' % old.group(1)
        lds_blk = 999
    else:
        label = n[:44]
        lds_blk = 999
    rows.append((label, k['md_vgpr_count'], occ['vgpr_alloc'], k['md_sgpr_count'],
                 occ['sgpr_alloc'], k['md_private_segment_fixed_size'],
                 k['md_vgpr_spill_count'], occ['blocks_per_cu'],
                 min(occ['waves_per_simd'], occ['blocks_per_cu'] * 0 + occ['waves_per_simd']),
                 occ['limiter'], lds_blk))

print('%-34s %5s %5s %5s %5s %6s %5s %6s %7s %s' %
      ('kernel', 'VGPR', 'alloc', 'SGPR', 'sAlloc', 'priv', 'spill', 'blk/CU', 'waves', 'limiter'))
for r in sorted(rows):
    print('%-34s %5d %5d %5d %5d %6d %5d %6d %4s/20 %s' % r[:10])
