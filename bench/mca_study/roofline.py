#!/usr/bin/env python3
"""Turn llvm-mca's per-iteration instruction counts into a roofline split.

llvm-mca for AMDGPU reports uOps/VALU/VMEM per *iteration* of a code region and
knows nothing about bytes or HBM.  This script closes that gap using a measured
streaming bandwidth: it answers "what fraction of the time is ALU vs memory".

Example (GEMV f16_r8, gfx1010 / RX 5700 XT):
  python roofline.py --valu 15 --uops 24 --bytes 512 --bw 381 --cu 40 --clock 1.9
"""
import argparse

p = argparse.ArgumentParser()
p.add_argument('--valu', type=float, required=True, help='VALU instructions per iteration (mca HWVALU pressure)')
p.add_argument('--uops', type=float, required=True, help='total uOps per iteration (mca Block RThroughput)')
p.add_argument('--bytes', type=float, required=True, help='HBM bytes moved per iteration')
p.add_argument('--bw', type=float, required=True, help='measured bandwidth, GB/s')
p.add_argument('--cu', type=int, default=40, help='CU count (RX 5700 XT = 40)')
p.add_argument('--clock', type=float, default=1.9, help='GPU clock, GHz (assumed)')
p.add_argument('--name', default='kernel')
a = p.parse_args()

valu_per_cycle = a.cu * 4              # 4 SIMD16 per CU on RDNA1, 1 VALU instr/cycle/SIMD
issue_per_cycle = a.cu * 4             # 1 instruction issued per SIMD per cycle
bw_per_cycle = a.bw * 1e9 / (a.cu * a.clock * 1e9)   # bytes/cycle/CU aggregated

alu_cycles = a.valu / valu_per_cycle * a.cu          # CU-cycles for the ALU work
mem_cycles = a.bytes / bw_per_cycle                  # CU-cycles for the bytes
issue_cycles = a.uops / issue_per_cycle * a.cu

print(f'{a.name}: {a.valu:.0f} VALU + {a.uops:.0f} uOps per iter, {a.bytes:.0f} B/iter, {a.bw:.0f} GB/s')
print(f'  ALU floor   : {alu_cycles:8.2f} CU-cycles/iter  ({alu_cycles / mem_cycles * 100:5.1f}% of memory time)')
print(f'  Issue floor : {issue_cycles:8.2f} CU-cycles/iter  ({issue_cycles / mem_cycles * 100:5.1f}%)')
print(f'  Memory      : {mem_cycles:8.2f} CU-cycles/iter  (100.0%)')
print(f'  => bound by : {"MEMORY" if mem_cycles > issue_cycles else "ALU/issue"}')
