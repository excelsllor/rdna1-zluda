#!/usr/bin/env python3
"""List the q4kt multi kernels in an AMDGCN .s listing: lines, key op counts."""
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

print(len(funcs), 'functions')
for n, a, b in funcs:
    if 'multi_kernel' not in n:
        continue
    body = lines[a:b]
    txt = ' '.join(body)
    gldx4 = len(re.findall(r'global_load_dwordx4', txt))
    gld = len(re.findall(r'global_load_dword\b', txt))
    ds = len(re.findall(r'\bds_(read|write)', txt))
    vfma = len(re.findall(r'v_fma_mix_f32', txt))
    vpadd = len(re.findall(r'v_pk_add_f16', txt))
    vandor = len(re.findall(r'v_and_or_b32', txt))
    br = len(re.findall(r's_cbranch', txt))
    labels = re.findall(r'^\.LBB\d+_\d+:', '\n'.join(lines[a:b]), re.M)
    print('%-100s L=%5d gldx4=%3d gld=%3d ds=%3d fma=%4d pkadd=%4d andor=%4d cbr=%2d labels=%d'
          % (n[:100], b - a, gldx4, gld, ds, vfma, vpadd, vandor, br, len(labels)))
