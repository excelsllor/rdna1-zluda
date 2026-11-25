#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""B1 step 1: parse tuned gfx1010 Tensile .dat files into seed CSVs + TensileLogic skeleton.
Reads:  D:\\Ai_Progs\\rocm-sdk\\bin\\rocblas\\library\\*gfx1010.dat  (msgpack)
Writes: <out>/seed_<Type>_<trans>.csv        (one row per [FreeA,FreeB,Bound] key, winner = min speed)
        <out>/solutions_<Type>_<trans>.csv   (all solutions: index, name, macroTile, threadTile, ...)
        <out>/tensile_logic_seed.yaml         (skeleton: problems grid + narrowed fork space, §18.2 step 2)
        <out>/report.txt                      (counts, ISA check, top macro-tiles, uncovered keys, §18.1 spot-check)
Usage:  py -3.11 b1\\parse_mac.py --lib <library-dir> --out <out-dir>
Requires: msgpack (stdlib otherwise). Run with system Python 3.11.
"""
import argparse
import csv
import msgpack
import os
import re
import sys
from collections import Counter

# Expected per-file solution counts from §18.1 (tuned 12).
EXPECTED = {
    ('SS', 'Ailk_Bjlk'): 502, ('SS', 'Ailk_Bljk'): 584,
    ('SS', 'Alik_Bjlk'): 268, ('SS', 'Alik_Bljk'): 559,
    ('HH', 'Ailk_Bjlk'): 148, ('HH', 'Ailk_Bljk'): 298,
    ('HH', 'Alik_Bjlk'): 164, ('HH', 'Alik_Bljk'): 207,
    ('HH_HPA', 'Ailk_Bjlk'): 294, ('HH_HPA', 'Ailk_Bljk'): 551,
    ('HH_HPA', 'Alik_Bjlk'): 76, ('HH_HPA', 'Alik_Bljk'): 464,
}

# §18.1 spot-check: (file-type, trans, key) -> expected set of solution indices.
SPOTCHECK = [
    ('SS', 'Ailk_Bljk', (4096, 4096, 4096), {1077937928, 1077938294}),
    ('HH_HPA', 'Ailk_Bljk', (4096, 4096, 4096), {1077937380, 1077937688}),
    ('SS', 'Ailk_Bljk', (1024, 4096, 4096), {1077938197}),
    ('SS', 'Ailk_Bljk', (2048, 4096, 4096), {1077937928}),
    ('SS', 'Ailk_Bljk', (4096, 1024, 4096), {1077937943}),
    ('HH_HPA', 'Ailk_Bljk', (1024, 4096, 4096), {1077937402}),
]

FNAME_RE = re.compile(
    r'TensileLibrary_(?:Type_)?(?P<type>SS|HH_HPA|HH|lazy)_.*?_(?P<trans>A\w+_B\w+)_.*?_gfx1010\.dat$'
    r'|TensileLibrary_lazy_gfx1010\.dat$'
)


def parse_fname(fn):
    m = re.match(r'TensileLibrary_Type_(SS|HH_HPA|HH)_Contraction_l_(A\w+_B\w+)_Cijk_Dijk_gfx1010\.dat$', fn)
    if m:
        return m.group(1), m.group(2)
    if fn == 'TensileLibrary_lazy_gfx1010.dat':
        return 'LAZY', 'mixed'
    return None, None


SM_FIELDS = ['macroTile', 'threadTile', 'workGroup', 'depthU', 'globalSplitU',
             'streamK', 'persistentKernel', 'workGroupMapping', 'staggerU']


def load_dat(path):
    with open(path, 'rb') as f:
        return msgpack.unpackb(f.read(), raw=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    files = sorted(fn for fn in os.listdir(args.lib) if fn.endswith('gfx1010.dat'))
    print(f'found {len(files)} gfx1010 .dat files')

    all_solutions = {}   # (type, trans, index) -> (name, sizeMapping)
    all_tables = {}      # (type, trans) -> {key: [(index, speed)]}
    per_file_counts = {}
    isa_violations = []
    name_violations = []
    top_tiles = Counter()

    for fn in files:
        dtype, trans = parse_fname(fn)
        if dtype is None:
            print(f'  SKIP (unparsed name): {fn}')
            continue
        lib = load_dat(os.path.join(args.lib, fn))
        if dtype == 'LAZY':
            # ProblemMap routing (no solutions/tables): record covered op names only.
            ops = []
            for row in lib['library']['rows']:
                inner = row.get('library', {})
                if isinstance(inner, dict) and inner.get('type') == 'ProblemMap':
                    ops.extend(sorted(inner.get('map', {}).keys()))
            print(f'  {fn}: LAZY ProblemMap, {len(ops)} ops (fallback routing, no solutions)')
            with open(os.path.join(args.out, 'lazy_ops.txt'), 'w') as f:
                f.write('\n'.join(ops) + '\n')
            continue
        sols = lib['solutions']
        per_file_counts[(dtype, trans)] = len(sols)
        for s in sols:
            name = s['name']
            if 'ISA1010' not in name:
                isa_violations.append((fn, name))
            if re.search(r'MFMA|WMMA|MI\d|v_dot', name):
                name_violations.append((fn, name))
            sm = s.get('sizeMapping', {})
            mt = tuple(sm.get('macroTile', []))
            top_tiles[(dtype, mt)] += 1
            key = (dtype, trans, s['index'])
            all_solutions[key] = (name, sm)
        rows = lib['library']['rows']
        tbl = {}
        for row in rows:
            for e in row['library']['table']:
                k = tuple(e['key'])
                tbl.setdefault(k, []).append((e['index'], e.get('speed')))
        all_tables[(dtype, trans)] = tbl
        print(f'  {fn}: {len(sols)} solutions, {len(tbl)} keys')

    # ---- validation vs §18.1 ----
    ok = True
    total_tuned = 0
    for (dtype, trans), exp in sorted(EXPECTED.items()):
        got = per_file_counts.get((dtype, trans))
        total_tuned += got or 0
        mark = 'OK' if got == exp else 'MISMATCH'
        if got != exp:
            ok = False
        print(f'  [{mark}] {dtype}/{trans}: got {got}, expected {exp}')
    print(f'total tuned solutions: {total_tuned} (expected 4115)')
    if total_tuned != 4115:
        ok = False
    print(f'ISA violations (no 1010 in name): {len(isa_violations)}')
    print(f'Matrix-instr name violations: {len(name_violations)}')
    if isa_violations or name_violations:
        ok = False

    # ---- write solutions CSVs ----
    for (dtype, trans), n in sorted(per_file_counts.items()):
        with open(os.path.join(args.out, f'solutions_{dtype}_{trans}.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['index', 'name'] + SM_FIELDS)
            for (d, t, idx), (name, sm) in sorted(all_solutions.items()):
                if (d, t) != (dtype, trans):
                    continue
                w.writerow([idx, name] + [str(sm.get(k, '')) for k in SM_FIELDS])

    # ---- write seed CSVs (winner = min speed per key) ----
    for (dtype, trans), tbl in sorted(all_tables.items()):
        with open(os.path.join(args.out, f'seed_{dtype}_{trans}.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['FreeA', 'FreeB', 'Bound', 'n_candidates', 'winner_index',
                        'winner_speed', 'winner_name', 'winner_macroTile',
                        'all_indices'])
            for key in sorted(tbl.keys()):
                cands = tbl[key]
                win_idx, win_spd = min(cands, key=lambda c: (c[1] if c[1] is not None else 1e18))
                name, sm = all_solutions.get((dtype, trans, win_idx), ('<UNKNOWN>', {}))
                w.writerow([key[0], key[1], key[2], len(cands), win_idx, win_spd,
                            name, str(sm.get('macroTile', '')),
                            ';'.join(str(i) for i, _ in cands)])

    # ---- spot-check §18.1 ----
    print('spot-check vs §18.1:')
    for dtype, trans, key, exp_set in SPOTCHECK:
        tbl = all_tables.get((dtype, trans), {})
        got = {i for i, _ in tbl.get(key, [])}
        mark = 'OK' if exp_set <= got else 'MISMATCH'
        if exp_set > got:
            ok = False
        print(f'  [{mark}] {dtype}/{trans} {list(key)}: table={sorted(got)} expected⊆{sorted(exp_set)}')

    # ---- uncovered keys (candidates for fresh tuning) ----
    uncovered_m64 = sorted({(d, t, k) for (d, t), tbl in all_tables.items()
                            for k in tbl if k[0] <= 64})
    print(f'keys with M<=64 (GEMV/skinny zone, B2): {len(uncovered_m64)} distinct table keys total; '
          f'sample: {uncovered_m64[:5]}')

    with open(os.path.join(args.out, 'report.txt'), 'w', encoding='utf-8') as f:
        f.write('B1 parse_mac report\n')
        f.write(f'files: {len(files)}\n')
        f.write(f'total tuned solutions: {total_tuned} (expected 4115) -> {"OK" if total_tuned == 4115 else "MISMATCH"}\n')
        f.write(f'ISA violations: {len(isa_violations)}\n')
        f.write(f'Matrix-instr violations: {len(name_violations)}\n')
        f.write('per-file counts:\n')
        for k in sorted(per_file_counts):
            exp = EXPECTED.get(k, '?')
            f.write(f'  {k}: {per_file_counts[k]} (expected {exp})\n')
        f.write('top-10 (type, macroTile):\n')
        for (d, mt), c in top_tiles.most_common(10):
            f.write(f'  {d} {list(mt)}: {c}\n')
        f.write('table key counts per (type, trans):\n')
        for k in sorted(all_tables):
            f.write(f'  {k}: {len(all_tables[k])} keys\n')

    # ---- TensileLogic skeleton ----
    llm_M = [512, 1024, 2048, 4096]
    llm_N = [1024, 2048, 4096, 8192, 11008]
    llm_K = [1024, 2048, 4096, 8192, 16384]
    y = []
    y.append('# TensileLogic SKELETON (B1 step 1) — problems grid + narrowed fork space from §18.2.')
    y.append('# MinimumRequiredVersion: FILL from rocBLAS 7.1.1 submodule commit (step 3).')
    y.append('# ProblemType details (DataType per SS/HH/HH_HPA, TransA/B per file): FILL at merge (step 4).')
    y.append('GlobalParameters:')
    y.append('  MinimumRequiredVersion: TBD-step3  # e.g. Tensile tag matching rocBLAS 7.1.1')
    y.append('  WavefrontSize: 32')
    y.append('  MatrixInstruction: False')
    y.append('  ISA: [1010]')
    y.append('  KernelLanguage: Assembly')
    y.append('BenchmarkProblems:')
    for m in llm_M:
        for n in llm_N:
            for k in llm_K:
                y.append(f'  - {m}x{n}x{k}  # LLM-prefill grid')
    for m in [1, 2, 4, 8, 16, 32]:
        y.append(f'  - {m}x4096x4096  # GEMV/skinny (B2 seed)')
    y.append('  - 4096x11008x4096  # GEMV wide-N')
    for mn in [64, 128, 256, 512]:
        for k in [1152, 2304, 4608, 9216]:
            y.append(f'  - {mn}x{mn}x{k}  # SD-UNet conv-as-GEMM (D4 seed)')
    for s in [1024, 2048, 4096]:
        y.append(f'  - {s}x{s}x{s}  # square regression anchor (§0b)')
    y.append('ForkParameters:')
    y.append('  MacroTile: [[64,64,8],[128,64,8],[128,128,8],[256,64,8],[128,128,16],[128,256,16]]')
    y.append('  DepthU: [8, 16, 32]')
    y.append('  GlobalReadVectorWidthA: [4]        # SS fixed; HH tries [4, 8] at fork')
    y.append('  GlobalReadVectorWidthB: [4]        # SS fixed; HH tries [4, 8] at fork')
    y.append('  GlobalSplitU: [1, 4]')
    y.append('  StreamK: [0, 1]')
    y.append('  PersistentKernel: [0, 1]')
    y.append('  WorkGroupMapping: [1, 4, 8]')
    y.append('  StaggerU: [0, 32]')
    y.append('  PrefetchGlobalRead: [1]')
    y.append('  PrefetchLocalRead: [1]')
    y.append('BenchmarkFinalParameters:')
    y.append('  - SplitGSU: [0, 1]')
    with open(os.path.join(args.out, 'tensile_logic_seed.yaml'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(y) + '\n')

    print(f'wrote seed CSVs + solutions CSVs + yaml skeleton to {args.out}')
    print('RESULT:', 'ALL-OK' if ok else 'HAS-MISMATCHES')
    sys.exit(0 if ok else 2)


if __name__ == '__main__':
    main()
