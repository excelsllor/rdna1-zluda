#!/usr/bin/env python3
"""Install the BF16 lazy-map patch into the PRODUCTION rocBLAS library.

What it does (reverse is printed at the end):
  1. backups: the lazy .dat and a manifest of pre-existing files;
  2. copies the 4 generated BB_HPA libraries (dat+co) next to the others;
  3. adds the missing BF16 branch to TensileLibrary_lazy_gfx1010.dat.

Everything is idempotent: running twice will not duplicate branches.
"""
import msgpack, json, os, shutil, sys, datetime

LIB = 'D:/Ai_Progs/rocm-sdk/bin/rocblas/library'
GEN = 'D:/Ai_Progs/TensileLab/b2_bf16_full_showdown/1_BenchmarkProblems'
LAZY = 'TensileLibrary_lazy_gfx1010.dat'
BACKUP = 'D:/Ai_Progs/rocm-sdk/bin/rocblas/library.pre-bf16'
OPDIR = {'Ailk_Bjlk': 'Cijk_Ailk_Bjlk_BBS_BH_00', 'Ailk_Bljk': 'Cijk_Ailk_Bljk_BBS_BH_00',
         'Alik_Bjlk': 'Cijk_Alik_Bjlk_BBS_BH_00', 'Alik_Bljk': 'Cijk_Alik_Bljk_BBS_BH_00'}
OPS = list(OPDIR)

stamp = datetime.datetime.now().strftime('%Y-%m-%dT%H:%M:%S')

# --- 1. backup -------------------------------------------------------------
if not os.path.isdir(BACKUP):
    os.makedirs(BACKUP)
    shutil.copy(os.path.join(LIB, LAZY), os.path.join(BACKUP, LAZY))
    with open(os.path.join(BACKUP, 'MANIFEST.txt'), 'w', encoding='utf-8') as f:
        f.write(f'pre-bf16 snapshot {stamp}\n')
        f.write('rollback: restore %s from this dir, delete the 8 *BB_HPA_*_gfx1010.{dat,co} files\n' % LAZY)
        for n in sorted(os.listdir(LIB)):
            f.write(n + '\n')
    print('backup created:', BACKUP)
else:
    print('backup already exists, keeping it:', BACKUP)

# --- 2. copy generated libraries ------------------------------------------
new_files = []
for op, sub in OPDIR.items():
    src = os.path.join(GEN, sub, '00_Final', 'source', 'library')
    for ext, srcname in (('dat', 'TensileLibrary.dat'), ('co', 'TensileLibrary_gfx1010.co')):
        s = os.path.join(src, srcname)
        if not os.path.exists(s):
            print('MISSING', s); sys.exit(2)
        d = os.path.join(LIB, f'TensileLibrary_Type_BB_HPA_Contraction_l_{op}_Cijk_Dijk_gfx1010.{ext}')
        shutil.copy(s, d)
        new_files.append(os.path.basename(d))
print('installed BB_HPA libraries:', len(new_files))

# --- 3. patch the lazy map -------------------------------------------------
lib = msgpack.unpackb(open(os.path.join(LIB, LAZY), 'rb').read(), raw=False)
added = 0
for op in OPS:
    m = lib['library']['rows'][0]['library']['map']
    key = f'Contraction_l_{op}_Cijk_Dijk'
    node = m[key]
    while True:
        rows = node.get('rows', [])
        if len(rows) > 1:
            break
        nxt = rows[0].get('library', {})
        if not isinstance(nxt, dict) or 'rows' not in nxt:
            break
        node = nxt
    rows = node.get('rows', [])
    if len(rows) <= 1:
        print('cannot locate multi-row node for', op); sys.exit(3)
    if any('BFloat16' in json.dumps(r.get('predicate', {})) for r in rows):
        print(op, 'already has BF16 branch'); continue
    rows.append({
        'predicate': {'type': 'And', 'value': [
            {'type': 'TypesEqual', 'value': ['BFloat16', 'BFloat16', 'BFloat16', 'BFloat16']},
            {'type': 'HighPrecisionAccumulate', 'value': True},
            {'type': 'F32XdlMathOp', 'value': 'Float'},
            {'type': 'StochasticRounding', 'value': False},
        ]},
        'library': {'type': 'Placeholder',
                    'value': f'TensileLibrary_Type_BB_HPA_Contraction_l_{op}_Cijk_Dijk_gfx1010'},
    })
    node['rows'] = rows
    added += 1
    print(op, 'BF16 branch added')

with open(os.path.join(LIB, LAZY), 'wb') as f:
    f.write(msgpack.packb(lib, use_bin_type=True))

print('branches added:', added)
print('files now in library:', len(os.listdir(LIB)))
print('\nROLLBACK:')
print('  copy %s\\%s back over %s\\%s' % (BACKUP, LAZY, LIB, LAZY))
for n in new_files:
    print('  delete %s\\%s' % (LIB, n))
