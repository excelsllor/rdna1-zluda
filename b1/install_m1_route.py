#!/usr/bin/env python3
"""Route M==1 (matvec/decode) HH_HPA problems to a dedicated tuned library.

The shipped HH_HPA tables contain only 6 keys with M==1 (all tiny N), so a
4096x4096 fp16 matvec falls back to a generic kernel (~24 GB/s). We generated
136 M=1 kernels; they are installed under their own name and wired in via a
`ProblemSizeEqual(M, 1)` predicate placed BEFORE the generic HH_HPA branch.
"""
import msgpack, json, os, shutil, sys, datetime

LIB = 'D:/Ai_Progs/rocm-sdk/bin/rocblas/library'
GEN = ('D:/Ai_Progs/TensileLab/b2_m1_hh_showdown/1_BenchmarkProblems/'
       'Cijk_Ailk_Bljk_HHS_BH_00/00_Final/source/library')
LAZY = 'TensileLibrary_lazy_gfx1010.dat'
BACKUP = 'D:/Ai_Progs/rocm-sdk/bin/rocblas/library.pre-m1'
OP = 'Ailk_Bljk'
NAME = f'TensileLibrary_Type_HH_HPA_Contraction_l_{OP}_Cijk_Dijk_M1_gfx1010'

stamp = datetime.datetime.now().strftime('%Y-%m-%dT%H:%M:%S')
os.makedirs(BACKUP, exist_ok=True)
if not os.path.exists(os.path.join(BACKUP, LAZY)):
    shutil.copy(os.path.join(LIB, LAZY), os.path.join(BACKUP, LAZY))
    print('backup:', BACKUP)

new_files = []
for ext, src in (('dat', 'TensileLibrary.dat'), ('co', 'TensileLibrary_gfx1010.co')):
    dst = os.path.join(LIB, f'{NAME}.{ext}')
    shutil.copy(os.path.join(GEN, src), dst)
    new_files.append(os.path.basename(dst))
print('installed:', new_files)

lib = msgpack.unpackb(open(os.path.join(LIB, LAZY), 'rb').read(), raw=False)
m = lib['library']['rows'][0]['library']['map']
key = f'Contraction_l_{OP}_Cijk_Dijk'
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
if any('_M1_gfx1010' in json.dumps(r.get('library', {})) for r in rows):
    print('M1 branch already present')
else:
    m1_pred = {'type': 'And', 'value': [
        {'type': 'TypesEqual', 'value': ['Half', 'Half', 'Half', 'Half']},
        {'type': 'HighPrecisionAccumulate', 'value': True},
        {'type': 'F32XdlMathOp', 'value': 'Float'},
        {'type': 'StochasticRounding', 'value': False},
        # NOTE: ProblemSizeEqual is NOT registered in Tensile's predicate deserializer
        # (it exists in ContractionProblemPredicates.hpp but is absent from
        # Serialization/ContractionPredicates.hpp GetSubclasses), so using it makes the
        # whole lazy library unreadable ("Could not load TensileLibrary_lazy_gfx1010.dat").
        # SizeEqual is registered and evaluates problem.size(0), which for l_Ailk_Bljk is M.
        {'type': 'SizeEqual', 'index': 0, 'value': 1},
    ]}
    rows.insert(0, {'predicate': m1_pred,
                    'library': {'type': 'Placeholder', 'value': NAME}})
    node['rows'] = rows
    with open(os.path.join(LIB, LAZY), 'wb') as f:
        f.write(msgpack.packb(lib, use_bin_type=True))
    print('M1 branch inserted first; node now has', len(rows), 'rows')
    print('  order:', [json.dumps(r.get('predicate'))[:70] for r in rows])

print('\nROLLBACK: restore %s\\%s from %s and delete %s' % (LIB, LAZY, BACKUP, new_files))
