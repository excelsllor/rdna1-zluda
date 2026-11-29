import msgpack, json, os, shutil, sys

SRC = 'D:/Ai_Progs/rocm-sdk/bin/rocblas/library'
DST = 'D:/Ai_Progs/TensileLab/staging/library'
LAZY = 'TensileLibrary_lazy_gfx1010.dat'
OPS = ['Ailk_Bjlk', 'Ailk_Bljk', 'Alik_Bjlk', 'Alik_Bljk']
TYPES = ['SS', 'HH', 'HH_HPA']

# 1. clean staging = production copy + our generated BB_HPA library
if os.path.isdir(DST):
    shutil.rmtree(DST)
shutil.copytree(SRC, DST)
gen = 'D:/Ai_Progs/TensileLab/b2_bf16_full_showdown/1_BenchmarkProblems'
OPDIR = {'Ailk_Bjlk': 'Cijk_Ailk_Bjlk_BBS_BH_00', 'Ailk_Bljk': 'Cijk_Ailk_Bljk_BBS_BH_00',
         'Alik_Bjlk': 'Cijk_Alik_Bjlk_BBS_BH_00', 'Alik_Bljk': 'Cijk_Alik_Bljk_BBS_BH_00'}
installed = 0
for op, sub in OPDIR.items():
    libdir = os.path.join(gen, sub, '00_Final', 'source', 'library')
    dat = os.path.join(libdir, 'TensileLibrary.dat')
    co = os.path.join(libdir, 'TensileLibrary_gfx1010.co')
    if not (os.path.exists(dat) and os.path.exists(co)):
        print(op, 'missing generated artifacts -> skip'); continue
    shutil.copy(dat, os.path.join(DST, f'TensileLibrary_Type_BB_HPA_Contraction_l_{op}_Cijk_Dijk_gfx1010.dat'))
    shutil.copy(co, os.path.join(DST, f'TensileLibrary_Type_BB_HPA_Contraction_l_{op}_Cijk_Dijk_gfx1010.co'))
    installed += 1
print('staging rebuilt:', len(os.listdir(DST)), 'files; BB libraries installed:', installed)

# 2. patch the lazy map: add BF16 branch next to the existing three
lib = msgpack.unpackb(open(os.path.join(DST, LAZY), 'rb').read(), raw=False)
added = 0
for op in OPS:
    target = os.path.join(DST, f'TensileLibrary_Type_BB_HPA_Contraction_l_{op}_Cijk_Dijk_gfx1010.dat')
    if not os.path.exists(target):
        print(op, 'no BB_HPA library generated -> skip (branch left absent, falls back as before)')
        continue
    m = lib['library']['rows'][0]['library']['map']
    key = f'Contraction_l_{op}_Cijk_Dijk'
    if key not in m:
        print('missing op', key); continue
    node = m[key]
    # descend while there is exactly one TruePred row until we find the multi-row node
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
        print('could not find multi-row node for', op); continue
    already = any('BFloat16' in json.dumps(r.get('predicate', {})) for r in rows)
    if already:
        print(op, 'already has BF16 branch'); continue
    tmpl = None
    for r in rows:
        p = r.get('predicate', {})
        if 'Half' in json.dumps(p) and '"value": true' in json.dumps(p):
            tmpl = r
    if tmpl is None:
        tmpl = rows[-1]
    newpred = {'type': 'And', 'value': [
        {'type': 'TypesEqual', 'value': ['BFloat16', 'BFloat16', 'BFloat16', 'BFloat16']},
        {'type': 'HighPrecisionAccumulate', 'value': True},
        {'type': 'F32XdlMathOp', 'value': 'Float'},
        {'type': 'StochasticRounding', 'value': False},
    ]}
    new_leaf = {'type': 'Placeholder',
                'value': f'TensileLibrary_Type_BB_HPA_Contraction_l_{op}_Cijk_Dijk_gfx1010'}
    rows.append({'predicate': newpred, 'library': new_leaf})
    node['rows'] = rows
    added += 1
    print(op, 'added BF16 branch, node now has', len(rows), 'rows')

with open(os.path.join(DST, LAZY), 'wb') as f:
    f.write(msgpack.packb(lib, use_bin_type=True))
print('patched lazy map, branches added:', added)
