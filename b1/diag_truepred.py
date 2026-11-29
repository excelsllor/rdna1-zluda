import msgpack, json, os, shutil, sys

LIB = 'D:/Ai_Progs/rocm-sdk/bin/rocblas/library'
LAZY = 'TensileLibrary_lazy_gfx1010.dat'
BK = 'D:/Ai_Progs/rocm-sdk/bin/rocblas/library.pre-m1/' + LAZY
OP = 'Ailk_Bljk'
NAME = f'TensileLibrary_Type_HH_HPA_Contraction_l_{OP}_Cijk_Dijk_M1_gfx1010'

# start from the clean pre-m1 lazy map so runs are independent
shutil.copy(BK, os.path.join(LIB, LAZY))
lib = msgpack.unpackb(open(os.path.join(LIB, LAZY), 'rb').read(), raw=False)
m = lib['library']['rows'][0]['library']['map']
node = m[f'Contraction_l_{OP}_Cijk_Dijk']
while True:
    rows = node.get('rows', [])
    if len(rows) > 1:
        break
    nxt = rows[0].get('library', {})
    if not isinstance(nxt, dict) or 'rows' not in nxt:
        break
    node = nxt
rows = node.get('rows', [])
rows.insert(0, {'predicate': {'type': 'TruePred'},
                'library': {'type': 'Placeholder', 'value': NAME}})
node['rows'] = rows
with open(os.path.join(LIB, LAZY), 'wb') as f:
    f.write(msgpack.packb(lib, use_bin_type=True))
print('inserted TruePred M1 branch first; rows =', len(rows))
