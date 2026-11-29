import msgpack, glob, os, csv, re
from collections import defaultdict

def type_trans_of(fn):
    m = re.search(r'Type_([A-Z0-9_]+?)_Contraction_l_(A[a-z]+_B[a-z]+)_', fn)
    if m:
        return m.group(1), m.group(2)
    return None, None

def arch_of(fn):
    m = re.search(r'gfx(\d+)', fn)
    return m.group(1) if m else '?'

def winners_of(path):
    """key -> (index, name) winner = min speed; also all indices."""
    lib = msgpack.unpackb(open(path, 'rb').read(), raw=False)
    solname = {s['index']: s['name'] for s in lib['solutions']}
    out = {}
    for row in lib['library']['rows']:
        for e in row['library']['table']:
            k = tuple(e['key'])
            c = (e['index'], e.get('speed'))
            if k not in out or (c[1] is not None and (out[k][1] is None or c[1] < out[k][1])):
                out[k] = c
    return {k: (i, solname.get(i, '<UNK>')) for k, (i, s) in out.items()}

def cfg_of(name):
    """core transferable params from solution name."""
    out = {}
    for pat, key in [(r'MT(\d+x\d+x\d+)', 'MT'), (r'TT(\d+_\d+)', 'TT'),
                     (r'WG(\d+_\d+_\d+)', 'WG'), (r'DU(\d+)', 'DU'),
                     (r'GLVW[AB]?(\d+)', 'GLVW'), (r'GRVW(\d+)', 'GRVW'),
                     (r'GSU(\d+)', 'GSU'), (r'SK(\d+)', 'SK'), (r'PK(\d+)', 'PK'),
                     (r'WGM(\d+)', 'WGM'), (r'SU(\d+)', 'SU'),
                     (r'VW(\d+)', 'VW'), (r'RVW(\d+)', 'RVW')]:
        m = re.search(pat, name)
        if m:
            out[key] = m.group(1)
    return out

# our seeds
ours = {}
for p in glob.glob('D:/Ai_Progs/Zluda/b1/logic_seed/seed_*.csv'):
    base = os.path.basename(p)[5:-4]
    dtype, trans = base.split('_', 1)[0], '_'.join(base.split('_')[1:])
    # seed files named seed_<Type>_<trans> where Type has no underscore
    import csv as _csv
    with open(p) as f:
        for r in _csv.DictReader(f):
            key = (int(r['FreeA']), int(r['FreeB']), int(r['Bound']))
            ours[(dtype, trans, key)] = r['winner_name']

print('our seed keys:', len(ours))

diff_rows = []
donor_only_keys = 0
same_winner = 0
diff_winner = 0
seen_cfgs = defaultdict(set)  # (dtype,trans) -> set of our cfg tuples
for (dtype, trans, key), wname in ours.items():
    c = cfg_of(wname)
    seen_cfgs[(dtype, trans)].add(tuple(sorted(c.items())))

for dp in glob.glob('D:/Ai_Progs/TensileLab/donor/**/TensileLibrary_Type_*_gfx*.dat', recursive=True):
    dtype, trans = type_trans_of(dp)
    arch = arch_of(dp)
    if dtype is None or dtype not in ('SS', 'HH', 'HH_HPA', 'I8I_HPA'):
        continue
    if arch in ('1010', '1011', '1012'):
        continue
    try:
        W = winners_of(dp)
    except Exception as e:
        print('SKIP', dp, e)
        continue
    for key, (idx, wname) in W.items():
        # only MAC, WS32 winners
        if re.search(r'_MI\d|_MFMA|WMMA|_MMA|DOT', wname):
            continue
        if 'WS32' not in wname:
            continue
        ours_name = ours.get((dtype, trans, key))
        dc = tuple(sorted(cfg_of(wname).items()))
        if ours_name is None:
            donor_only_keys += 1
            if donor_only_keys <= 200:
                diff_rows.append([arch, dtype, trans, key[0], key[1], key[2],
                                  '(none)', dict(dc), wname[:100], idx])
        else:
            oc = tuple(sorted(cfg_of(ours_name).items()))
            if oc == dc:
                same_winner += 1
            else:
                diff_winner += 1
                diff_rows.append([arch, dtype, trans, key[0], key[1], key[2],
                                  dict(oc), dict(dc), wname[:100], idx])

print(f'same winner: {same_winner}, diff winner: {diff_winner}, donor-only keys (capped): {donor_only_keys}')
with open('D:/Ai_Progs/Zluda/b1/transfer_diff.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['arch', 'dtype', 'trans', 'M', 'N', 'K', 'ours_cfg', 'donor_cfg', 'donor_name', 'donor_idx'])
    w.writerows(diff_rows)
print('wrote b1/transfer_diff.csv rows:', len(diff_rows))
