import msgpack, glob, re, os, csv, sys
from collections import Counter

MI_PAT = re.compile(r'_MI\d|_MFMA|WMMA|_MMA|DOT4|VDOT|_MI_|MI\d+x\d+')

def arch_of(fn):
    m = re.search(r'gfx(\d+)', fn)
    return m.group(1) if m else '?'

def type_trans_of(fn):
    m = re.search(r'Type_([A-Z0-9_]+?)_Contraction_l_(A[a-z]+_B[a-z]+)_', fn)
    if m:
        return m.group(1), m.group(2)
    if 'lazy' in fn:
        return 'LAZY', 'mixed'
    return '?', '?'

lib_dirs = sys.argv[1:] or ['D:/Ai_Progs/TensileLab/donor']
files = []
for d in lib_dirs:
    files += glob.glob(os.path.join(d, '**', '*gfx*.dat'), recursive=True)

print(f'files: {len(files)}')
rows = []
mac_solutions = {}   # (arch, dtype, trans, index) -> (name, sizeMapping)
for fn in sorted(files):
    dtype, trans = type_trans_of(fn)
    arch = arch_of(fn)
    try:
        lib = msgpack.unpackb(open(fn, 'rb').read(), raw=False)
    except Exception as e:
        print('READ-FAIL', fn, e)
        continue
    sols = lib.get('solutions', [])
    n_mi = n_ws32 = n_isa = 0
    for s in sols:
        name = s.get('name', '')
        is_mi = bool(MI_PAT.search(name))
        is_ws32 = 'WS32' in name
        is_isa = f'ISA{arch}' in name
        if is_mi:
            n_mi += 1
        if is_ws32:
            n_ws32 += 1
        if is_isa:
            n_isa += 1
        # MAC candidate for gfx1010 transfer: no matrix units, wave32, own arch tag
        if (not is_mi) and is_ws32 and is_isa:
            sm = s.get('sizeMapping', {})
            mac_solutions[(arch, dtype, trans, s.get('index'))] = (name, sm)
    rows.append((arch, dtype, trans, len(sols), n_mi, n_ws32, n_isa))

print(f'{"arch":>7} {"type":>7} {"trans":>10} {"sols":>5} {"MI":>5} {"WS32":>5} {"ISAok":>5}')
for r in sorted(rows):
    print(f'{r[0]:>7} {r[1]:>7} {r[2]:>10} {r[3]:>5} {r[4]:>5} {r[5]:>5} {r[6]:>5}')
print('MAC candidates (no MI markers):', len(mac_solutions))

with open('D:/Ai_Progs/Zluda/b1/donor_mac.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['arch', 'dtype', 'trans', 'index', 'name', 'macroTile', 'threadTile',
                'workGroup', 'depthU', 'GSU', 'SK', 'PK', 'WGM', 'staggerU'])
    for (arch, dtype, trans, idx), (name, sm) in sorted(mac_solutions.items()):
        w.writerow([arch, dtype, trans, idx, name, sm.get('macroTile'), sm.get('threadTile'),
                    sm.get('workGroup'), sm.get('depthU'), sm.get('globalSplitU'),
                    sm.get('streamK'), sm.get('persistentKernel'), sm.get('workGroupMapping'),
                    sm.get('staggerU')])
print('wrote b1/donor_mac.csv')
