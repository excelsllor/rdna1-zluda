import csv, ast, re
from collections import Counter, defaultdict

def cfg_of(name):
    out = {}
    m = re.search(r'MT(\d+)x(\d+)x(\d+)', name)
    if m:
        out['MT'] = f"{m.group(1)}x{m.group(2)}"
        out['DU'] = m.group(3)
    for pat, key in [(r'TT(\d+_\d+)', 'TT'), (r'WG(\d+_\d+_\d+)', 'WG'),
                     (r'GLVW[AB]?(\d+)', 'GLVW'), (r'GSU(\d+)', 'GSU'),
                     (r'SK(\d+)', 'SK'), (r'PK(\d+)', 'PK'),
                     (r'WGM(\d+)', 'WGM'), (r'_SU(\d+)_', 'SU')]:
        mm = re.search(pat, name)
        if mm:
            out[key] = mm.group(1)
    return tuple(sorted(out.items()))

buckets = defaultdict(Counter)   # (class, trans) -> Counter(cfg -> [count, archs])
arch_of = defaultdict(Counter)   # cfg -> Counter(arch)
with open('D:/Ai_Progs/Zluda/b1/transfer_diff.csv') as f:
    for r in csv.DictReader(f):
        try:
            dc = cfg_of(r['donor_name'])
        except Exception:
            continue
        if not dc:
            continue
        M = int(r['M'])
        if r['dtype'] == 'SS':
            cls = 'SS_smallM' if M <= 64 else 'SS_bigM'
        elif r['dtype'] in ('HH', 'HH_HPA'):
            cls = 'HH_HPA'
        else:
            continue
        buckets[(cls, r['trans'])][dc] += 1
        arch_of[dc][r['arch']] += 1

with open('D:/Ai_Progs/Zluda/b1/transfer_seeds.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['class', 'trans', 'arch_src', 'keys_won', 'MT', 'TT', 'WG', 'DU',
                'GLVW', 'GSU', 'WGM', 'SK', 'PK', 'SU'])
    for (cls, trans), cnt in sorted(buckets.items()):
        for dc, c in cnt.most_common(6):
            d = dict(dc)
            top_arch = arch_of[dc].most_common(1)[0][0]
            w.writerow([cls, trans, top_arch, c, d.get('MT'), d.get('TT'), d.get('WG'),
                        d.get('DU'), d.get('GLVW'), d.get('GSU'), d.get('WGM'),
                        d.get('SK'), d.get('PK'), d.get('SU')])
print('classes:', sorted(buckets.keys()))
