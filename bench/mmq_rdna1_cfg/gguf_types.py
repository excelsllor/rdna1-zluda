import struct, sys
from collections import Counter

p = sys.argv[1]
f = open(p, 'rb')
magic = f.read(4); ver = struct.unpack('<I', f.read(4))[0]
nt = struct.unpack('<Q', f.read(8))[0]; nk = struct.unpack('<Q', f.read(8))[0]

def rs():
    n = struct.unpack('<Q', f.read(8))[0]
    return f.read(n).decode('utf-8', 'replace')

SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

def rv(t):
    if t == 8:
        return rs()
    if t == 9:
        it = struct.unpack('<I', f.read(4))[0]
        n = struct.unpack('<Q', f.read(8))[0]
        for _ in range(n):
            rv(it)
        return None
    return f.read(SIZES[t])

for _ in range(nk):
    k = rs(); t = struct.unpack('<I', f.read(4))[0]; rv(t)

c = Counter(); per = {}
for _ in range(nt):
    name = rs(); nd = struct.unpack('<I', f.read(4))[0]
    dims = [struct.unpack('<Q', f.read(8))[0] for _ in range(nd)]
    tt = struct.unpack('<I', f.read(4))[0]
    off = struct.unpack('<Q', f.read(8))[0]
    nelem = 1
    for d in dims:
        nelem *= d
    c[tt] += 1
    per.setdefault(tt, []).append((name, dims, nelem))

print('magic', magic, 'ver', ver, 'tensors', nt, 'kv', nk)
for tt in sorted(c):
    tot = sum(e for _, _, e in per[tt])
    print('type', tt, 'count', c[tt], 'elements', tot)
    for n, d, e in per[tt][:4]:
        print('   ', n, d)
