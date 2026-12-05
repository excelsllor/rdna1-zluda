"""Read GGUF metadata + tensor table without a GPU (no lock needed).

usage: py -3.11 gguf_meta.py <file.gguf> [--tensors]
"""
import sys, struct, json

T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 = range(13)
FMT = {T_U8: '<B', T_I8: '<b', T_U16: '<H', T_I16: '<h', T_U32: '<I', T_I32: '<i',
       T_F32: '<f', T_BOOL: '<B', T_U64: '<Q', T_I64: '<q', T_F64: '<d'}
SZ = {T_U8: 1, T_I8: 1, T_U16: 2, T_I16: 2, T_U32: 4, T_I32: 4, T_F32: 4, T_BOOL: 1,
      T_U64: 8, T_I64: 8, T_F64: 8}


def read_str(f):
    n, = struct.unpack('<Q', f.read(8))
    return f.read(n).decode('utf-8', 'replace')


def read_val(f, t):
    if t == T_STR:
        return read_str(f)
    if t == T_ARR:
        et, = struct.unpack('<I', f.read(4))
        cnt, = struct.unpack('<Q', f.read(8))
        if et == T_STR:
            return [read_str(f) for _ in range(cnt)]
        if et == T_ARR:
            return [read_val(f, et) for _ in range(cnt)]
        sz = SZ[et]
        raw = f.read(sz * cnt)
        return list(struct.unpack('<%d%s' % (cnt, FMT[et][1]), raw))
    sz = SZ[t]
    return struct.unpack(FMT[t], f.read(sz))[0]


# ggml type -> (block elems, bytes per block) for the types we can meet in a Q2_K_XL file
GGML = {0: ('F32', 1, 4), 1: ('F16', 1, 2), 2: ('Q4_0', 32, 18), 3: ('Q4_1', 32, 20),
        6: ('Q5_0', 32, 22), 7: ('Q5_1', 32, 24), 8: ('Q8_0', 32, 34), 9: ('Q8_1', 32, 36),
        10: ('Q2_K', 256, 84), 11: ('Q3_K', 256, 110), 12: ('Q4_K', 256, 144),
        13: ('Q5_K', 256, 176), 14: ('Q6_K', 256, 210), 15: ('Q8_K', 256, 292),
        16: ('IQ2_XXS', 256, 66), 17: ('IQ2_XS', 256, 74), 18: ('IQ3_XXS', 256, 98),
        19: ('IQ1_S', 256, 50), 20: ('IQ4_NL', 32, 18), 21: ('IQ3_S', 256, 110),
        22: ('IQ2_S', 256, 82), 23: ('IQ4_XS', 256, 136), 24: ('I8', 1, 1), 25: ('I16', 1, 2),
        26: ('I32', 1, 4), 27: ('I64', 1, 8), 28: ('F64', 1, 8), 29: ('IQ1_M', 256, 56),
        30: ('BF16', 1, 2), 34: ('TQ1_0', 256, 54), 35: ('TQ2_0', 256, 66),
        39: ('MXFP4', 32, 17)}

with open(sys.argv[1], 'rb') as f:
    magic = f.read(4)
    assert magic == b'GGUF', magic
    ver, = struct.unpack('<I', f.read(4))
    n_tensors, = struct.unpack('<Q', f.read(8))
    n_kv, = struct.unpack('<Q', f.read(8))
    kv = {}
    for _ in range(n_kv):
        k = read_str(f)
        t, = struct.unpack('<I', f.read(4))
        kv[k] = read_val(f, t)
    tensors = []
    for _ in range(n_tensors):
        name = read_str(f)
        nd, = struct.unpack('<I', f.read(4))
        dims = struct.unpack('<%dQ' % nd, f.read(8 * nd))
        tt, = struct.unpack('<I', f.read(4))
        off, = struct.unpack('<Q', f.read(8))
        tensors.append((name, dims, tt, off))

print('gguf version', ver, 'tensors', n_tensors, 'kv', n_kv)
for k in sorted(kv):
    v = kv[k]
    if isinstance(v, list) and len(v) > 12:
        print(f'{k} = [list of {len(v)}] first: {v[:6]}')
    else:
        print(f'{k} = {v}')

if '--tensors' in sys.argv:
    tot = 0
    groups = {}
    for name, dims, tt, off in tensors:
        tn, be, bb = GGML.get(tt, ('?%d' % tt, 1, 0))
        nel = 1
        for d in dims:
            nel *= d
        nb = nel // be * bb
        tot += nb
        key = name.split('.')[0] + '.' + ('.'.join(name.split('.')[1:3]))
        groups[key] = groups.get(key, 0) + nb
        print(f'{name:60s} {tn:8s} {dims} {nb/1048576:10.2f} MiB')
    print('total tensor bytes: %.2f MiB' % (tot / 1048576))
    for k, v in sorted(groups.items(), key=lambda x: -x[1])[:25]:
        print(f'  group {k:40s} {v/1048576:10.2f} MiB')
