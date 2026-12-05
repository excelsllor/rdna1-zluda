"""Per-layer tensor budget for the Qwen4 GGUF (both shards), no GPU needed.

usage: py -3.11 layers.py <shard0.gguf> <shard1.gguf>
"""
import sys, struct, re

SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
FMT = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<B', 10: '<Q', 11: '<q', 12: '<d'}
GGML = {0: ('F32', 1, 4), 1: ('F16', 1, 2), 2: ('Q4_0', 32, 18), 3: ('Q4_1', 32, 20),
        6: ('Q5_0', 32, 22), 7: ('Q5_1', 32, 24), 8: ('Q8_0', 32, 34), 9: ('Q8_1', 32, 36),
        10: ('Q2_K', 256, 84), 11: ('Q3_K', 256, 110), 12: ('Q4_K', 256, 144),
        13: ('Q5_K', 256, 176), 14: ('Q6_K', 256, 210), 15: ('Q8_K', 256, 292),
        16: ('IQ2_XXS', 256, 66), 17: ('IQ2_XS', 256, 74), 18: ('IQ3_XXS', 256, 98),
        19: ('IQ1_S', 256, 50), 20: ('IQ4_NL', 32, 18), 21: ('IQ3_S', 256, 110),
        22: ('IQ2_S', 256, 82), 23: ('IQ4_XS', 256, 136), 24: ('I8', 1, 1), 25: ('I16', 1, 2),
        26: ('I32', 1, 4), 27: ('I64', 1, 8), 28: ('F64', 1, 8), 29: ('IQ1_M', 256, 56),
        30: ('BF16', 1, 2), 34: ('TQ1_0', 256, 54), 35: ('TQ2_0', 256, 66), 39: ('MXFP4', 32, 17)}


def read_str(f):
    n, = struct.unpack('<Q', f.read(8))
    return f.read(n).decode('utf-8', 'replace')


def skip_val(f, t):
    if t == 8:
        read_str(f); return
    if t == 9:
        et, = struct.unpack('<I', f.read(4))
        cnt, = struct.unpack('<Q', f.read(8))
        if et == 8:
            for _ in range(cnt):
                read_str(f)
        elif et == 9:
            for _ in range(cnt):
                skip_val(f, 9)
        else:
            f.read(SZ[et] * cnt)
        return
    f.read(SZ[t])


tensors = []
for path in sys.argv[1:]:
    with open(path, 'rb') as f:
        assert f.read(4) == b'GGUF'
        f.read(4)
        n_t, = struct.unpack('<Q', f.read(8))
        n_kv, = struct.unpack('<Q', f.read(8))
        for _ in range(n_kv):
            read_str(f)
            t, = struct.unpack('<I', f.read(4))
            skip_val(f, t)
        for _ in range(n_t):
            name = read_str(f)
            nd, = struct.unpack('<I', f.read(4))
            dims = struct.unpack('<%dQ' % nd, f.read(8 * nd))
            tt, = struct.unpack('<I', f.read(4))
            f.read(8)
            tensors.append((name, dims, tt))

MIB = 1048576.0
layer_exp = {}
layer_other = {}
n_expert_t = 0
for name, dims, tt in tensors:
    tn, be, bb = GGML[tt]
    nel = 1
    for d in dims:
        nel *= d
    nb = nel // be * bb
    m = re.match(r'blk\.(\d+)\.(.*)$', name)
    if not m:
        layer_other.setdefault('_global', {})
        layer_other['_global'][name] = layer_other['_global'].get(name, 0) + nb
        continue
    il, rest = int(m.group(1)), m.group(2)
    if 'exps' in rest:
        layer_exp[il] = layer_exp.get(il, 0) + nb
        n_expert_t += 1
    else:
        layer_other.setdefault(il, {})
        layer_other[il][rest] = layer_other[il].get(rest, 0) + nb

total = sum(b for d in layer_other.values() for b in d.values()) + sum(layer_exp.values())
print('tensors %d, expert tensors %d, total %.2f MiB (%.2f GiB)' % (len(tensors), n_expert_t, total / MIB, total / 1024 / MIB))
print('\nlayer  expert_MiB  other_MiB   other_breakdown')
for il in sorted(k for k in set(list(layer_exp) + list(layer_other)) if isinstance(k, int)):
    o = layer_other.get(il, {})
    print('%5d %11.2f %10.2f   %s' % (il, layer_exp.get(il, 0) / MIB, sum(o.values()) / MIB,
          ' '.join('%s=%.1f' % (k, v / MIB) for k, v in sorted(o.items()))))
g = layer_other.get('_global', {})
print('\nglobal: %s' % ' '.join('%s=%.2f MiB' % (k, v / MIB) for k, v in sorted(g.items())))
print('expert total %.2f MiB over %d layers' % (sum(layer_exp.values()) / MIB, len(layer_exp)))
print('non-expert total %.2f MiB' % (sum(sum(d.values()) for d in layer_other.values()) / MIB))
