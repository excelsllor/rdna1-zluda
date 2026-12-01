#!/usr/bin/env python3
"""Live-VGPR analysis of one kernel in an AMDGCN .s listing.

For every VGPR index we build a linear-live-range: [first def .. last use that is
not preceded by a later def].  A second pass computes, at every instruction, how
many VGPRs are live, which yields the peak live set and its location.  Control
flow is ignored (the hot k-loop body is one region), which is exactly what the
register allocator's linear scan sees.

  python vgpr_live.py <listing.s> <name-substring> [--dump N]
"""
import re
import sys

path = sys.argv[1]
filt = sys.argv[2]
dump = 0
if '--dump' in sys.argv:
    dump = int(sys.argv[sys.argv.index('--dump') + 1])

lines = open(path, encoding='utf-8', errors='replace').read().splitlines()

# ---- locate function ----
start = end = None
for i, l in enumerate(lines):
    m = re.match(r'^(_Z\S+):\s*;', l)
    if m and filt in m.group(1):
        start = i
        name = m.group(1)
    elif start is not None and re.match(r'^\.Lfunc_end', l):
        end = i
        break
if start is None:
    sys.exit('function not found: ' + filt)
if end is None:
    end = len(lines) - 1
body = [(i, lines[i]) for i in range(start, end)]
print('%s  lines %d..%d  (%d)' % (name[:90], start, end, end - start))

VREG = re.compile(r'\bv\[(\d+)(?::(\d+))?\]|\bv(\d+)\b')


def operands(instr):
    """yield (index, is_def) for vgprs in the textual instruction"""
    txt = instr
    m = re.match(r'\s*([a-z0-9_]+)', txt)
    if not m:
        return
    op = m.group(1)
    rest = txt[m.end():]
    rest = rest.split('//')[0]
    # split dst / src at first comma (dst is the first operand)
    parts = rest.strip().split(',', 1)
    yield_ops(op, parts)


def vregs(txt):
    out = []
    for m in VREG.finditer(txt):
        if m.group(1) is not None:
            lo = int(m.group(1)); hi = int(m.group(2)) if m.group(2) else lo
        else:
            lo = hi = int(m.group(3))
        out += list(range(lo, hi + 1))
    return out


# mnemonics whose first operand is a *read* (store / comparison / branch)
NODEF = re.compile(r'^(global_store|global_atomic|flat_store|ds_write|buffer_store|'
                   r's_cmp|s_cbranch|s_branch|s_setpc|s_swappc|v_cmp|v_cmpx|'
                   r'exp|s_endpgm|s_nop|s_waitcnt|s_barrier|scratch_store|'
                   r'v_cndmask_b32 e|s_atomic)')


def instr_defs_uses(instr):
    s = instr.split('//')[0].strip()
    m = re.match(r'^(@!?vcc[_a-z0-9]*\s+)?(?:@s\[?\d+\]?\s+)?([a-z0-9_]+)', s)
    if not m:
        return [], []
    op = m.group(2)
    rest = s[m.end():].strip()
    dst, _, src = rest.partition(',')
    uses = vregs(src)
    defs = []
    if op.startswith('v_') or op in ('global_load_dwordx4', 'global_load_dwordx2',
                                     'global_load_dword', 'global_load_ubyte',
                                     'global_load_ushort', 'global_load_b128',
                                     'ds_read_b128', 'ds_read_b64', 'ds_read_b32',
                                     'ds_write_b128', 'ds_write_b32', 'ds_write_b64',
                                     'ds_bpermute_b32', 'ds_swizzle_b32',
                                     'image_load', 'scratch_load_dword',
                                     'scratch_store_dword'):
        if not NODEF.match(op) and not op.startswith(('global_store', 'ds_write',
                                                      'scratch_store', 'flat_store',
                                                      'global_atomic')):
            defs = vregs(dst)
            uses += vregs(dst) if op.startswith('global_load') or op.startswith('ds_read') else []
    # reorder: def first (except loads/atomics that read their address)
    return defs, uses


n = end - start + 1
cur_def = {}
lives = {}          # reg -> [start, end]
events = [[] for _ in range(n)]   # (delta)
for idx, (gi, l) in enumerate(body):
    d, u = instr_defs_uses(l)
    for r in u:
        if r in cur_def:
            continue
        # use before def in this region: skip (constant 0 / undefined here)
    for r in set(u):
        if r in cur_def:
            st = cur_def[r]
            s, e = lives.get(r, (st, idx))
            lives[r] = (min(s, st), max(e, idx))
            events[idx].append(0)  # still live
    for r in set(d):
        if r in lives:
            s, e = lives[r]
            lives[r] = (s, max(e, idx))
        cur_def[r] = idx
    # kill: defs of the same reg supersede

# recompute with correct intervals: use the *next def* rule
lives2 = {}
lastuse = {}
firstdef = {}
for idx, (gi, l) in enumerate(body):
    d, u = instr_defs_uses(l)
    for r in set(d):
        firstdef.setdefault(r, idx)
    for r in set(u):
        lastuse[r] = idx
for r in set(firstdef) | set(lastuse):
    a = firstdef.get(r, 0)
    b = max(lastuse.get(r, a), a)
    lives2[r] = (a, b)

peak = 0
peak_at = 0
curve = [0] * n
for r, (a, b) in lives2.items():
    for i in range(a, b + 1):
        curve[i] += 1
peak = max(curve)
peak_at = curve.index(peak)
print('vgprs touched: %d   peak live: %d  at line %d/%d (%.1f%% into region)'
      % (len(lives2), peak, peak_at, n, 100.0 * peak_at / n))

# find the hot loop (largest backward branch span) and report the peak inside it
labels = {}
for idx, (gi, l) in enumerate(body):
    m = re.match(r'^(\.LBB\d+_\d+):', l.strip())
    if m:
        labels[m.group(1)] = idx
loops = []
for idx, (gi, l) in enumerate(body):
    m = re.search(r'\bs_cbranch\S*\s+(\.LBB\d+_\d+)', l)
    if m and m.group(1) in labels and labels[m.group(1)] < idx:
        loops.append((labels[m.group(1)], idx))
if loops:
    a, b = max(loops, key=lambda t: t[1] - t[0])
    pk = max(curve[a:b + 1]); pat = curve.index(pk, a, b + 1)
    print('hot loop: lines %d..%d (%d instrs), peak live inside = %d at line %d (%.1f%%)'
          % (a, b, b - a + 1, pk, pat, 100.0 * (pat - a) / max(1, b - a)))
else:
    a, b = 0, n - 1

live_hist = {}
for r, (x, y) in lives2.items():
    live_hist[len(range(x, y + 1))] = live_hist.get(len(range(x, y + 1)), 0) + 1

if dump:
    lo = max(0, dump and (peak_at - dump) or 0)
    hi = min(n, peak_at + dump + 1)
    for i in range(lo, hi):
        mark = ' <== PEAK' if i == peak_at else ''
        print('%5d live=%3d  %s%s' % (i, curve[i], body[i][1].strip()[:110], mark))
