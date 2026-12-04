import json, re, collections, sys

d = json.load(open('meta_shard1.json', encoding='utf-8'))
ts = d['tensors']
print("n_tensors", len(ts))

agg = collections.Counter()
cnt = collections.Counter()
for t in ts:
    n = re.sub(r'^blk\.\d+\.', '', t['name'])
    agg[n] += t['nbytes'] or 0
    cnt[n] += 1

print("\n=== tensor roles: count, MiB, type(s) ===")
types = collections.defaultdict(set)
for t in ts:
    n = re.sub(r'^blk\.\d+\.', '', t['name'])
    types[n].add(t['tname'])
for n, b in sorted(agg.items(), key=lambda kv: -kv[1]):
    print(f"{n:38s} {cnt[n]:5d} {b/2**20:10.2f} MiB  {','.join(sorted(types[n]))}")

print("\n=== per-layer non-expert bytes (layer 0, 3 full-attn, 1 ple) ===")
for L in (0, 1, 3, 39, 40):
    rows = [t for t in ts if t['name'].startswith(f'blk.{L}.')]
    exp = sum(t['nbytes'] for t in rows if '_exps' in t['name'])
    non = sum(t['nbytes'] for t in rows if '_exps' not in t['name'])
    print(f"blk.{L:<3d}: total {sum(t['nbytes'] for t in rows)/2**20:9.2f} MiB | "
          f"experts {exp/2**20:8.2f} MiB | non-expert {non/2**20:8.2f} MiB")

print("\n=== global (non-blk) tensors ===")
for t in ts:
    if not t['name'].startswith('blk.'):
        print(f"{t['name']:44s} {t['tname']:8s} {str(t['ne']):26s} {(t['nbytes'] or 0)/2**20:10.2f} MiB")

print("\n=== layer-0 full tensor list ===")
for t in ts:
    if t['name'].startswith('blk.0.'):
        print(f"{t['name']:44s} {t['tname']:8s} {str(t['ne']):26s} {(t['nbytes'] or 0)/2**20:10.2f} MiB")
