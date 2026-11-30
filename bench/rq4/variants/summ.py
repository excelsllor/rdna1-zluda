import json

p = r'D:\Ai_Progs\Zluda\bench\rq4\variants\acc_variants.json'
d = json.load(open(p, encoding='utf-8'))

print('variants:', list(d))
for name, v in d.items():
    if not isinstance(v, dict):
        print(name, '->', v)
        continue
    pooled = v.get('pooled')
    if isinstance(pooled, dict):
        keys = list(pooled)
        base = pooled.get('base_q4k')
        print(f'\n{name}:')
        for k in keys:
            val = pooled[k]
            if isinstance(val, (int, float)) and base:
                print(f'   {k:10s} {val:.4e}   x{val/base:6.2f} vs q4k-repack')
            elif isinstance(val, (int, float)):
                print(f'   {k:10s} {val:.4e}')
