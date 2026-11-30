import json
from collections import Counter

import numpy as np

p = r'D:\Ai_Progs\Zluda\bench\rq4\analysis\out\gemma2b-rq4.safetensors.report.json'
d = json.load(open(p, encoding='utf-8'))
print('summary:', json.dumps(d['summary'], ensure_ascii=False))
ts = d['tensors']
print('modes:', dict(Counter(t['mode'] for t in ts)))
print('src dtypes:', dict(Counter(t['src'] for t in ts)))
print('pass tensors (kept as-is):')
for t in ts:
    if t['mode'] == 'pass':
        n = int(np.prod(t['shape']))
        print(f"   {t['name'][:56]:58s} {t['src']:5s} {n/1e6:8.1f}M")
print('largest quantized:')
for t in sorted([x for x in ts if x['mode'] != 'pass'],
                key=lambda x: -int(np.prod(x['shape'])))[:5]:
    n = int(np.prod(t['shape']))
    print(f"   {t['name'][:56]:58s} {t['src']:5s} {t['mode']:8s} {n/1e6:8.1f}M rel={t.get('rel_rmse')}")

