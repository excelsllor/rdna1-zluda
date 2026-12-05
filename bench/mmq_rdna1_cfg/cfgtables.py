"""Extract the (I, J, nthreads, occupancy, stream_k) shape of every MMQ config family."""
import re, sys, collections

FAMS = ['pascal-older', 'pascal-dp4a', 'gcn', 'cdna', 'ampere', 'blackwell',
        'rdna2', 'rdna3', 'rdna4', 'rdna3-5']
ROOT = r'D:\Ai_Progs\llama.cpp\ggml\src\ggml-cuda'
CASE = re.compile(
    r'CASE\(GGML_TYPE_(\w+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*GGML_CUDA_MMQ_SRAM_LAYOUT_(\w+),\s*([^,]+),\s*(\w+),\s*(\w+)\)')

for fam in FAMS:
    path = f'{ROOT}\\mmq-config-{fam}.cuh'
    rows = []
    for line in open(path, encoding='utf-8', errors='replace'):
        m = CASE.search(line)
        if m:
            rows.append(dict(type=m.group(1), nthreads=int(m.group(2)), occ=int(m.group(3)),
                             I=int(m.group(4)), J=int(m.group(5)), layout=m.group(6),
                             kvram=m.group(7).strip(), stream_k=(m.group(8) == 'true'),
                             fallback=(m.group(9) == 'true')))
    if not rows:
        print(f'{fam}: (no CASE rows)')
        continue
    Is = sorted({r['I'] for r in rows})
    Js = sorted({r['J'] for r in rows})
    nts = sorted({r['nthreads'] for r in rows})
    occs = sorted({r['occ'] for r in rows})
    print(f'== {fam}: rows={len(rows)} types={len({r["type"] for r in rows})} '
          f'I={Is} J={Js} nthreads={nts} occ={occs} '
          f'stream_k={sorted({r["stream_k"] for r in rows})} kvram={sorted({r["kvram"] for r in rows})}')
    for t in ('Q4_K', 'Q6_K', 'Q8_0', 'Q5_K'):
        sub = [r for r in rows if r['type'] == t]
        if not sub:
            print(f'   {t}: MISSING')
            continue
        byJ = collections.defaultdict(set)
        for r in sub:
            byJ[r['J']].add((r['I'], r['nthreads'], r['occ'], r['stream_k'], r['fallback']))
        desc = ', '.join(f"J{j}:I{sorted(v)[0][0]}/nt{sorted(v)[0][1]}/occ{sorted(v)[0][2]}"
                         for j, v in sorted(byJ.items()))
        print(f'   {t}: {desc}')
