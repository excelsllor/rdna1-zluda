import csv, re

def cfg_of(name):
    out = {}
    m = re.search(r'MT(\d+)x(\d+)x(\d+)', name)
    if m:
        out['MT'] = (m.group(1), m.group(2))
        out['DU'] = m.group(3)
    for pat, key in [(r'TT(\d+)_(\d+)', 'TT'), (r'WG(\d+)_(\d+)_(\d+)', 'WG'),
                     (r'GLVW[AB]?(\d+)', 'GLVW'), (r'GSU(\d+)', 'GSU'),
                     (r'WGM(\d+)', 'WGM')]:
        mm = re.search(pat, name)
        if mm:
            out[key] = mm.groups()
    return out

TRANS = {'Ailk_Bljk': (False, False), 'Ailk_Bjlk': (False, True),
         'Alik_Bljk': (True, True), 'Alik_Bljk': (True, False)}

# tuned winners for 4096^3
tuned = {}
for t in TRANS:
    with open(f'D:/Ai_Progs/Zluda/b1/logic_seed/seed_SS_{t}.csv') as f:
        for r in csv.DictReader(f):
            if (r['FreeA'], r['FreeB'], r['Bound']) == ('4096', '4096', '4096'):
                tuned[t] = cfg_of(r['winner_name'])
                break

# transfer seeds (SS_bigM only)
transfer = {}
with open('D:/Ai_Progs/Zluda/b1/transfer_seeds.csv') as f:
    for r in csv.DictReader(f):
        if r['class'] != 'SS_bigM':
            continue
        t = r['trans']
        transfer.setdefault(t, []).append(r)

def fmt(vals, n=1):
    def norm(v):
        if isinstance(v, (list, tuple)):
            return tuple(int(x) for x in v)
        return (int(v),)
    vals = sorted(set(norm(v) for v in vals))
    if n == 1:
        return '[' + ', '.join(str(v[0]) for v in vals) + ']'
    return '[' + ', '.join('[' + ', '.join(map(str, v)) + ']' for v in vals) + ']'

probs = ''
for t, (ta, tb) in TRANS.items():
    # collect raw transfer cfgs (top 2 per trans)
    tcs = []
    for r in transfer.get(t, [])[:2]:
        c = {}
        if r['MT']:
            c['MT'] = tuple(r['MT'].split('x'))
        if r['TT']:
            c['TT'] = tuple(r['TT'].split('_'))
        if r['WG']:
            c['WG'] = tuple(r['WG'].split('_'))
        if r['DU']:
            c['DU'] = (r['DU'],)
        if r['GLVW']:
            c['GLVW'] = (r['GLVW'],)
        if r['GSU']:
            c['GSU'] = (r['GSU'],)
        if r['WGM']:
            c['WGM'] = (r['WGM'],)
        tcs.append(c)
    allc = [tuned[t]] + tcs
    def union(k, n=1):
        vs = set()
        for c in allc:
            if k in c:
                v = c[k]
                vs.add(tuple(v) if isinstance(v, (list, tuple)) else (v,))
        return fmt(vs, n)
    tt = union('TT', 2)
    wg = union('WG', 3)
    du = union('DU')
    vw = union('GLVW')
    wgm = union('WGM')
    probs += f"""  -
    - # ProblemType: GEMM SS {t} (tuned + transfer)
      OperationType: GEMM
      DataType: s
      TransposeA: {ta}
      TransposeB: {tb}
      UseBeta: True
      Batched: True
    - # BenchmarkProblemSizeGroup - showdown 4096
      InitialSolutionParameters:
      BenchmarkCommonParameters:
      ForkParameters:
        - WavefrontSize: [32]
        - KernelLanguage: ["Assembly"]
        - EdgeType: ["ShiftPtr"]
        - LoopTail: [True]
        - PrefetchLocalRead: [True]
        - PrefetchGlobalRead: [True]
        - ThreadTile: {tt}
        - WorkGroup: {wg}
        - DepthU: {du}
        - VectorWidth: {vw}
        - GlobalSplitU: [1]
        - StreamK: [0]
        - PersistentKernel: [0]
        - StaggerU: [0]
        - WorkGroupMapping: {wgm}
        - ExpandPointerSwap: [False]
      BenchmarkForkParameters:
      JoinParameters:
      BenchmarkJoinParameters:
      BenchmarkFinalParameters:
        - ProblemSizes:
          - Exact: [4096, 4096, 1, 4096]
"""

header = """GlobalParameters:
  MinimumRequiredVersion: 4.44.0
  PrintLevel: 1
  ForceRedoBenchmarkProblems: True
  ForceRedoLibraryLogic: True
  ForceRedoLibraryClient: True
  CMakeBuildType: Release
  NumBenchmarks: 1
  EnqueuesPerSync: 1
  SyncsPerBenchmark: 1
  LibraryPrintDebug: False
  NumElementsToValidate: 5
  ValidationMaxToPrint: 4
  ValidationPrintValids: False
  ShortNames: False
  MergeFiles: True
  KernelTime: True
  SleepPercent: 300
  DataInitTypeAlpha: 1
  DataInitTypeBeta: 0
  PrintSolutionRejectionReason: True
  PrintWinnersOnly: False

BenchmarkProblems:
"""
with open('D:/Ai_Progs/TensileLab/t1_showdown.yaml', 'w') as f:
    f.write(header + probs)
print('wrote t1_showdown.yaml')
