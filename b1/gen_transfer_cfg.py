import csv
from collections import defaultdict

TRANS = {
    'Ailk_Bjlk': (False, True),
    'Ailk_Bljk': (False, False),
    'Alik_Bjlk': (True, True),
    'Alik_Bljk': (True, False),
}

SIZES = {
    'SS_smallM': [[m, 4096, 1, 4096] for m in [1, 2, 4, 8, 16, 32]]
                 + [[16, 11008, 1, 4096], [32, 11008, 1, 4096]],
    'SS_bigM': [[1024, 1024, 1, 1024], [2048, 2048, 1, 2048], [4096, 4096, 1, 4096],
                [1024, 4096, 1, 4096], [2048, 4096, 1, 4096], [4096, 1024, 1, 4096],
                [1024, 11008, 1, 4096]],
    'HH_HPA': [[1024, 1024, 1, 1024], [2048, 2048, 1, 2048], [4096, 4096, 1, 4096],
               [1024, 4096, 1, 4096]],
}

# collect fork values per (class, trans)
fork = defaultdict(lambda: defaultdict(set))
with open('D:/Ai_Progs/Zluda/b1/transfer_seeds.csv') as f:
    for r in csv.DictReader(f):
        k = (r['class'], r['trans'])
        if r['TT']:
            fork[k]['TT'].add(tuple(map(int, r['TT'].split('_'))))
        if r['WG']:
            fork[k]['WG'].add(tuple(map(int, r['WG'].split('_'))))
        if r['DU']:
            fork[k]['DU'].add(int(r['DU']))
        if r['GLVW']:
            fork[k]['VW'].add(int(r['GLVW']))
        if r['WGM']:
            fork[k]['WGM'].add(int(r['WGM']))

def fmt_list(vals):
    return '[' + ', '.join(map(str, sorted(vals))) + ']'

def fmt_tt(vals):
    return '[' + ', '.join('[%d, %d]' % v for v in sorted(vals)) + ']'

def fmt_wg(vals):
    return '[' + ', '.join('[%d, %d, %d]' % v for v in sorted(vals)) + ']'

for cls in ['SS_smallM', 'SS_bigM', 'HH_HPA']:
    dtype_block = ''
    if cls == 'HH_HPA':
        dtype_block = '      DataType: h\n      HighPrecisionAccumulate: True\n'
    else:
        dtype_block = '      DataType: s\n'
    probs = ''
    for trans, (ta, tb) in TRANS.items():
        k = (cls, trans)
        if k not in fork:
            continue
        F = fork[k]
        tt = fmt_tt(F.get('TT', {(8, 8)}))
        wg = fmt_wg(F.get('WG', {(16, 8, 1)}))
        du = fmt_list(F.get('DU', {8}))
        vw = fmt_list(F.get('VW', {4}))
        wgm = fmt_list(F.get('WGM', {1}))
        sizes = '\n'.join(f'          - Exact: [{m}, {n}, {b}, {kk}]'
                          for m, n, b, kk in SIZES[cls])
        probs += f"""  -
    - # ProblemType {cls} {trans} (transfer seeds)
      OperationType: GEMM
{dtype_block}      TransposeA: {ta}
      TransposeB: {tb}
      UseBeta: True
      Batched: True

    - # BenchmarkProblemSizeGroup - transfer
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
{sizes}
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
  NumElementsToValidate: 0
  ValidationMaxToPrint: 4
  ValidationPrintValids: False
  ShortNames: False
  MergeFiles: True
  KernelTime: True
  SleepPercent: 300
  DataInitTypeAlpha: 1
  DataInitTypeBeta: 0
  PrintSolutionRejectionReason: True
  PrintWinnersOnly: True

BenchmarkProblems:
"""
    out = 'D:/Ai_Progs/TensileLab/t1_%s.yaml' % cls.lower()
    with open(out, 'w') as f:
        f.write(header + probs)
    n_probs = probs.count('# ProblemType')
    print('wrote', out, 'problems:', n_probs)
