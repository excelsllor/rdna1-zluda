import json, os

D = r'D:\Ai_Progs\Zluda\bench\quiet_gate\reports'
for f in ['gate-20261205-182949.json', 'gate-20261205-183033.json', 'gate-20261205-184831.json']:
    p = os.path.join(D, f)
    d = json.load(open(p))
    print('==', f)
    for k in ('started_utc', 'wall_s', 'gpu_max', 'cpu_max', 'rounds', 'pairs'):
        if k in d:
            print('   %s = %s' % (k, d[k]))
    # find the summary-ish structures
    for k, v in d.items():
        if k in ('sides', 'result', 'summary', 'aggregate', 'stats', 'final'):
            print('   --', k, json.dumps(v)[:600])
    print('   keys:', sorted(d.keys()))
