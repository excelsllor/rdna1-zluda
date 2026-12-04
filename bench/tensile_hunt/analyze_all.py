from tensile_common import *
Q=[512,512,256]
for (tA,tB,hpa),f in sorted(FAMILIES.items()):
    sols,tbl,dist = load_tsl(f)
    cur,curd = nearest(tbl,Q)
    print(f"\n### transA={tA} transB={tB} HPA={hpa}  file={f[21:-16]}  sols={len(sols)} keys={len({tuple(e['key']) for e in tbl})} dist={dist}")
    s=sols[cur['index']]; d=describe(s); ok,why=can_solve_512x256x256 if False else can_solve_512x512x256(s)
    print(f"   NOW  key={cur['key']} d2={curd} idx={cur['index']} speed={cur['speed']} MT={d['MT']} DU={d['DU']} TT={d['TT']} WG={d['WG']} GLVW={d['GLVWA']} {d['SB/GB']}  canSolve={ok} {why}")
    print(f"        {s['name']}")
    for ref in ([1024,1024,1024],[1024,1024,256],[2048,2048,2048]):
        w = winner_exact(tbl, ref)
        if w is None:
            e,dd = nearest(tbl,ref)
            print(f"   ref {ref}: absent (nearest {e['key']} d2={dd})")
            continue
        s2=sols[w['index']]; d2=describe(s2); ok2,why2=can_solve_512x512x256(s2)
        print(f"   ref {ref}: idx={w['index']} speed={w['speed']} MT={d2['MT']} DU={d2['DU']} TT={d2['TT']} WG={d2['WG']} GLVW={d2['GLVWA']} {d2['SB/GB']} canSolve512={ok2} {why2}")
        print(f"        {s2['name']}")
