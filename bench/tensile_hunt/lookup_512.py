import msgpack, glob, os, json
LIB = r"D:\Ai_Progs\rocm-sdk\bin\rocblas\library"
pat = os.path.join(LIB, "TensileLibrary_Type_HH*_gfx1010.dat")
rows=[]
for p in sorted(glob.glob(pat)):
    obj = msgpack.unpackb(open(p,'rb').read(), raw=False, strict_map_key=False)
    sols = obj['solutions']
    lib = obj['library']
    # only handle Matching at top level
    top = lib['rows'][0]['library']
    kind = top.get('type')
    n = len(sols)
    name = os.path.basename(p)
    if kind != 'Matching':
        print(f"{name}: type={kind} solutions={n} rows={len(lib['rows'])}")
        continue
    tbl = top['table']
    props = [ (x['type'], x.get('index')) for x in top['properties'] ]
    hits = [e for e in tbl if e['key'] == [512,512,256]]
    print(f"\n=== {name}")
    print(f"  solutions={n} table_rows={len(tbl)} properties={props}")
    print(f"  exact [512,512,256] hits: {len(hits)}")
    for h in hits:
        idx = h['index']
        s = next((x for x in sols if x.get('index')==idx), None)
        print(f"    idx={idx} speed={h['speed']} name={s['name'] if s else '??'}")
    # nearest keys with M=512,N=512
    cand = sorted([e for e in tbl if e['key'][0]==512 and e['key'][1]==512], key=lambda e: abs(e['key'][2]-256))
    print("  nearest M=512,N=512 keys by K:", [ (e['key'], e['speed']) for e in cand[:5] ])
    # all keys with K=256
    k256 = sorted([e for e in tbl if e['key'][2]==256], key=lambda e: (abs(e['key'][0]-512)+abs(e['key'][1]-512)))[:5]
    print("  nearest K=256 keys:", [ (e['key'], e['speed']) for e in k256 ])
