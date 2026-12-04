import msgpack, glob, os
LIB = r"D:\Ai_Progs\rocm-sdk\bin\rocblas\library"
for p in sorted(glob.glob(os.path.join(LIB,"TensileLibrary_Type_HH*gfx1010.dat"))):
    obj = msgpack.unpackb(open(p,'rb').read(), raw=False, strict_map_key=False)
    sols = {s['index']: s for s in obj['solutions']}
    tbl = obj['library']['rows'][0]['library']['table']
    hits = [e for e in tbl if e['key']==[4096,4096,4096]]
    print(os.path.basename(p))
    for h in hits[:3]:
        print("   [4096^3] idx", h['index'], "speed", h['speed'], "->", sols[h['index']]['name'][:60])
    if not hits: print("   no 4096^3 key")
