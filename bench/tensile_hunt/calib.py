import msgpack, glob, os
LIB = r"D:\Ai_Progs\rocm-sdk\bin\rocblas\library"
keys = ([1024,1024,1024],[2048,2048,2048],[4096,4096,4096])
for p in sorted(glob.glob(os.path.join(LIB,"TensileLibrary_Type_*gfx1010.dat"))):
    b=os.path.basename(p)
    if 'SS_' not in b and 'HH' not in b: continue
    obj = msgpack.unpackb(open(p,'rb').read(), raw=False, strict_map_key=False)
    tbl = obj['library']['rows'][0]['library']['table']
    out=[]
    for k in keys:
        hs=[e['speed'] for e in tbl if e['key']==list(k)]
        out.append(f"{k[0]}={max(hs) if hs else None}")
    print(f"{b[18:60]:42s} " + "  ".join(out))
