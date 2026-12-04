import msgpack, glob, os, json
LIB = r"D:\Ai_Progs\rocm-sdk\bin\rocblas\library"
for p in sorted(glob.glob(os.path.join(LIB,"TensileLibrary_Type_HH*_gfx1010.dat"))):
    obj = msgpack.unpackb(open(p,'rb').read(), raw=False, strict_map_key=False)
    top = obj['library']
    r0 = top['rows'][0]['library']
    print(os.path.basename(p))
    print("   table keys:", list(r0.keys()))
    if 'distance' in r0: print("   distance:", json.dumps(r0['distance'])[:300])
    print("   row predicate:", json.dumps(top['rows'][0]['predicate'])[:120])
