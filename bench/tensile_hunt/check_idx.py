import msgpack, glob, os
LIB = r"D:\Ai_Progs\rocm-sdk\bin\rocblas\library"
want = {1077937125, 1077937124, 1077937096, 1077937097}
found = {}
for p in sorted(glob.glob(os.path.join(LIB,"*_gfx1010*.dat"))):
    try:
        obj = msgpack.unpackb(open(p,'rb').read(), raw=False, strict_map_key=False)
    except Exception as e:
        continue
    for s in obj.get('solutions',[]):
        if s.get('index') in want:
            found.setdefault(s['index'], []).append((os.path.basename(p), s['name'][:50]))
for k in sorted(want):
    print(k, "->", found.get(k, "NOT FOUND in any gfx1010 .dat"))
