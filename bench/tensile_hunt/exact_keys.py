import msgpack, glob, os
LIB = r"D:\Ai_Progs\rocm-sdk\bin\rocblas\library"
qs = [[512,512,256],[256,512,512],[512,512,512],[256,512,256],[512,256,256],[1024,512,256],[512,512,128]]
files = ["TensileLibrary_Type_HH_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1010.dat",
         "TensileLibrary_Type_HH_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1010.dat"]
for f in files:
    p=os.path.join(LIB,f)
    obj = msgpack.unpackb(open(p,'rb').read(), raw=False, strict_map_key=False)
    sols={s['index']:s for s in obj['solutions']}
    tbl = obj['library']['rows'][0]['library']['table']
    keys = [e['key'] for e in tbl]
    print("==",f[21:-16], " entries:",len(tbl))
    for q in qs:
        hits=[e for e in tbl if e['key']==q]
        if hits:
            best=max(hits,key=lambda e:e['speed'])
            print(f"   {q}: FOUND idx={best['index']} speed={best['speed']}  {sols[best['index']]['name'][:70]}")
        else:
            print(f"   {q}: absent")
