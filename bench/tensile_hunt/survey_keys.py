import msgpack, glob, os, re, collections
LIB = r"D:\Ai_Progs\rocm-sdk\bin\rocblas\library"
FAM = {
 'HH  (f16 compute)': 'TensileLibrary_Type_HH_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1010.dat',
 'HPA (f32 compute)': 'TensileLibrary_Type_HH_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1010.dat',
}
def load(f):
    obj = msgpack.unpackb(open(os.path.join(LIB,f),'rb').read(), raw=False, strict_map_key=False)
    return obj, {s['index']:s for s in obj['solutions']}, obj['library']['rows'][0]['library']['table']

for label,f in FAM.items():
    obj,sols,tbl = load(f)
    print("="*90); print(label, " solutions:", len(sols), " keys:", len(tbl), " distinct keys:", len({tuple(e['key']) for e in tbl}))
    ks = sorted({tuple(e['key']) for e in tbl})
    print("  M,N distinct:", sorted({k[0] for k in ks})[:20], "...")
    print("  K distinct:", sorted({k[2] for k in ks}))
    # keys with K==256 and M,N near 512
    near = [k for k in ks if k[2]==256 and 256<=k[0]<=1024 and 256<=k[1]<=1024]
    print(f"  keys with K=256 and 256<=M,N<=1024: {len(near)}")
    print("   ", near[:40])
    near2 = [k for k in ks if 448<=k[0]<=768 and 448<=k[1]<=768]
    print(f"  keys with 448<=M,N<=768 (any K): {len(near2)}")
    print("   ", near2[:40])
