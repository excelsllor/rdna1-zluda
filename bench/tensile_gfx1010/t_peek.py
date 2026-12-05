import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tensile_hunt"))
import tensile_common as TC

p = os.path.join(r"D:\Ai_Progs\rocm-sdk\bin\rocblas\library",
                 "TensileLibrary_Type_HH_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1010.dat")
sols, tbl, dist = TC.load_tsl(p)
print("entry keys:", sorted(tbl[0].keys()))
e = tbl[0]
for k, v in e.items():
    print("  %s = %s" % (k, str(v)[:120]))
print("sol keys:", sorted(next(iter(sols.values())).keys()))
print("first solution:", {k: str(v)[:80] for k, v in next(iter(sols.values())).items()})
print("index types:", [type(k).__name__ for k in list(sols)[:3]], list(sols)[:3])
