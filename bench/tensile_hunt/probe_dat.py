import msgpack, sys, json, io
p = r"D:\Ai_Progs\rocm-sdk\bin\rocblas\library\TensileLibrary_Type_HH_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1010.dat"
data = open(p,'rb').read()
print("size", len(data))
obj = msgpack.unpackb(data, raw=False, strict_map_key=False)
print("top keys", list(obj.keys()))
def walk(o, path="", depth=0):
    if depth > 2: return
    if isinstance(o, dict):
        for k,v in o.items():
            print("  "*depth, path+"/"+str(k), type(v).__name__, (len(v) if hasattr(v,'__len__') else v) if not isinstance(v,(str,int,float)) else repr(v)[:80])
            walk(v, path+"/"+str(k), depth+1)
walk(obj)
