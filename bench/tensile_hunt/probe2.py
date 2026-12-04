import msgpack, json
p = r"D:\Ai_Progs\rocm-sdk\bin\rocblas\library\TensileLibrary_Type_HH_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1010.dat"
obj = msgpack.unpackb(open(p,'rb').read(), raw=False, strict_map_key=False)
print("=== solution[0] ===")
print(json.dumps(obj['solutions'][0], indent=1)[:2000])
print("=== solution[1] ===")
print(json.dumps(obj['solutions'][1], indent=1)[:1200])
print("=== library tree ===")
print(json.dumps(obj['library'], indent=1)[:4000])
