import json, os, re, msgpack

SDK = r"D:\Ai_Progs\rocm-sdk\bin"
for label, p in [
    ("tuned", os.path.join(SDK, "rocblas", "library", "TensileLibrary_lazy_gfx1010.dat")),
    ("stock", os.path.join(SDK, "rocblas.stock", "library", "TensileLibrary_lazy_gfx1010.dat")),
]:
    o = msgpack.unpackb(open(p, "rb").read(), raw=False, strict_map_key=False)
    s = json.dumps(o)
    print("=" * 90)
    print(label, "json len", len(s))
    print("distinct type tags:", sorted(set(re.findall(r'"type": "(\w+)"', s))))
    i = s.find(".dat")
    print("--- context around first .dat ---")
    print(s[max(0, i - 1200):i + 150])
