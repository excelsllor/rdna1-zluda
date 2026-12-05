import glob, json, os, msgpack

SDK = r"D:\Ai_Progs\rocm-sdk\bin"
for label, p in [
    ("tuned(5.1.1)", os.path.join(SDK, "rocblas", "library", "TensileLibrary_lazy_gfx1010.dat")),
    ("stock(5.7.0)", os.path.join(SDK, "rocblas.stock", "library", "TensileLibrary_lazy_gfx1010.dat")),
]:
    obj = msgpack.unpackb(open(p, "rb").read(), raw=False, strict_map_key=False)
    print("=" * 100)
    print(label, p)
    lib = obj["library"]
    print("type:", lib["type"])
    for i, row in enumerate(lib["rows"]):
        print(" row %d predicate:" % i, json.dumps(row["predicate"])[:300])
        inner = row["library"]
        print("   inner keys:", sorted(inner.keys())[:6])
        for k, v in inner.items():
            if k in ("rows",):
                print("   rows:", len(v))
                continue
            s = json.dumps(v)
            print("   %s = %s" % (k, s[:400]))
