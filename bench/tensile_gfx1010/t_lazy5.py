import json, os, re, msgpack

SDK = r"D:\Ai_Progs\rocm-sdk\bin"


def walk(o, out, predchain):
    if isinstance(o, dict):
        t = o.get("type")
        if t == "Placeholder":
            out.append((list(predchain), o))
            return
        if t == "Problem" and "rows" in o:
            for r in o["rows"]:
                pr = r.get("predicate", {})
                walk(r.get("library"), out, predchain + [(pr.get("type"), pr.get("value"))])
            return
        for k, v in o.items():
            walk(v, out, predchain)
    elif isinstance(o, list):
        for v in o:
            walk(v, out, predchain)


for label, p in [
    ("tuned(5.1.1)", os.path.join(SDK, "rocblas", "library", "TensileLibrary_lazy_gfx1010.dat")),
    ("stock(5.7.0)", os.path.join(SDK, "rocblas.stock", "library", "TensileLibrary_lazy_gfx1010.dat")),
]:
    o = msgpack.unpackb(open(p, "rb").read(), raw=False, strict_map_key=False)
    out = []
    walk(o["library"], out, [])
    print("=" * 100)
    print(label, ": %d placeholder leaves" % len(out))
    if out:
        print("  sample leaf:", json.dumps(out[0][1])[:400])
    names = sorted({json.dumps(x[1]) for x in out})
    for n in names[:20]:
        print("   ", n[:200])
