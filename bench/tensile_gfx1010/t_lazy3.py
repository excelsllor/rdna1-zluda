import os, msgpack

SDK = r"D:\Ai_Progs\rocm-sdk\bin"


def collect(o, path, out):
    if isinstance(o, dict):
        if o.get("type") == "Problem" and "rows" in o:
            for r in o["rows"]:
                pred = r.get("predicate", {})
                collect(r.get("library"), path + [(pred.get("type"), pred.get("value"))], out)
            return
        for k, v in o.items():
            if isinstance(v, (dict, list)):
                collect(v, path, out)
            elif isinstance(v, str) and v.endswith(".dat"):
                out.append((path[:], v))
    elif isinstance(o, list):
        for v in o:
            collect(v, path, out)


def short(pred):
    t, v = pred
    if t in ("TypesEqual",):
        return "Types=%s" % (v,)
    if t in ("And", "Or"):
        return "%s(...)" % t
    if t == "TruePred":
        return "True"
    if t == "AMDGPU":
        return "gfx=%s" % (v.get("value") if isinstance(v, dict) else v)
    return "%s:%s" % (t, str(v)[:60])


for label, p in [
    ("tuned(5.1.1)", os.path.join(SDK, "rocblas", "library", "TensileLibrary_lazy_gfx1010.dat")),
    ("stock(5.7.0)", os.path.join(SDK, "rocblas.stock", "library", "TensileLibrary_lazy_gfx1010.dat")),
]:
    obj = msgpack.unpackb(open(p, "rb").read(), raw=False, strict_map_key=False)
    out = []
    collect(obj["library"], [], out)
    print("=" * 100)
    print(label, "-> %d type-library entries" % len(out))
    seen = {}
    for path, f in out:
        key = tuple(short(x) for x in path)
        seen.setdefault(key, []).append(f)
    for key, files in seen.items():
        print("  predicate chain: %s" % (" / ".join(key),))
        for f in sorted(files):
            print("      %s" % f)
