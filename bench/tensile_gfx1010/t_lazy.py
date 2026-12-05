"""Inspect TensileLibrary_lazy_*.dat: what each library offers per arch, and schema compatibility
between the 5.1.1-tuned pack and the 5.7.0 stock pack."""
import glob, os, pprint, msgpack

SDK = r"D:\Ai_Progs\rocm-sdk\bin"
DIRS = {
    "tuned(5.1.1)": os.path.join(SDK, "rocblas", "library"),
    "stock(5.7.0)": os.path.join(SDK, "rocblas.stock", "library"),
    "pre-m1": os.path.join(SDK, "rocblas", "library.pre-m1"),
}


def show(path):
    obj = msgpack.unpackb(open(path, "rb").read(), raw=False, strict_map_key=False)
    print("== %s  (%d bytes)" % (path, os.path.getsize(path)))
    print("   top keys:", sorted(obj.keys()))
    for k in sorted(obj.keys()):
        v = obj[k]
        if isinstance(v, dict):
            print("   %s: dict keys=%s" % (k, sorted(v.keys())[:12]))
    return obj


def dig(obj):
    # typical layout: {"TensileLibrary": {"architecture": [...], "library": {...}}} or {"library":{...}}
    def walk(o, depth=0, prefix=""):
        if depth > 3:
            return
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(v, (dict, list)):
                    n = len(v)
                    print("   %s%s: %s[%d]" % ("  " * depth, k, type(v).__name__, n))
                    walk(v, depth + 1)
                else:
                    sv = str(v)
                    print("   %s%s = %s" % ("  " * depth, k, sv[:100]))
        elif isinstance(o, list):
            if o and isinstance(o[0], (dict, list)):
                print("   %s[0] of %d:" % ("  " * depth, len(o)))
                walk(o[0], depth + 1)

    walk(obj)


for label, d in DIRS.items():
    print("#" * 90)
    print("#", label, d)
    for p in sorted(glob.glob(os.path.join(d, "TensileLibrary_lazy_gfx1010.dat"))):
        o = show(p)
        dig(o)
