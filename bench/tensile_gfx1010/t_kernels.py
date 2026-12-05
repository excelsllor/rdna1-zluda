"""Static: what each gfx1010 Tensile .dat offers and which solution it picks per shape."""
import collections, msgpack, os

SDK = r"D:\Ai_Progs\rocm-sdk\bin"
TUNED = os.path.join(SDK, "rocblas", "library")
STOCK = os.path.join(SDK, "rocblas.stock", "library")

DATSETS = [
    ("stock", STOCK, "Type_HH_Contraction_l_Alik_Bljk_Cijk_Dijk_fallback_gfx1010.dat"),
    ("stock", STOCK, "Type_HH_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_fallback_gfx1010.dat"),
    ("stock", STOCK, "Type_SS_Contraction_l_Alik_Bljk_Cijk_Dijk_fallback_gfx1010.dat"),
    ("stock", STOCK, "Type_BB_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_fallback_gfx1010.dat"),
    ("tuned", TUNED, "Type_HH_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1010.dat"),
    ("tuned", TUNED, "Type_HH_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1010.dat"),
    ("tuned", TUNED, "Type_SS_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1010.dat"),
    ("tuned", TUNED, "Type_BB_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1010.dat"),
    ("tuned", TUNED, "Type_HH_Contraction_l_Alik_Bljk_Cijk_Dijk_fallback.dat"),
    ("tuned", TUNED, "Type_HH_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_fallback.dat"),
    ("tuned", TUNED, "Type_SS_Contraction_l_Alik_Bljk_Cijk_Dijk_fallback.dat"),
]

QUERIES = [(512, 2048, 2048), (512, 8192, 2048), (512, 16384, 2048), (1, 2048, 2048), (8, 2048, 2048), (2048, 2048, 2048)]


def load(p):
    obj = msgpack.unpackb(open(p, "rb").read(), raw=False, strict_map_key=False)
    sols = {s["index"]: s for s in obj.get("solutions") or []}
    rows = (obj.get("library") or {}).get("rows") or []
    tbl, dist = None, None
    if rows:
        inner = rows[0].get("library") or {}
        dist = inner.get("distance")
        tbl = inner.get("table")
    return sols, tbl, dist


def mt(name):
    s = name.split("_MT")[1].split("_")[0] if "_MT" in name else "?"
    return s


def main():
    for tag, d, fn in DATSETS:
        p = os.path.join(d, "TensileLibrary_" + fn)
        label = "%s/%s" % (tag, fn.replace("Type_", "").replace("Contraction_l_Alik_Bljk_Cijk_Dijk", ""))
        print("=" * 112)
        if not os.path.exists(p):
            print("%-52s MISSING on disk" % label)
            continue
        sols, tbl, dist = load(p)
        print("%s" % label)
        print("  solutions=%d  benchmark points=%s  distance=%s  size=%d"
              % (len(sols), len(tbl) if tbl is not None else "NONE", dist, os.path.getsize(p)))
        if not sols:
            print("  (no solutions -> not selectable)")
            continue
        mts = collections.Counter(mt(s["name"]) for s in sols.values())
        print("  macro tiles: %s" % (sorted(mts.items(), key=lambda kv: -kv[1])[:10],))
        if not tbl:
            print("  (no table -> cannot match a problem: never selected)")
            continue
        mvals = sorted({e["key"][0] for e in tbl})
        nvals = sorted({e["key"][1] for e in tbl})
        kvals = sorted({e["key"][2] for e in tbl})
        print("  keys: %d   M[:12]=%s  N[:12]=%s  K[:12]=%s" % (len(tbl), mvals[:12], nvals[:12], kvals[:12]))
        for q in QUERIES:
            best, bd = None, None
            for e in tbl:
                k = e["key"]
                dd = (k[0] - q[0]) ** 2 + (k[1] - q[1]) ** 2 + (k[2] - q[2]) ** 2
                if best is None or dd < bd or (dd == bd and e.get("speed", 0) > best.get("speed", 0)):
                    best, bd = e, dd
            s = sols.get(best["index"]) or {}
            print("  Q %-18s -> key %-18s d2=%-10d sol %-12s MT%-12s speed=%s"
                  % (str(q), str(tuple(best["key"])), bd, best["index"], mt(s.get("name", "?")), best.get("speed")))
            if q in ((512, 2048, 2048), (1, 2048, 2048)):
                print("      %s" % s.get("name", "?"))


main()

