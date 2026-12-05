"""Inventory of the two Tensile libraries on disk + rocBLAS DLL strings."""
import glob, os, re, sys, collections
import msgpack

SDK = r"D:\Ai_Progs\rocm-sdk\bin"
LIBS = {
    "bin\\rocblas\\library":        os.path.join(SDK, "rocblas", "library"),
    "bin\\rocblas.stock\\library":  os.path.join(SDK, "rocblas.stock", "library"),
    "bin\\rocblas\\library.pre-m1": os.path.join(SDK, "rocblas", "library.pre-m1"),
    "bin\\rocblas\\library.pre-bf16": os.path.join(SDK, "rocblas", "library.pre-bf16"),
}


def summarize_dat(path):
    data = open(path, "rb").read()
    obj = msgpack.unpackb(data, raw=False, strict_map_key=False)
    out = {"size": len(data)}
    lib = obj.get("library")
    if isinstance(lib, dict):
        arch = lib.get("architecture")
        if isinstance(arch, list):
            arch = "".join(chr(c) for c in arch if isinstance(c, int))
        out["arch"] = arch
        out["problems"] = lib.get("problemType") and {k: v for k, v in lib["problemType"].items()}
        rows = lib.get("rows")
        if rows:
            inner = rows[0].get("library", {})
            out["distance"] = inner.get("distance")
            tbl = inner.get("table") or []
            out["nkeys"] = len(tbl)
            keys = [e["key"] for e in tbl if isinstance(e, dict) and "key" in e]
            out["m_values"] = sorted({k[0] for k in keys})
            out["n_values"] = sorted({k[1] for k in keys})
            out["k_values"] = sorted({k[2] for k in keys})
            sp = [e.get("speed", 0) for e in tbl if isinstance(e, dict)]
            out["speed_max"] = max(sp) if sp else None
    sols = obj.get("solutions") or []
    out["nsolutions"] = len(sols)
    if sols:
        out["sample_solution"] = sols[0].get("name")
    return out


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    for label, d in LIBS.items():
        if only and only not in label:
            continue
        print("=" * 100)
        print(label, d)
        dats = sorted(glob.glob(os.path.join(d, "*.dat")))
        print("dats:", len(dats))
        agg = collections.Counter()
        for p in dats:
            name = os.path.basename(p)
            m = re.match(r"TensileLibrary_Type_(\w+?)_(?:HPA_)?Contraction_l_(\w+)_Cijk_Dijk(?:_fallback)?(?:_gfx(\d+))?\.dat$", name)
            kind = (m.group(1), m.group(2), "fallback" if "_fallback" in name else "tuned") if m else ("lazy" if "lazy" in name else "?", "?", "?")
            agg[kind] += 1
        for k, v in sorted(agg.items()):
            print("   %-40s %d" % ("/".join(k), v))
        # details for gfx1010 tuned families of interest
        for p in dats:
            name = os.path.basename(p)
            if "lazy" in name:
                print("   -- %s" % name)
                s = summarize_dat(p)
                print("      size=%d arch=%s nsol=%d" % (s["size"], s.get("arch"), s.get("nsolutions")))
                continue
            if not re.search(r"(HH|SS|BB_HPA)".replace("|", "|"), name):
                continue
            if "gfx1010" not in name and "fallback" not in name:
                continue
            try:
                s = summarize_dat(p)
            except Exception as e:
                print("   !! %s: %s" % (name, e))
                continue
            print("   -- %s" % name)
            print("      size=%d arch=%s nsol=%d keys=%s dist=%s speedmax=%s"
                  % (s["size"], s.get("arch"), s.get("nsolutions"), s.get("nkeys"),
                     s.get("distance"), s.get("speed_max")))
            if "m_values" in s:
                print("      M=%s" % (s["m_values"][:14],))
                print("      N=%s" % (s["n_values"][:14],))
                print("      K=%s" % (s["k_values"][:14],))


if __name__ == "__main__":
    main()
