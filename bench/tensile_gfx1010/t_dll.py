"""Versions of both rocBLAS DLLs + strings that reveal the default Tensile lib search path."""
import ctypes, os, re

SDK = r"D:\Ai_Progs\rocm-sdk\bin"
DLLS = {
    "bin\\rocblas.dll": os.path.join(SDK, "rocblas.dll"),
    "bin\\rocblas.stock\\rocblas.dll": os.path.join(SDK, "rocblas.stock", "rocblas.dll"),
}

os.environ["PATH"] = SDK + ";" + os.environ["PATH"] + ";" + os.path.join(SDK, "rocblas.stock")

for label, p in DLLS.items():
    print("=" * 90)
    print(label, os.path.getsize(p))
    try:
        d = ctypes.CDLL(p)
        buf = ctypes.create_string_buffer(128)
        d.rocblas_get_version_string(buf, 128)
        print("  version:", buf.value.decode())
    except Exception as e:
        print("  LOAD FAILED:", e)

print()
print("=" * 90)
print("strings: Tensile library path / arch hints")
PAT = [b"rocblas/library", b"rocblas\\\\library", b"TENSILE_LIBPATH", b"TensileLibrary_lazy",
       b"xnack", b"Kernels.so-000", b"library/", b"BUILT_FOR", b"gfx1010"]
for label, p in DLLS.items():
    print("-" * 90)
    print(label)
    data = open(p, "rb").read()
    for pat in PAT:
        hits = []
        idx = 0
        while True:
            i = data.find(pat, idx)
            if i < 0:
                break
            hits.append(i)
            idx = i + 1
            if len(hits) > 40:
                break
        print("  %-24s %d hits" % (pat.decode(errors="replace"), len(hits)))
        for i in hits[:6]:
            seg = data[max(0, i - 90):i + 130]
            s = "".join(chr(c) if 32 <= c < 127 else "." for c in seg)
            print("      @%08x %s" % (i, s))
