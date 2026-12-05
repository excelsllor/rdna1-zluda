import ctypes, os

SDK = r"D:\Ai_Progs\rocm-sdk\bin"
os.environ["PATH"] = SDK + os.pathsep + os.path.join(SDK, "rocblas.stock") + os.pathsep + os.environ["PATH"]

TARGET = os.path.join(SDK, "rocblas.stock", "rocblas.dll")
CAND = ["amdhip64_7.dll", "hipblas.dll", "libhipblaslt.dll", "hiprtc0716.dll",
        "rocm_kpack.dll", "origami.dll", "MIOpen.dll"]

print("loading target alone:")
try:
    ctypes.CDLL(TARGET)
    print("  OK")
except OSError as e:
    print("  FAIL:", e)

for c in CAND:
    p = os.path.join(SDK, c)
    if not os.path.exists(p):
        continue
    try:
        ctypes.CDLL(p)
        print("  dep %-20s loaded" % c)
    except OSError as e:
        print("  dep %-20s FAIL %s" % (c, e))

print("retry target after deps:")
try:
    h = ctypes.CDLL(TARGET)
    print("  OK")
    b = ctypes.create_string_buffer(128)
    h.rocblas_get_version_string(b, 128)
    print("  version:", b.value.decode())
except OSError as e:
    print("  FAIL:", e)
