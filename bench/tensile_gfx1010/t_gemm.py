"""Standalone rocBLAS GEMM throughput probe (ctypes, no build step).

One process = one configuration, because rocBLAS reads ROCBLAS_TENSILE_LIBPATH once.

    py -3.11 t_gemm.py --dll stock|tuned --libpath <dir>|default --compute f16|f32 --out f16|f32

Shapes follow ggml's cublas call convention: A = weights [K][M] (K contiguous),
transA=T, transB=N, so the Tensile family is l_Alik_Bljk, exactly like
ggml_cuda_mul_mat_cublas_impl.
"""
import argparse, ctypes, os, sys, time

SDK = r"D:\Ai_Progs\rocm-sdk\bin"
DLLS = {
    "stock": os.path.join(SDK, "rocblas.stock", "rocblas.dll"),
    "tuned": os.path.join(SDK, "rocblas.dll"),
}
HIP = os.path.join(SDK, "amdhip64_7.dll")

DT = {"f16_r": 150, "f32_r": 151, "bf16_r": 168, "i8_r": 160, "i32_r": 162}
OP = {"N": 111, "T": 112}
ALGO_STANDARD = 0


DEPS = ["amdhip64_7.dll", "libhipblaslt.dll", "hiprtc0716.dll", "rocm_kpack.dll", "origami.dll"]


def preload_deps():
    """ctypes' CDLL uses plain LoadLibraryW, so the SDK's sibling DLLs must already be
    resident before rocblas.dll can resolve its imports (the DLL's own directory is not
    searched without LOAD_WITH_ALTERED_SEARCH_PATH)."""
    for d in DEPS:
        p = os.path.join(SDK, d)
        if os.path.exists(p):
            try:
                ctypes.CDLL(p)
            except OSError:
                pass


def load(dll_key):
    preload_deps()
    target = DLLS.get(dll_key, dll_key)
    hip = ctypes.CDLL(HIP)
    hip.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    hip.hipMalloc.restype = ctypes.c_int
    hip.hipFree.argtypes = [ctypes.c_void_p]
    hip.hipFree.restype = ctypes.c_int
    hip.hipMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    hip.hipMemset.restype = ctypes.c_int
    hip.hipDeviceSynchronize.restype = ctypes.c_int
    hip.hipEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    hip.hipEventCreate.restype = ctypes.c_int
    hip.hipEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    hip.hipEventRecord.restype = ctypes.c_int
    hip.hipEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p]
    hip.hipEventElapsedTime.restype = ctypes.c_int
    hip.hipEventSynchronize.argtypes = [ctypes.c_void_p]
    hip.hipEventSynchronize.restype = ctypes.c_int

    rb = ctypes.CDLL(target)
    rb.rocblas_create_handle.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    rb.rocblas_create_handle.restype = ctypes.c_int
    rb.rocblas_destroy_handle.argtypes = [ctypes.c_void_p]
    rb.rocblas_get_version_string.argtypes = [ctypes.c_char_p, ctypes.c_int]
    rb.rocblas_get_version_string.restype = ctypes.c_int
    rb.rocblas_set_workspace.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    rb.rocblas_gemm_ex.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint32,
    ]
    rb.rocblas_gemm_ex.restype = ctypes.c_int
    rb.rocblas_gemm_strided_batched_ex.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_longlong,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_longlong,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_longlong,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_longlong,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint32,
    ]
    rb.rocblas_gemm_strided_batched_ex.restype = ctypes.c_int
    return hip, rb


class Buf:
    def __init__(self, hip, nbytes):
        self.p = ctypes.c_void_p()
        st = hip.hipMalloc(ctypes.byref(self.p), max(nbytes, 4))
        if st != 0:
            raise RuntimeError("hipMalloc(%d) failed: %d" % (nbytes, st))
        self.n = nbytes
        hip.hipMemset(self.p, 0, max(nbytes, 4))

    def free(self, hip):
        if self.p:
            hip.hipFree(self.p)
            self.p = None


SHAPES = [
    # name,            M,    N,     K,    batch, ta, tb
    ("prefill-n2048",  512,  2048,  2048, 1, "T", "N"),
    ("prefill-n8192",  512,  8192,  2048, 1, "T", "N"),
    ("prefill-n16384", 512,  16384, 2048, 1, "T", "N"),
    ("prefill-k16384", 512,  2048,  16384, 1, "T", "N"),
    ("decode-m1",        1,  2048,  2048, 1, "T", "N"),
    ("decode-m2",        2,  2048,  2048, 1, "T", "N"),
    ("decode-m4",        4,  2048,  2048, 1, "T", "N"),
    ("decode-m8",        8,  2048,  2048, 1, "T", "N"),
    ("attn-b8",        512,   512,   256, 8, "T", "N"),   # prior-art shape, broadcast A
    ("peak",          2048,  2048,  2048, 1, "T", "N"),   # square peak-throughput probe
]


def run(dll_key, libpath, compute, out_dt, reps, warmup, only=None, broadcast_a=True):
    if libpath and libpath.lower() not in ("default", ""):
        os.environ["ROCBLAS_TENSILE_LIBPATH"] = libpath
    hip, rb = load(dll_key)
    h = ctypes.c_void_p()
    st = rb.rocblas_create_handle(ctypes.byref(h))
    if st != 0:
        print("FATAL rocblas_create_handle -> %d" % st)
        return 2
    ver = ctypes.create_string_buffer(128)
    rb.rocblas_get_version_string(ver, 128)
    print("# dll=%s version=%s libpath=%s compute=%s out=%s"
          % (DLLS.get(dll_key, dll_key), ver.value.decode(errors="replace"), libpath or "default", compute, out_dt))

    in_sz = 2 if out_dt in ("f16_r", "bf16_r") else 4
    alpha = ctypes.c_uint16(0x3C00) if compute == "f16_r" else ctypes.c_float(1.0)
    if compute == "f16_r":
        alpha = ctypes.c_uint16(0x3C00)
    else:
        alpha = ctypes.c_float(1.0)
    beta = ctypes.c_uint16(0x0000) if compute == "f16_r" else ctypes.c_float(0.0)
    if compute == "f16_r":
        beta = ctypes.c_uint16(0x0000)
    else:
        beta = ctypes.c_float(0.0)

    print("%-16s %6s %6s %7s %5s %10s %10s" % ("shape", "M", "N", "K", "b", "ms", "TFLOPS"))
    results = {}
    for name, M, N, K, b, ta, tb in SHAPES:
        if only and only not in name:
            continue
        # column-major: op(A) is MxK, so A stored lda = K when ta=T (weights [K][M])
        lda = K if ta == "T" else M
        ldb = K if tb == "N" else N
        ldc = M
        nb = in_sz
        A = Buf(hip, lda * (M if ta == "T" else K) * nb)
        B = Buf(hip, ldb * (N if tb == "N" else K) * nb)
        C = Buf(hip, ldc * N * nb * (b if b > 1 else 1))
        sb = ldb * N * nb
        sa = 0 if (b > 1 and broadcast_a) else (lda * M * nb)
        sc = ldc * N * nb
        try:
            if b == 1:
                def call():
                    return rb.rocblas_gemm_ex(h, OP[ta], OP[tb], M, N, K,
                                              ctypes.byref(alpha), A.p, DT[out_dt], lda,
                                              B.p, DT[out_dt], ldb,
                                              ctypes.byref(beta), C.p, DT[out_dt], ldc,
                                              C.p, DT[out_dt], ldc,
                                              DT[compute], ALGO_STANDARD, 0, 0)
            else:
                def call():
                    return rb.rocblas_gemm_strided_batched_ex(
                        h, OP[ta], OP[tb], M, N, K,
                        ctypes.byref(alpha), A.p, DT[out_dt], lda, sa,
                        B.p, DT[out_dt], ldb, sb,
                        ctypes.byref(beta), C.p, DT[out_dt], ldc, sc,
                        C.p, DT[out_dt], ldc, sc, b,
                        DT[compute], ALGO_STANDARD, 0, 0)
            for _ in range(warmup):
                st = call()
            if st != 0:
                print("%-16s FAILED status=%d" % (name, st))
                continue
            hip.hipDeviceSynchronize()
            best = None
            for _ in range(reps):
                e0 = ctypes.c_void_p(); e1 = ctypes.c_void_p()
                hip.hipEventCreate(ctypes.byref(e0)); hip.hipEventCreate(ctypes.byref(e1))
                hip.hipEventRecord(e0, None)
                for _ in range(3):
                    call()
                hip.hipEventRecord(e1, None)
                hip.hipEventSynchronize(e1)
                ms = ctypes.c_float()
                hip.hipEventElapsedTime(ctypes.byref(ms), e0, e1)
                t = ms.value / 3.0
                best = t if best is None else min(best, t)
            tflops = 2.0 * M * N * K * b / (best * 1e-3) / 1e12
            print("%-16s %6d %6d %7d %5d %10.4f %10.3f" % (name, M, N, K, b, best, tflops))
            results[name] = (best, tflops)
        finally:
            A.free(hip); B.free(hip); C.free(hip)
    rb.rocblas_destroy_handle(h)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dll", default="stock")
    ap.add_argument("--libpath", default="default")
    ap.add_argument("--compute", default="f16_r")
    ap.add_argument("--out", default=None)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    out_dt = a.out or ("f16_r" if a.compute == "f16_r" else "f32_r")
    sys.exit(run(a.dll, a.libpath, a.compute, out_dt, a.reps, a.warmup, a.only))


if __name__ == "__main__":
    main()



