"""Numeric check: does the tuned Tensile library produce the same GEMM answers as the fallback one?

Two tests per configuration:
  1. ones: A = 1, B = 1  ->  C must be exactly K (exact in fp16 for K <= 2048).
  2. random: A, B ~ U(-1,1) at a small shape, compared against a float64 CPU reference.
"""
import ctypes, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t_gemm as G

import numpy as np

SDK = G.SDK
HIP = G.HIP


def run(dll_key, libpath, compute, out_dt):
    if libpath and libpath != "default":
        os.environ["ROCBLAS_TENSILE_LIBPATH"] = libpath
    hip, rb = G.load(dll_key)
    hip.hipMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    hip.hipMemcpy.restype = ctypes.c_int
    h = ctypes.c_void_p()
    assert rb.rocblas_create_handle(ctypes.byref(h)) == 0
    ver = ctypes.create_string_buffer(128)
    rb.rocblas_get_version_string(ver, 128)
    print("# dll=%s lib=%s compute=%s out=%s"
          % (os.path.basename(os.path.dirname(G.DLLS[dll_key])), libpath, compute, out_dt))

    alpha = ctypes.c_uint16(0x3C00) if compute == "f16_r" else ctypes.c_float(1.0)
    beta = ctypes.c_uint16(0x0000) if compute == "f16_r" else ctypes.c_float(0.0)
    np_dt = np.float16 if out_dt == "f16_r" else np.float32
    nb = np.dtype(np_dt).itemsize

    def gemm(M, N, K, A, B):
        lda, ldb, ldc = K, K, M
        devA = G.Buf(hip, A.nbytes)
        devB = G.Buf(hip, B.nbytes)
        devC = G.Buf(hip, M * N * nb)
        hip.hipMemcpy(devA.p, A.ctypes.data, A.nbytes, 1)
        hip.hipMemcpy(devB.p, B.ctypes.data, B.nbytes, 1)
        st = rb.rocblas_gemm_ex(h, G.OP["T"], G.OP["N"], M, N, K,
                                ctypes.byref(alpha), devA.p, G.DT[out_dt], lda,
                                devB.p, G.DT[out_dt], ldb,
                                ctypes.byref(beta), devC.p, G.DT[out_dt], ldc,
                                devC.p, G.DT[out_dt], ldc,
                                G.DT[compute], 0, 0, 0)
        out = np.empty((M, N), dtype=np_dt, order="F")
        hip.hipMemcpy(out.ctypes.data, devC.p, out.nbytes, 2)
        devA.free(hip); devB.free(hip); devC.free(hip)
        return st, out

    # 1) all-ones: every element of C must be exactly K
    for (M, N, K) in [(512, 2048, 2048), (512, 8192, 2048)]:
        A = np.asfortranarray(np.ones((K, M), dtype=np_dt))
        B = np.asfortranarray(np.ones((K, N), dtype=np_dt))
        st, C = gemm(M, N, K, A, B)
        print("  ones  %4d x %5d x %5d  st=%d  min=%.4f max=%.4f  (expect %d) %s"
              % (M, N, K, st, C.min(), C.max(), K,
                 "OK" if st == 0 and abs(float(C.min()) - K) < 1e-3 and abs(float(C.max()) - K) < 1e-3 else "*** MISMATCH ***"))

    # 2) random vs float64 CPU reference
    rng = np.random.default_rng(1234)
    M, N, K = 128, 256, 256
    A = np.asfortranarray(rng.uniform(-1, 1, (K, M)).astype(np_dt))
    B = np.asfortranarray(rng.uniform(-1, 1, (K, N)).astype(np_dt))
    st, C = gemm(M, N, K, A, B)
    ref = A.astype(np.float64).T @ B.astype(np.float64)
    err = np.abs(C.astype(np.float64) - ref)
    rel = err.max() / (np.abs(ref).max() + 1e-30)
    print("  rand  %4d x %5d x %5d  st=%d  max_abs=%.5f  max_rel=%.3e  %s"
          % (M, N, K, st, err.max(), rel, "OK" if st == 0 and rel < 5e-2 else "*** OUT OF TOLERANCE ***"))
    rb.rocblas_destroy_handle(h)


if __name__ == "__main__":
    dll = sys.argv[1] if len(sys.argv) > 1 else "stock"
    lp = sys.argv[2] if len(sys.argv) > 2 else "default"
    run(dll, lp, "f16_r", "f16_r")
    run(dll, lp, "f32_r", "f32_r")


