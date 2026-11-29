"""Canonical cuBLASLt test: descriptors -> heuristic -> matmul -> compare.

The third-party report claims cuBLASLt f16 silently returns SUCCESS with garbage
(relerr 45.8) under ZLUDA. Earlier ad-hoc calls returned INVALID_VALUE(7), so we
now use the canonical sequence (heuristic-selected algorithm, explicit workspace)
and test BOTH DLLs: the ZLUDA crate alias and the 544 MB NVIDIA vendor DLL that
torch loads from torch/lib.

Run under run-zluda.cmd. Prints SUMMARY and saves
bench/results/cublaslt_canonical.json.
"""

import ctypes
import json
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "bench" / "results" / "cublaslt_canonical.json"

CUDA_R_16F = 2
CUDA_R_32F = 0
CUBLAS_COMPUTE_16F = 64
CUBLAS_COMPUTE_32F = 68
PREF_MAX_WS = 0  # CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES


class Lt:
    def __init__(self, dll_path):
        self.path = dll_path
        self.lib = ctypes.WinDLL(dll_path)

    def fn(self, name, restype=ctypes.c_int):
        f = getattr(self.lib, name)
        f.restype = restype
        return f


def run_case(dll_name, dll_path, dtype_name, compute, scale_type, in_type):
    """Return dict with rc/err for one (dll, dtype, compute) combination."""
    res = {"dll": dll_name, "dtype": dtype_name, "compute": compute,
           "path": dll_path}
    try:
        L = Lt(dll_path)
        handle = ctypes.c_void_p()
        rc = L.fn("cublasLtCreate")(ctypes.byref(handle))
        res["rc_create"] = rc
        if rc != 0:
            return res

        M = N = K = 64
        dt = torch.float16 if dtype_name == "fp16" else torch.float32
        A = (torch.randn(M, K, dtype=dt) * 0.1)
        B = (torch.randn(K, N, dtype=dt) * 0.1)
        # column-major device buffers
        A_buf = A.t().contiguous().cuda()
        B_buf = B.t().contiguous().cuda()
        C_buf = torch.zeros((N, M), device="cuda", dtype=dt).t().contiguous()
        C_buf.zero_()
        ref = (A.double() @ B.double()).cuda()

        desc = ctypes.c_void_p()
        rc_desc = L.fn("cublasLtMatmulDescCreate")(ctypes.byref(desc), compute,
                                                  scale_type)
        ad = ctypes.c_void_p(); bd = ctypes.c_void_p(); cd = ctypes.c_void_p()
        rc_a = L.fn("cublasLtMatrixLayoutCreate")(ctypes.byref(ad), in_type,
                                                  M, K, M)
        rc_b = L.fn("cublasLtMatrixLayoutCreate")(ctypes.byref(bd), in_type,
                                                  K, N, K)
        rc_c = L.fn("cublasLtMatrixLayoutCreate")(ctypes.byref(cd), in_type,
                                                  M, N, M)
        res.update({"rc_desc": rc_desc, "rc_layouts": [rc_a, rc_b, rc_c]})

        alpha = (ctypes.c_float(1.0) if scale_type == CUDA_R_32F
                 else ctypes.c_uint16(0x3C00))
        beta = (ctypes.c_float(0.0) if scale_type == CUDA_R_32F
                else ctypes.c_uint16(0x0000))

        # canonical: preference + heuristic algorithm
        pref = ctypes.c_void_p()
        rc_pref = L.fn("cublasLtMatmulPreferenceCreate")(ctypes.byref(pref))
        ws = ctypes.c_size_t(32 * 1024 * 1024)
        rc_set = L.fn("cublasLtMatmulPreferenceSetAttribute")(
            pref, PREF_MAX_WS, ctypes.byref(ws), ctypes.sizeof(ws))
        # cublasLtMatmulHeuristicResult_t: keep a generous opaque buffer and read
        # the workspace size conservatively (0 when uncertain).
        class Heur(ctypes.Structure):
            _fields_ = [("opaque", ctypes.c_uint8 * 256)]

        heur = Heur()
        returned = ctypes.c_int(0)
        rc_heur = L.fn("cublasLtMatmulAlgoGetHeuristic")(
            handle, desc, ad, bd, cd, cd, pref, 1, ctypes.byref(heur),
            ctypes.byref(returned))
        res.update({"rc_pref": rc_pref, "rc_pref_set": rc_set,
                    "rc_heur": rc_heur, "returned": returned.value})
        if rc_heur != 0 or returned.value < 1:
            return res

        matmul = L.fn("cublasLtMatmul")
        ws_bytes = 32 * 1024 * 1024
        workspace = torch.empty(ws_bytes, device="cuda", dtype=torch.uint8)
        rc_mm = matmul(handle, desc, ctypes.byref(alpha),
                       ctypes.c_void_p(A_buf.data_ptr()), ad,
                       ctypes.c_void_p(B_buf.data_ptr()), bd,
                       ctypes.byref(beta),
                       ctypes.c_void_p(C_buf.data_ptr()), cd,
                       ctypes.c_void_p(C_buf.data_ptr()), cd,
                       ctypes.byref(heur), ctypes.c_void_p(workspace.data_ptr()),
                       ws_bytes, ctypes.c_void_p(0))
        torch.cuda.synchronize()
        got = C_buf.t().double()
        rel = float((got - ref).abs().max() / (ref.abs().max() + 1e-12))
        res.update({"rc_matmul": rc_mm, "relerr": round(rel, 5),
                    "max_abs": round(float((got - ref).abs().max()), 5),
                    "finite": bool(torch.isfinite(got).all())})
    except Exception as exc:  # noqa: BLE001
        res["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    return res


def main():
    torch.cuda.set_per_process_memory_fraction(0.6)
    vendor = os.path.join(os.path.dirname(torch.__file__), "lib",
                          "cublasLt64_11.dll")
    targets = [("zluda-alias", "cublasLt64_11.dll")]
    if os.path.exists(vendor):
        targets.append(("nvidia-vendor-544mb", vendor))
    rows = []
    for name, path in targets:
        for dt in ("fp16", "fp32"):
            if dt == "fp16":
                variants = [("f16c16", CUBLAS_COMPUTE_16F, CUDA_R_16F, CUDA_R_16F),
                            ("f16c32", CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F)]
            else:
                variants = [("f32c32", CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_32F)]
            for tag, compute, scale, in_type in variants:
                row = run_case(name, path, dt, compute, scale, in_type)
                row["variant"] = tag
                rows.append(row)
                print(json.dumps(row, default=str), flush=True)
    bad = [r for r in rows if r.get("rc_matmul") == 0 and r.get("relerr", 1) > 0.05]
    ok = [r for r in rows if r.get("rc_matmul") == 0 and r.get("relerr", 1) <= 0.05]
    verdict = ("SILENT_GARBAGE" if bad else
               ("OK" if ok and len(ok) == len([r for r in rows
                                               if "rc_matmul" in r]) else "INCONCLUSIVE"))
    print(f"SUMMARY {verdict}: silent_garbage={len(bad)} ok={len(ok)} "
          f"cases={len(rows)}", flush=True)
    OUT.write_text(json.dumps({"rows": rows, "verdict": verdict,
                               "silent_bad": len(bad), "ok": len(ok)}, indent=1),
                   encoding="utf-8")
    print("report:", OUT, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
