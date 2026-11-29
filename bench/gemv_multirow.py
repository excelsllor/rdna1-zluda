"""Multi-row Triton GEMV check (speculative decode M=3..15).

The base kernel supports power-of-two M only; zluda_ops.gemv.linear now pads
other M up to the next power of two (and only for the K-heavy matrices where
that wins, e.g. down_proj K=4864). This script validates correctness vs rocBLAS
and measures both paths. Saves bench/results/gemv_multirow.json.

Run under run-zluda.cmd:
  venv\\Scripts\\python.exe bench\\gemv_multirow.py
"""

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.common import save_report  # noqa: E402

ROWS = []


def bench(fn, n=10):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1e6


def main():
    if not torch.cuda.is_available():
        print("CUDA/ZLUDA device is not available")
        return 1
    torch.cuda.set_per_process_memory_fraction(0.6)
    from zluda_ops import gemv as G

    torch.manual_seed(0)
    ok = True
    for n_, k_ in ((896, 4864), (4864, 896), (896, 896)):
        w = torch.randn(n_, k_, device="cuda", dtype=torch.float16) * 0.05
        for m in (3, 5, 6, 7, 10, 15):
            x = torch.randn(m, k_, device="cuda", dtype=torch.float16)
            ref = torch.nn.functional.linear(x, w)
            out = G.linear(x, w, None, accurate=True)
            row = {"n": n_, "k": k_, "m": m, "padded_path": out is not None}
            if out is not None:
                err = float((out.float() - ref.float()).abs().max())
                triton_us = bench(lambda: G.linear(x, w, None, accurate=True))
                rocblas_us = bench(lambda: torch.nn.functional.linear(x, w))
                row.update({"err": round(err, 5), "triton_us": round(triton_us, 1),
                            "rocblas_us": round(rocblas_us, 1),
                            "speedup": round(rocblas_us / triton_us, 2)})
                ok = ok and err < 0.05
            else:
                rocblas_us = bench(lambda: torch.nn.functional.linear(x, w))
                row.update({"fallback_us": round(rocblas_us, 1)})
            ROWS.append(row)
            print(row, flush=True)
    print(f"SUMMARY {'PASS' if ok else 'FAIL'} ({len(ROWS)} cases)", flush=True)
    save_report("gemv_multirow", {"rows": ROWS, "ok": ok})
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
