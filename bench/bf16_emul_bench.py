"""Benchmark bf16 GEMM: native path vs fp32-emulated path (opt-in patch).

Runs the same `a @ b` expression with zluda_ops.bf16_emul installed/uninstalled,
checks numerical agreement and saves bench/results/bf16_emul.json.
"""

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, r"G:\zluda")
import zluda_ops.auto  # noqa: E402,F401
from zluda_ops import bf16_emul  # noqa: E402

OUT = Path(r"G:\zluda\bench\results\bf16_emul.json")
ROWS = []


def bench(fn, warm=10, n=20):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n


def main():
    torch.manual_seed(0)
    ok = True
    for size in (1024, 2048, 4096, 8192):
        a = torch.randn(size, size, device="cuda", dtype=torch.bfloat16) * 0.05
        b = torch.randn(size, size, device="cuda", dtype=torch.bfloat16) * 0.05
        ref = (a.float() @ b.float())

        bf16_emul.uninstall()
        native = a @ b
        tn = bench(lambda: a @ b)

        bf16_emul.install()
        before = bf16_emul.stats()["calls"]
        emul = a @ b
        te = bench(lambda: a @ b)
        interceptions = bf16_emul.stats()["calls"] - before
        bf16_emul.uninstall()

        flops = 2.0 * size ** 3
        rel_native = float((native.float() - ref).abs().max() / ref.abs().max())
        rel_emul = float((emul.float() - ref).abs().max() / ref.abs().max())
        agree = float((native.float() - emul.float()).abs().max() / ref.abs().max())
        row = {
            "size": size,
            "native_tf": round(flops / tn / 1e12, 2),
            "emul_tf": round(flops / te / 1e12, 2),
            "speedup": round(tn / te, 2),
            "rel_native": round(rel_native, 5),
            "rel_emul": round(rel_emul, 5),
            "rel_native_vs_emul": round(agree, 5),
            "interceptions": interceptions,
        }
        ROWS.append(row)
        ok = ok and agree < 5e-2 and row["speedup"] >= 0.95 and interceptions > 0
        print(row, flush=True)
    print(f"SUMMARY {'PASS' if ok else 'FAIL'} ({len(ROWS)} sizes)", flush=True)
    OUT.write_text(json.dumps({"rows": ROWS, "ok": ok}, indent=1), encoding="utf-8")
    print("report:", OUT, flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
