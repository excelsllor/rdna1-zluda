"""Agent-17 quick quant checks (int4 GEMV vs fp16, int8 fused vs dequant).

Run under ZLUDA:
  G:\\zluda\\run-zluda.cmd venv\\Scripts\\python.exe %TEMP%\\agent17_quant.py

Writes G:\\zluda\\bench\\results\\quant_checks_agent17-<stamp>.json.
"""

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

sys.path.insert(0, r"G:\zluda")


def bench(fn, warmup=5, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def main():
    if not torch.cuda.is_available():
        print("CUDA/ZLUDA device is not available", flush=True)
        return 1
    torch.cuda.set_per_process_memory_fraction(0.5)
    from zluda_ops import quant as Q

    torch.manual_seed(0)
    out = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0),
        "int4": [],
        "int8": [],
    }
    fails = []

    print("=== int4 fused GEMV vs fp16 rocBLAS (group=64) ===", flush=True)
    for n, k, m in ((4096, 4096, 1), (4096, 4096, 4), (2048, 1024, 1),
                    (896, 1024, 4)):
        w = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.05
        x = torch.randn(m, k, device="cuda", dtype=torch.float16)
        packed, sc = Q.quantize_int4(w, 64)
        got = Q.int4_linear(x, packed, sc, group_size=64)
        if got is None:
            print(f"FAIL int4 unsupported n={n} k={k} m={m}", flush=True)
            fails.append(f"int4_unsupported_{n}_{k}_{m}")
            continue
        ref = Q.linspace_reference(x, packed, sc, group_size=64)
        err_ref = float((got.float() - ref.float()).abs().max())
        err_fp16 = float((got.float() - torch.nn.functional.linear(x, w).float())
                         .abs().max())
        t_fused = bench(lambda: Q.int4_linear(x, packed, sc, group_size=64))
        t_fp16 = bench(lambda: torch.nn.functional.linear(x, w))
        row = {
            "n": n, "k": k, "m": m,
            "int4_us": round(t_fused, 1), "fp16_linear_us": round(t_fp16, 1),
            "speedup_vs_fp16": round(t_fp16 / t_fused, 2),
            "err_vs_dequant_ref": round(err_ref, 5),
            "err_vs_fp16_weight": round(err_fp16, 4),
            "packed_weight_MB": round(n * k / 2 / 1024**2, 2),
            "fp16_weight_MB": round(n * k * 2 / 1024**2, 2),
        }
        out["int4"].append(row)
        if err_ref >= 0.05:
            fails.append(f"int4_err_{n}_{k}_{m}={err_ref}")
        print(row, flush=True)

    print("=== int8 fused GEMV vs dequant path (group=128) ===", flush=True)
    for n, k, m in ((4096, 4096, 1), (4096, 4096, 4), (2048, 1024, 1),
                    (896, 1024, 4)):
        w = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.05
        x = torch.randn(m, k, device="cuda", dtype=torch.float16)
        wi8, sc = Q.quantize_int8(w, 128)
        w_deq = Q.dequantize_int8(wi8, sc, (n, k), 128)
        got = Q.int8_linear(x, wi8, sc, group_size=128)
        if got is None:
            print(f"FAIL int8 unsupported n={n} k={k} m={m}", flush=True)
            fails.append(f"int8_unsupported_{n}_{k}_{m}")
            continue
        ref = torch.nn.functional.linear(x, w_deq)
        err = float((got.float() - ref.float()).abs().max())

        def deq_then_linear():
            wd = Q.dequantize_int8(wi8, sc, (n, k), 128)
            return torch.nn.functional.linear(x, wd)

        t_fused = bench(lambda: Q.int8_linear(x, wi8, sc, group_size=128))
        t_deq_only = bench(lambda: Q.dequantize_int8(wi8, sc, (n, k), 128))
        t_deq_path = bench(deq_then_linear)
        t_fp16 = bench(lambda: torch.nn.functional.linear(x, w_deq))
        row = {
            "n": n, "k": k, "m": m,
            "fused_int8_us": round(t_fused, 1),
            "dequant_plus_linear_us": round(t_deq_path, 1),
            "dequant_only_us": round(t_deq_only, 1),
            "fp16_on_dequant_weight_us": round(t_fp16, 1),
            "speedup_fused_vs_dequant_path": round(t_deq_path / t_fused, 2),
            "speedup_fused_vs_fp16": round(t_fp16 / t_fused, 2),
            "dequant_share_of_path_pct": round(t_deq_only / t_deq_path * 100, 1),
            "err_vs_dequant_ref": round(err, 5),
        }
        out["int8"].append(row)
        if err >= 0.05:
            fails.append(f"int8_err_{n}_{k}_{m}={err}")
        print(row, flush=True)

    print("=== GPTQ/AWQ unpack round-trip (CPU reference) ===", flush=True)
    try:
        g = Q.gptq_selftest()
        out["gptq_selftest"] = {kk: (list(vv) if isinstance(vv, tuple) else vv)
                                for kk, vv in g.items()}
        print(out["gptq_selftest"], flush=True)
        if g["gptq_err"] >= 1e-3 or g["awq_err"] >= 1e-3:
            fails.append(f"gptq_selftest_err gptq={g['gptq_err']} awq={g['awq_err']}")
    except Exception as exc:  # noqa: BLE001
        out["gptq_selftest"] = f"{type(exc).__name__}: {exc}"
        print("FAIL gptq_selftest", out["gptq_selftest"], flush=True)
        fails.append("gptq_selftest_exception")

    out["fails"] = fails
    out["status"] = "PASS" if not fails else "FAIL"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = Path(r"G:\zluda\bench\results") / f"quant_checks_agent17-{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"SUMMARY quant checks {out['status']} "
          f"(int4 cases={len(out['int4'])}, int8 cases={len(out['int8'])}, "
          f"fails={fails})", flush=True)
    print(f"report: {path}", flush=True)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
