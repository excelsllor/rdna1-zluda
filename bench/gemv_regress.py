#!/usr/bin/env python
"""Short regression suite: did deploying the new GEMV kernel break anything?

One run, one screen, PASS/FAIL per case. Each case is checked against a CPU
float64 reference and timed (GB/s for matvec, TFLOPS for matrix-matrix).

Covered (the paths a cuBLAS-shim change can plausibly damage):
  * torch.mv  fp32, N=4096 K=4096          -- cublasSgemv (the path just fixed)
  * torch.mv  fp32, N=11008 K=4096         -- the LLM-wide weight matrix
  * F.linear  fp16 / bf16, M=1, N=K=4096   -- the deployment target (with bias)
  * @         4096^3 fp32 / fp16 / bf16    -- dense GEMM must not regress

Perf floors are conservative and only WARN by default; correctness is what
decides PASS/FAIL. Use --strict-perf when a slow-but-correct result must fail.

Exit code: 0 = all PASS, 1 = at least one FAIL (correctness, or perf with
--strict-perf), 2 = cannot run.

  run-zluda.cmd venv\\Scripts\\python.exe bench\\gemv_regress.py
  run-zluda.cmd venv\\Scripts\\python.exe bench\\gemv_regress.py --quick
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from common import save_report  # noqa: E402

DEV = "cuda"
PEAK_BW_GBS = 448.0
# RX 5700 XT reference points measured on this box (mean, unfixed clocks):
#   fp32 GEMV M=1 via cublasSgemv  ~236 GB/s
#   fp16 GEMV M=1 via rocBLAS       ~25 GB/s  (broken; not gated, only watched)
#   dense GEMM 4096^3                ~7.85 TF (fp32), ~6.71 TF (fp16)
REF_NOTE = {"gbs": "fp32 mv baseline ~236 GB/s", "tf": "GEMM baseline: 7.85 TF fp32 / 6.71 TF fp16"}

TOL = {"fp32": 1e-4, "fp16": 3e-2, "bf16": 3e-2}
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}

# kind: mv | linear | mm.  min_gbs / min_tf are conservative sanity floors.
CASES = (
    dict(name="mv fp32 4096", kind="mv", dtype="fp32", m=1, n=4096, k=4096, min_gbs=120.0),
    dict(name="mv fp32 11008", kind="mv", dtype="fp32", m=1, n=11008, k=4096, min_gbs=120.0),
    dict(name="linear fp16 m1", kind="linear", dtype="fp16", m=1, n=4096, k=4096, min_gbs=5.0),
    dict(name="linear bf16 m1", kind="linear", dtype="bf16", m=1, n=4096, k=4096, min_gbs=5.0),
    dict(name="mm fp32 4096", kind="mm", dtype="fp32", m=4096, n=4096, k=4096, min_tf=5.0),
    dict(name="mm fp16 4096", kind="mm", dtype="fp16", m=4096, n=4096, k=4096, min_tf=4.0),
    dict(name="mm bf16 4096", kind="mm", dtype="bf16", m=4096, n=4096, k=4096, min_tf=3.5),
)


def sync():
    torch.cuda.synchronize()


def device_name():
    try:
        return torch.cuda.get_device_name(0)
    except Exception as exc:
        return f"unknown ({type(exc).__name__})"


def randn(shape, dtype, scale, seed=None):
    if seed is not None:
        torch.manual_seed(seed)
    try:
        t = torch.randn(*shape, device=DEV, dtype=dtype)
    except Exception:
        t = torch.randn(*shape, device=DEV, dtype=torch.float32).to(dtype)
    return t.mul_(scale)


def element_size(dtype_name):
    return torch.tensor([], dtype=DTYPES[dtype_name]).element_size()


def cpu_ref_mv(w, x, bias=None):
    wd = w.detach().float().cpu().double()
    xd = x.detach().float().cpu().double()
    out = wd @ xd
    if bias is not None:
        out = out + bias.detach().float().cpu().double()
    return out


def cpu_ref_linear(x, w, bias=None, chunk_elems=2_000_000):
    n, k = w.shape
    xd = x.detach().float().cpu().double()
    w_cpu = w.detach().float().cpu()
    chunk = max(1, min(n, int(chunk_elems) // max(1, k)))
    out = torch.empty(xd.shape[0], n, dtype=torch.float64)
    for r0 in range(0, n, chunk):
        out[:, r0:r0 + chunk] = xd @ w_cpu[r0:r0 + chunk].double().t()
    if bias is not None:
        out += bias.detach().float().cpu().double()
    return out


def cpu_ref_mm(a, b, chunk_elems=2_000_000):
    m, k = a.shape
    n = b.shape[1]
    ad = a.detach().float().cpu().double()
    b_cpu = b.detach().float().cpu()
    chunk = max(1, min(n, int(chunk_elems) // max(1, k)))
    out = torch.empty(m, n, dtype=torch.float64)
    for c0 in range(0, n, chunk):
        out[:, c0:c0 + chunk] = ad @ b_cpu[:, c0:c0 + chunk].double()
    return out


def rel_fro(out, ref):
    got = out.detach().float().cpu().double()
    if got.shape != ref.shape:
        got = got.reshape(ref.shape)
    diff = got - ref
    denom = float(ref.norm().item())
    rel = float(diff.norm().item()) / denom if denom > 0 else float("inf")
    return float(diff.abs().max().item()), rel


def measure(fn, warmup, iters, rounds=2):
    for _ in range(warmup):
        fn()
    sync()
    best = math.inf
    for _ in range(rounds):
        samples = []
        for _ in range(iters):
            start = time.perf_counter()
            fn()
            sync()
            samples.append((time.perf_counter() - start) * 1e3)
        best = min(best, statistics.median(samples))
    return best


def build(case, seed):
    """Return (fn, ref, meta) for one case; everything lives on the GPU."""
    dtype = DTYPES[case["dtype"]]
    kind = case["kind"]
    if kind == "mm":
        a = randn((case["m"], case["k"]), dtype, 0.05, seed=seed)
        b = randn((case["k"], case["n"]), dtype, 0.05)
        sync()
        ref = cpu_ref_mm(a, b)
        return (lambda: a @ b), ref, {"traffic": None, "flops": 2 * case["m"] * case["n"] * case["k"]}
    w = randn((case["n"], case["k"]), dtype, 0.02, seed=seed)
    x = randn((case["m"], case["k"]), dtype, 0.1)
    bias = randn((case["n"],), dtype, 0.02) if kind == "linear" else None
    sync()
    if kind == "mv":
        xv = x[0]
        ref = cpu_ref_mv(w, xv)
        esz = element_size(case["dtype"])
        traffic = (case["n"] * case["k"] + case["k"] + case["n"]) * esz
        return (lambda: torch.mv(w, xv)), ref, {"traffic": traffic, "flops": None}
    ref = cpu_ref_linear(x, w, bias)
    esz = element_size(case["dtype"])
    traffic = (case["n"] * case["k"] + case["m"] * case["k"] + case["m"] * case["n"]) * esz
    return (lambda: F.linear(x, w, bias)), ref, {"traffic": traffic, "flops": None}


def main(argv=None):
    p = argparse.ArgumentParser(description="Short GEMV/GEMM regression suite after the GEMV kernel deployment")
    p.add_argument("--quick", action="store_true", help="small GEMM (1024^3), fewer samples")
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--strict-perf", action="store_true", help="perf below the floor fails the case")
    p.add_argument("--json", default="", help="write the JSON report to this path")
    p.add_argument("--no-report", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)

    if args.quick:
        args.iters, args.warmup, args.rounds = 5, 2, 1
    cases = []
    for case in CASES:
        case = dict(case)
        if args.quick and case["kind"] == "mm":
            case["m"] = case["n"] = case["k"] = 1024
            case["min_tf"] = case["min_tf"] / 64.0  # 4096^3 -> 1024^3
            case["name"] = f"mm {case['dtype']} 1024"
        cases.append(case)

    if not torch.cuda.is_available():
        print("FATAL: CUDA/HIP device is not visible. Run through run-zluda.cmd "
              "(see docs/GEMV_ACCEPTANCE.md).")
        return 2

    print(f"gemv_regress: {device_name()} | torch {torch.__version__} | "
          f"{len(cases)} cases")
    print(f"{'':5s} {'case':16s} {'shape':14s} {'ms':>10s} {'metric':>13s} {'rel_fro':>9s} "
          f"{'tol':>8s}  notes")
    rows = []
    fails = warns = 0
    for idx, case in enumerate(cases):
        dtype_name = case["dtype"]
        if case["kind"] == "mm":
            shape = (f"{case['m']}^3" if case["m"] == case["n"] == case["k"]
                     else f"({case['m']},{case['k']})x({case['k']},{case['n']})")
        else:
            shape = f"{case['m']}x{case['n']}x{case['k']}"
        row = {"name": case["name"], "kind": case["kind"], "dtype": dtype_name,
               "m": case["m"], "n": case["n"], "k": case["k"]}
        try:
            fn, ref, meta = build(case, args.seed + idx)
            ms = measure(fn, args.warmup, args.iters, args.rounds)
            out = fn()
            max_abs, rel = rel_fro(out, ref)
            tol = TOL[dtype_name]
            ok_corr = math.isfinite(rel) and rel <= tol
            perf_ok, metric = True, "-"
            if meta["traffic"]:
                g = meta["traffic"] / (ms / 1e3) / 1e9
                perf_ok = g >= case["min_gbs"]
                metric = f"{g:.1f} GB/s"
                row.update({"gbs": round(g, 2), "floor_gbs": case["min_gbs"]})
            else:
                tf = meta["flops"] / (ms / 1e3) / 1e12
                perf_ok = tf >= case["min_tf"]
                metric = f"{tf:.2f} TFLOPS"
                row.update({"tflops": round(tf, 3), "floor_tflops": case["min_tf"]})
            row.update({"ms": round(ms, 5), "max_abs": max_abs, "rel_fro": rel, "tol": tol,
                        "correct": ok_corr, "perf_ok": perf_ok})
            notes = []
            if not perf_ok:
                notes.append("PERF BELOW FLOOR")
            if not ok_corr:
                notes.append("WRONG RESULT")
            ok = ok_corr and (perf_ok or not args.strict_perf)
            row["pass"] = ok
            if not ok_corr:
                fails += 1
            elif not perf_ok:
                warns += 1
                if args.strict_perf:
                    fails += 1
            print(f"{'PASS' if ok else 'FAIL':5s} {case['name']:16s} {shape:18s} "
                  f"{ms:9.4f} {metric:>13s} {rel:9.2e} {tol:8.1e}  {'; '.join(notes)}")
            del fn, ref, out
        except Exception as exc:
            fails += 1
            row.update({"pass": False, "error": f"{type(exc).__name__}: {str(exc)[:160]}"})
            print(f"{'FAIL':5s} {case['name']:16s} {shape:18s} {'-':>9s} {'-':>13s} "
                  f"{'-':>9s} {'-':>8s}  {type(exc).__name__}: {str(exc)[:70]}")
            if args.verbose:
                traceback.print_exc()
        rows.append(row)
        torch.cuda.empty_cache()

    total = len(rows)
    print(f"\nregress: {total - fails}/{total} PASS, {fails} FAIL, {warns} perf warning(s)"
          f"  [floors: {'strict' if args.strict_perf else 'warn only'}; "
          f"{REF_NOTE['gbs']}]")
    print(f"regress verdict: {'PASS' if fails == 0 else 'FAIL'}")

    payload = {"rows": rows,
               "summary": {"cases": total, "failed": fails, "perf_warnings": warns,
                           "strict_perf": bool(args.strict_perf),
                           "pass": fails == 0},
               "argv": sys.argv}
    if not args.no_report:
        if args.json:
            import json
            from datetime import datetime

            from common import gpu_info

            path = Path(args.json)
            if not path.is_absolute():
                path = BENCH_DIR.parent / path
            path.parent.mkdir(parents=True, exist_ok=True)
            doc = dict(payload)
            doc["timestamp"] = datetime.now().isoformat(timespec="seconds")
            doc["gpu"] = gpu_info()
            doc["protocol"] = {"data": "torch.randn only",
                               "timing": f"{args.warmup} warmup + {args.iters} samples "
                                         f"(median), best of {args.rounds} rounds"}
            path.write_text(json.dumps(doc, indent=2, default=str), encoding="utf-8")
            print(f"report: {path}")
        else:
            save_report("gemv_regress", payload)
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
