#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Differential oracle for ZLUDA: run one small kernel through ZLUDA and through
a CPU reference of the same operation, compare the buffers value by value.

Idea: "one kernel, two implementations, compare the results word for word" - by
motif of VIctory (GPL-3.0), algorithm rewritten; no code taken from it.

How the GPU side reaches ZLUDA
------------------------------
Cases are Triton kernels: Triton lowers Python to PTX, then ZLUDA (nvcuda.dll in
target/release, injected by run-zluda.cmd) compiles that PTX to gfx1010 and runs
it.  So what is tested is exactly ZLUDA's PTX -> LLVM -> AMDGPU path, with a
reference that never passes through it.

Usage
-----
  run-zluda.cmd venv\\Scripts\\python.exe bench\\zluda_oracle\\oracle.py
  run-zluda.cmd venv\\Scripts\\python.exe bench\\zluda_oracle\\oracle.py --case gemv
  run-zluda.cmd venv\\Scripts\\python.exe bench\\zluda_oracle\\oracle.py --defect

Exit code: 0 all cases match, 2 at least one case diverges, 1 harness error.

Tolerances are per case (see TOL); counts are of *elements* outside tolerance,
NaN vs number counts as a divergence, NaN vs NaN and +/-inf vs the same inf do
not.
"""
import argparse
import math
import sys
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "q4kt_accept"))

# case -> (relative tolerance, absolute tolerance as a fraction of max|ref|).
# The absolute part matters for dot products: one element can land near zero
# after summing 1024 fp32 products, where a pure relative test would be noise.
TOL = {
    "dequant_q4k": (3e-6, 1e-6),
    "get_rows_q4k": (3e-6, 1e-6),
    "dot_q4k_m1": (2e-5, 3e-6),
    "dot_q4k_m8": (2e-5, 3e-6),
    "softmax_edge": (1e-4, 1e-6),
}


def compare(name, got, ref):
    """-> (ok, max|d|, n_bad, rel_fro, note). NaN/Inf handled explicitly."""
    got = np.asarray(got, np.float64)
    ref = np.asarray(ref, np.float64)
    if got.shape != ref.shape:
        return False, math.inf, got.size, math.inf, f"shape {got.shape} != {ref.shape}"
    rtol, atol_frac = TOL.get(name, (1e-5, 1e-6))
    gn, rn = np.isnan(got), np.isnan(ref)
    nan_bad = int(np.count_nonzero(gn != rn))
    both_nan = gn & rn
    g, r = got.copy(), ref.copy()
    g[both_nan] = 0.0
    r[both_nan] = 0.0
    gi, ri = np.isinf(g), np.isinf(r)
    inf_bad = int(np.count_nonzero(gi != ri)) + int(np.count_nonzero(gi & ri & (np.sign(g) != np.sign(r))))
    d = np.abs(g - r)
    scale = np.maximum(np.abs(r), 1e-30)
    finite = ~(gn | rn | gi | ri)
    atol = atol_frac * float(np.max(np.abs(ref[finite]))) if np.any(finite) else 0.0
    bad = (~both_nan) & (~(gi & ri)) & (d > rtol * scale + atol)
    n_bad = int(np.count_nonzero(bad)) + nan_bad + inf_bad
    maxd = float(np.max(d[finite])) if np.any(finite) else 0.0
    denom = float(np.linalg.norm(r[finite])) if np.any(finite) else 0.0
    rel = float(np.linalg.norm((g - r)[finite]) / denom) if denom > 0 else (
        0.0 if maxd == 0 else math.inf)
    note = []
    if nan_bad:
        note.append(f"nan_mismatch={nan_bad}")
    if inf_bad:
        note.append(f"inf_mismatch={inf_bad}")
    return n_bad == 0, maxd, n_bad, rel, ",".join(note)


def run_case(fn, world, tolerance_override=None):
    name, got, ref = fn(world)
    if tolerance_override is not None:
        TOL[name] = tolerance_override
    return name, compare(name, got, ref)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", action="append", choices=["dequant", "get_rows", "gemv", "mmv", "softmax"])
    ap.add_argument("--defect", action="store_true", help="run the deliberately broken kernel copy")
    ap.add_argument("--tol", type=float, default=None, help="override the relative tolerance")
    args = ap.parse_args()

    try:
        import torch  # noqa: F401  (initialises the ZLUDA device before Triton)
        import cases
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1

    selected = args.case or (["dequant"] if args.defect else list(cases.CASES))
    if args.defect:
        import cases_defect
        cases.CASES.update(cases_defect.CASES)
        cases.WORLDS.update(cases_defect.WORLDS)

    dev = torch.cuda.get_device_name(0)
    print(f"device: {dev}")
    print(f"{'case':<16} {'world':>5} {'max|d|':>12} {'rel_fro':>10} {'bad':>6}  verdict")
    print("-" * 66)
    failures = 0
    for key in selected:
        fn = cases.CASES[key]
        for w in range(cases.WORLDS[key]):
            try:
                name, (ok, maxd, nbad, rel, note) = run_case(fn, w, args.tol)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                return 1
            verdict = "ok" if ok else "MISMATCH"
            print(f"{name:<16} {w:>5} {maxd:>12.3e} {rel:>10.2e} {nbad:>6}  {verdict} {note}")
            failures += 0 if ok else 1
    print("-" * 66)
    if failures:
        print(f"ORACLE FAIL: {failures} case/world combination(s) diverged")
        return 2
    print(f"ORACLE PASS: {sum(cases.WORLDS[k] for k in selected)} case/world combinations matched")
    return 0


if __name__ == "__main__":
    sys.exit(main())

