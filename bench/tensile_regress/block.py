#!/usr/bin/env python3
"""GPU block runner for the Tensile regression hunt (bench/tensile_regress).

One block = acquire the card lock, wait for a CPU-quiet window, run a list of
jobs back-to-back with a hard wall-clock budget, release the lock.

Usage:
    py -3.11 bench/tensile_regress/block.py plans/b1 --owner tensile-regress --max-s 660

A plan is a python module with JOBS = [ {...}, ... ]; each job:
    label   : log file stem
    argv    : command line (list)
    env     : extra env vars; value None means "remove this variable"
    timeout : hard per-job timeout, seconds
    note    : free text recorded in the block json

The runner always starts from a clean environment: ROCBLAS_TENSILE_LIBPATH,
GGML_CUDA_MMQ_TYPE_OVERRIDE, GGML_CUDA_CUBLAS_COMPUTE_TYPE, ROCBLAS_LAYER and
GGML_CUDA_MMDEBUG are removed unless the job sets them, so "fallback" really is
fallback.  PATH gets the three production entries in front of the inherited one.
"""
import argparse
import datetime as _dt
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r"D:\Ai_Progs\Zluda")
LOCK = ROOT / ".rocmlibs" / "gpu.lock"
OUT = ROOT / "bench" / "tensile_regress"
LOGS = OUT / "logs"
RUNS = OUT / "runs"
BIN = r"D:\Ai_Progs\llama.cpp\build-scratch\bin"
PATH0 = r"D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;" + BIN
CLEAN = ["ROCBLAS_TENSILE_LIBPATH", "GGML_CUDA_MMQ_TYPE_OVERRIDE",
         "GGML_CUDA_CUBLAS_COMPUTE_TYPE", "ROCBLAS_LAYER", "ROCBLAS_LOG_TRACE_PATH",
         "GGML_CUDA_MMDEBUG", "GGML_CUDA_FORCE_MMQ", "GGML_CUDA_FORCE_CUBLAS"]
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def now() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str) -> None:
    print(f"[{now()}] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# lock
# --------------------------------------------------------------------------- #
def lock_state():
    """Return (owner, age_s, ttl_min) or None if free/unparseable."""
    if not LOCK.exists():
        return None
    try:
        line = LOCK.read_text(errors="replace").strip().splitlines()[0]
        parts = line.split()
        owner = parts[0] if parts else "?"
        ttl = float(parts[2]) if len(parts) > 2 else 12.0
    except Exception:
        return ("?", 0.0, 12.0)
    age = time.time() - LOCK.stat().st_mtime
    return (owner, age, ttl)


def acquire(owner: str, ttl_min: int, wait_s: float) -> tuple[bool, str]:
    start = time.time()
    while True:
        st = lock_state()
        if st is None:
            LOCK.write_text(f"{owner} {_dt.datetime.now().strftime('%H:%M:%S')} {ttl_min}\n")
            return True, "acquired (free)"
        other, age, ttl = st
        if other == owner:
            return True, f"already held by us (age {age:.0f}s)"
        if age > ttl * 60.0:
            LOCK.write_text(f"{owner} {_dt.datetime.now().strftime('%H:%M:%S')} {ttl_min}\n")
            return True, (f"acquired (STALE lock from {other}, age {age/60:.1f} min > ttl {ttl:g} min; "
                          f"overwritten per protocol)")
        if time.time() - start > wait_s:
            return False, f"gave up after {wait_s:.0f}s; held by {other} (age {age/60:.2f} min, ttl {ttl:g})"
        left = ttl * 60.0 - age
        log(f"lock held by {other} (age {age/60:.2f} min, ttl {ttl:g} min); waiting 60 s")
        time.sleep(60.0)


def release(owner: str) -> str:
    st = lock_state()
    if st is None:
        return "not held"
    if st[0] != owner:
        return f"NOT releasing: held by {st[0]}"
    LOCK.unlink(missing_ok=True)
    return "released"


# --------------------------------------------------------------------------- #
# quiet gate
# --------------------------------------------------------------------------- #
def gate(cpu_max: float, gpu_max: float, timeout_s: float):
    sys.path.insert(0, str(ROOT / "bench"))
    import quiet_gate as qg
    probe = qg.LoadProbe()
    try:
        res = qg.wait_for_quiet(probe, window_s=5.0, poll_s=2.0, gpu_max=gpu_max,
                                cpu_max=cpu_max, timeout_s=timeout_s)
        last = res.last
        d = {
            "ok": res.ok, "waited_s": round(res.waited_s, 1), "samples": res.samples,
            "cpu_pct": round(last.cpu_pct, 1) if last and last.cpu_pct is not None else None,
            "foreign_gpu_pct": (round(last.foreign_gpu_pct, 1)
                                if last and last.foreign_gpu_pct is not None else None),
            "vram_mb": (round(last.vram_used_mb) if last and last.vram_used_mb is not None else None),
            "notes": res.reason,
        }
        return d
    finally:
        probe.close()


# --------------------------------------------------------------------------- #
# job execution + log analysis
# --------------------------------------------------------------------------- #
def build_env(job: dict) -> dict:
    env = os.environ.copy()
    env["PATH"] = PATH0 + ";" + env.get("PATH", "")
    for k in CLEAN:
        env.pop(k, None)
    for k, v in (job.get("env") or {}).items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = str(v)
    return env


def analyze(path: Path) -> dict:
    txt = ANSI.sub("", path.read_text(errors="replace")) if path.exists() else ""
    lines = txt.splitlines()
    res = {
        "n_ok": 0, "n_fail": 0, "n_ns": 0,
        "tests_passed": None, "backend_ok": None,
        "fail_lines": [], "errors": [], "ppl": [],
    }
    for ln in lines:
        s = ln.strip()
        if s.endswith(": OK"):
            res["n_ok"] += 1
        elif s.endswith(": FAIL"):
            res["n_fail"] += 1
            res["fail_lines"].append(s)
        elif s.endswith(": not supported") or ": not supported " in s:
            res["n_ns"] += 1
        m = re.match(r"(\d+)/(\d+) tests passed", s)
        if m:
            res["tests_passed"] = f"{m.group(1)}/{m.group(2)}"
        m = re.match(r"Backend ROCm0: (OK|FAIL)", s)
        if m:
            res["backend_ok"] = m.group(1)
        if "ERR =" in s:
            res["errors"].append(s)
        if "hipError" in s or "Error in" in s or "error:" in s.lower():
            res["errors"].append(s)
        for pat in ("Final estimate: PPL =", "llama_perf_context_print:", "[end of text]"):
            if pat in s:
                res["ppl"].append(s)
    # dedupe error lines, keep order
    seen, uniq = set(), []
    for s in res["errors"]:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    res["errors"] = uniq[:40]
    return res


def run_job(job: dict, budget_s: float) -> dict:
    label = job["label"]
    timeout = min(float(job.get("timeout", 300)), max(30.0, budget_s))
    logf = LOGS / f"{label}.log"
    LOGS.mkdir(parents=True, exist_ok=True)
    env = build_env(job)
    argv = [str(a) for a in job["argv"]]
    t0 = time.time()
    log(f"job {label}: timeout {timeout:.0f}s -> {logf.name}")
    rec = {"label": label, "argv": argv, "env": {k: v for k, v in (job.get("env") or {}).items()},
           "note": job.get("note", ""), "timeout_s": timeout, "started": now()}
    try:
        with open(logf, "wb") as fh:
            proc = subprocess.Popen(argv, stdout=fh, stderr=subprocess.STDOUT, env=env,
                                    cwd=str(ROOT), creationflags=subprocess.CREATE_NO_WINDOW
                                    if os.name == "nt" else 0)
            deadline = t0 + timeout
            next_dot = t0 + 15
            while True:
                rc = proc.poll()
                if rc is not None:
                    break
                if time.time() > deadline:
                    log(f"job {label}: TIMEOUT after {timeout:.0f}s, killing tree")
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                                   capture_output=True)
                    try:
                        proc.wait(timeout=20)
                    except Exception:
                        pass
                    rec["timed_out"] = True
                    rc = proc.returncode if proc.returncode is not None else -9
                    break
                if time.time() >= next_dot:
                    next_dot += 15
                    log(f"job {label}: {time.time()-t0:.0f}s elapsed")
                time.sleep(0.5)
    except Exception as exc:  # noqa: BLE001
        rec["launch_error"] = repr(exc)
        rc = None
    rec["rc"] = rc
    rec["duration_s"] = round(time.time() - t0, 1)
    rec.update(analyze(logf))
    rec["verdict"] = ("PASS" if rec["n_fail"] == 0 and rc == 0 and not rec.get("timed_out")
                      else "FAIL")
    log(f"job {label}: rc={rc} {rec['duration_s']}s ok={rec['n_ok']} fail={rec['n_fail']} "
        f"ns={rec['n_ns']} tests={rec['tests_passed']} backend={rec['backend_ok']} "
        f"verdict={rec['verdict']}")
    if rec["fail_lines"]:
        for s in rec["fail_lines"][:10]:
            log(f"  FAILED: {s}")
    if rec["errors"]:
        for s in rec["errors"][:6]:
            log(f"  ERR: {s}")
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", help="path to a plans/*.py module (relative to this dir or absolute)")
    ap.add_argument("--owner", default="tensile-regress")
    ap.add_argument("--max-s", type=float, default=660.0, help="block wall clock budget")
    ap.add_argument("--ttl", type=int, default=12, help="lock TTL in minutes (<=12)")
    ap.add_argument("--wait-lock", type=float, default=900.0)
    ap.add_argument("--cpu-max", type=float, default=25.0)
    ap.add_argument("--gpu-max", type=float, default=85.0)
    ap.add_argument("--gate-wait", type=float, default=600.0)
    ap.add_argument("--no-lock", action="store_true", help="do not touch the lock (static work only)")
    args = ap.parse_args()

    plan_path = Path(args.plan)
    if not plan_path.exists():
        plan_path = OUT / args.plan
    if not plan_path.exists():
        plan_path = OUT / (args.plan + ".py")
    if not plan_path.exists():
        log(f"plan not found: {args.plan}")
        return 2
    spec = importlib.util.spec_from_file_location("plan", plan_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    jobs = list(mod.JOBS)
    block = getattr(mod, "BLOCK", plan_path.stem)

    RUNS.mkdir(parents=True, exist_ok=True)
    lock_msg = "not touched"
    gate_d = {}
    recs = []
    t_block = time.time()
    ok = False
    try:
        if not args.no_lock:
            ok, lock_msg = acquire(args.owner, args.ttl, args.wait_lock)
            log(f"lock: {lock_msg}")
            if not ok:
                return 3
        gate_d = gate(args.cpu_max, args.gpu_max, args.gate_wait)
        log(f"gate: cpu={gate_d['cpu_pct']}% foreign_gpu={gate_d['foreign_gpu_pct']}% "
            f"ok={gate_d['ok']} waited={gate_d['waited_s']}s ({gate_d['notes']})")
        if not gate_d["ok"]:
            recs.append({"label": "GATE", "verdict": "ABORT", "note": gate_d["notes"]})
            return 4
        # The lock lease starts now, not when this process was launched: waiting for somebody
        # else's lock must not eat our own budget (that bug cost a 420 s MUL_MAT_ID run).
        t_block = time.time()
        for job in jobs:
            elapsed = time.time() - t_block
            left = args.max_s - elapsed
            if left < 45:
                log(f"block budget exhausted ({elapsed:.0f}s); deferring {job['label']}")
                recs.append({"label": job["label"], "verdict": "DEFERRED", "note": job.get("note", "")})
                continue
            recs.append(run_job(job, left - 15))
    finally:
        if not args.no_lock:
            msg = release(args.owner)
            log(f"lock: {msg}")
            lock_msg += " | " + msg
        summary = {
            "block": block, "plan": str(plan_path), "owner": args.owner,
            "started": now(), "block_seconds": round(time.time() - t_block, 1),
            "lock": lock_msg, "gate": gate_d, "cpu_max": args.cpu_max,
            "gpu_max": args.gpu_max, "jobs": recs,
        }
        out = RUNS / f"{block}.json"
        out.write_text(json.dumps(summary, indent=1))
        print(json.dumps({k: summary[k] for k in ("block", "block_seconds", "lock", "gate")},
                         indent=1))
        for r in recs:
            print(f"  {r.get('label'):<28} {r.get('verdict'):<9} "
                  f"rc={r.get('rc')} {r.get('duration_s')}s tests={r.get('tests_passed')} "
                  f"fail={r.get('n_fail')}")
        print(f"summary -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
