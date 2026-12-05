#!/usr/bin/env python3
"""Summarise the quiet_gate JSON reports of bench/policy_hardening into markdown.

For every rep_<tag>_<suffix>.json: per test (pp128/pp512/pp2048/...), the base and cand
medians, the cand/base ratio with its bootstrap 95% CI, how many runs were dropped, and the
window conditions (foreign GPU / CPU sampled *during* the accepted runs).

Usage: py -3.11 bench/policy_hardening/summarize.py [tag ...]
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def fmt(v, nd=2):
    return "n/a" if v is None else f"{v:.{nd}f}"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def window_conditions(rep):
    """Window load: median of per-run means, and the worst single sample inside any run."""
    gpu_mean, cpu_mean, gpu_max, cpu_max = [], [], [], []
    for rd in rep.get("rounds", []):
        if not rd.get("valid"):
            continue
        for run in rd.get("runs", []):
            if not run.get("accepted"):
                continue
            g = run.get("foreign_gpu_pct") or {}
            c = run.get("cpu_pct") or {}
            if g.get("mean") is not None:
                gpu_mean.append(g["mean"])
            if g.get("max") is not None:
                gpu_max.append(g["max"])
            if c.get("mean") is not None:
                cpu_mean.append(c["mean"])
            if c.get("max") is not None:
                cpu_max.append(c["max"])
    return (med(gpu_mean), max(gpu_max) if gpu_max else None,
            med(cpu_mean), max(cpu_max) if cpu_max else None)


def main(argv):
    tags = argv[1:] or ["table", "cross", "bins"]
    for tag in tags:
        reps = sorted(HERE.glob(f"rep_{tag}_*.json"))
        if not reps:
            continue
        print(f"\n## {tag}\n")
        print("| series | test | base | cand | ratio | 95% CI | dropped | gpu% med(mean)/max(sample) | cpu% med(mean)/max(sample) |")
        print("|---|---|---:|---:|---:|---|---:|---|---|")
        for path in reps:
            rep = load(path)
            suffix = path.stem[len(f"rep_{tag}_"):]
            gm, gx, cm, cx = window_conditions(rep)
            tot = rep.get("totals") or {}
            dropped = tot.get("dropped_runs", 0)
            attempts = tot.get("attempts", 0)
            results = rep.get("results") or {}
            for test in sorted(results, key=lambda t: (len(t), t)):
                r = results[test]
                base = (r.get("base") or {}).get("median")
                cand = (r.get("cand") or {}).get("median")
                ratio = (r.get("ratio") or {}).get("value")
                ci = (r.get("ratio") or {}).get("ci95")
                ci_s = f"{ci[0]:.4f}..{ci[1]:.4f}" if ci else "n/a"
                print(f"| {suffix} | {test} | {fmt(base)} | {fmt(cand)} | {fmt(ratio,4)} | {ci_s} | "
                      f"{dropped}/{attempts} | {fmt(gm,1)}/{fmt(gx,1)} | {fmt(cm,0)}/{fmt(cx,0)} |")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

