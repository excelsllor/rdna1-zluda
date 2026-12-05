#!/usr/bin/env python3
"""summarize.py -- condense the qwen4_profile block logs into a review table.

For every logs/<tag>.log: pull the llama-bench rows, the perplexity result, the lock line,
the CPU-gate verdict, run timings and the sampler peaks, so the report is transcribed from
one machine-readable place instead of by eye.
"""
import csv
import glob
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))


def read_text(path):
    raw = open(path, "rb").read()
    for enc in ("utf-8-sig", "utf-16", "cp1251", "utf-8"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "replace")


def sampler(path):
    if not os.path.exists(path):
        return None
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    if not rows:
        return None
    def col(name):
        return [float(r[name]) for r in rows if r.get(name) not in (None, "")]
    out = {"n": len(rows)}
    for key, name, fn in (
        ("vram_max", "dedicated_MiB", max),
        ("shared_max", "shared_MiB", max),
        ("ws_max", "proc_WS_MiB", max),
        ("free_min", "free_RAM_MiB", min),
        ("pagefile_max", "pagefile_MB", max),
        ("cpu_max", "cpu_pct", max),
    ):
        vals = col(name)
        out[key] = fn(vals) if vals else None
    return out


def main():
    tags = sys.argv[1:] or sorted(
        os.path.basename(p)[:-4] for p in glob.glob(os.path.join(ROOT, "logs", "*.log"))
    )
    for tag in tags:
        log = os.path.join(ROOT, "logs", tag + ".log")
        if not os.path.exists(log):
            print(f"=== {tag}: NO LOG ===")
            continue
        txt = read_text(log)
        print(f"=== {tag} ===")
        for pat, label in (
            (r"CPU GATE: .*", "gate"),
            (r"LOCK ACQUIRED: .*", "lock"),
            (r"before: .*", "before"),
            (r"WARMUP START.*|WARMUP END.*", "warm"),
            (r"RUN START|RUN END.*", "run"),
            (r"OBSERVED peak: .*", "peaks"),
            (r"after: .*", "after"),
            (r"LOCK RELEASED.*|LOCK NOT RELEASED.*", "release"),
        ):
            for m in re.finditer(pat, txt):
                print(f"  {label:7s} {m.group(0).strip()}")
        rows = [l.strip() for l in txt.splitlines() if l.startswith("| qwen4exp")]
        for r in rows:
            print(f"  BENCH   {r}")
        for pat in (r"Final estimate: PPL = [0-9.]+ [+/-]+ [0-9.]+",
                    r"\[\d+\][0-9.]+.*PPL = [0-9.]+"):
            for m in re.finditer(pat, txt):
                print(f"  PPL     {m.group(0).strip()[:160]}")
        if "PLE" in txt:
            for m in re.finditer(r".*per_layer_token_embd.*", txt):
                print(f"  ENG     {m.group(0).strip()[:150]}")
        s = sampler(os.path.join(ROOT, "logs", tag + ".sampler.csv"))
        if s:
            print("  sampler vram_max={vram_max} shared_max={shared_max} ws_max={ws_max} "
                  "free_min={free_min} pagefile_max={pagefile_max} cpu_max={cpu_max} n={n}".format(**s))
        print()


if __name__ == "__main__":
    main()
