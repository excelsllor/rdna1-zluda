#!/usr/bin/env python3
"""Condense llama-bench / llama-completion logs from bench/qwen4_ncmoe/logs into tables.

Usage: py -3.11 summarize.py [tag ...]
For each log it prints one row per llama-bench markdown result row (config + test + t/s +- sd),
the wall-clock window of that test, and the loader/build lines that matter.
"""
import csv
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(ROOT, "logs")

TS = re.compile(r"^\[(\d\d:\d\d:\d\d)\] ?(.*)$")
ROW = re.compile(r"^\|\s*(?P<model>[^|]+?)\s*\|\s*(?P<size>[^|]+?)\s*\|\s*[^|]+\|\s*(?P<backend>[^|]+?)\s*\|\s*(?P<ngl>[^|]+?)\s*\|\s*(?P<ncmoe>[^|]+?)\s*\|\s*(?P<fa>[^|]+?)\s*\|\s*(?P<lm>[^|]+?)\s*\|\s*(?P<test>[^|]+?)\s*\|\s*(?P<ts>[^|]+?)\s*\|")
PEAK = re.compile(r"OBSERVED peak: VRAM dedicated ([\d,]+) MiB, WDDM shared\(spill\) ([\d,]+) MiB")


def parse_log(path):
    events = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = TS.match(line.rstrip("\n"))
            if m:
                events.append((m.group(1), m.group(2)))
            else:
                events.append(("", line.rstrip("\n")))
    rows = []
    in_run = False
    for i, (t, text) in enumerate(events):
        if text == "RUN START":
            in_run = True
        m = ROW.match(text)
        if not m:
            continue
        g = m.groupdict()
        if g["test"].strip() in ("test", "-" * 4) or "---" in g["test"]:
            continue
        ts = g["ts"].strip()
        mm = re.match(r"([\d.]+)\s*(?:±\s*([\d.]+))?", ts)
        avg = float(mm.group(1)) if mm else None
        sd = float(mm.group(2)) if mm and mm.group(2) else 0.0
        rows.append({
            "time": t,
            "ncmoe": g["ncmoe"].strip(),
            "fa": g["fa"].strip(),
            "lm": g["lm"].strip(),
            "test": g["test"].strip(),
            "avg": avg,
            "sd": sd,
            "phase": "run" if in_run else "warmup",
        })
    peak = None
    build = None
    for t, text in events:
        m = PEAK.search(text)
        if m:
            peak = (m.group(1), m.group(2))
        if text.startswith("build:"):
            build = text.strip()
        if "model buffer size" in text:
            pass
    return rows, peak, build


def parse_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        out = []
        for r in csv.DictReader(f):
            out.append(r)
        return out


def main(tags):
    if not tags:
        tags = sorted(
            os.path.splitext(f)[0]
            for f in os.listdir(LOGS)
            if f.endswith(".log")
        )
    for tag in tags:
        lp = os.path.join(LOGS, tag + ".log")
        if not os.path.exists(lp):
            print(f"== {tag}: no log ==")
            continue
        rows, peak, build = parse_log(lp)
        print(f"\n== {tag} ==")
        print(f"   build: {build}")
        if peak:
            print(f"   peak : dedicated {peak[0]} MiB / shared(spill) {peak[1]} MiB")
        if not rows:
            print("   (no llama-bench result rows)")
        else:
            print(f"   {'time':8} {'phase':6} {'ncmoe':>5} {'fa':>2} {'lm':>5} {'test':>7} {'t/s':>9} {'sd':>7}  {'sd/avg':>6}")
            for r in rows:
                rel = r["sd"] / r["avg"] * 100 if r["avg"] else 0
                print(f"   {r['time']:8} {r['phase']:6} {r['ncmoe']:>5} {r['fa']:>2} {r['lm']:>5} {r['test']:>7} "
                      f"{r['avg']:9.2f} {r['sd']:7.2f}  {rel:5.1f}%")
        srows = parse_csv(os.path.join(LOGS, tag + ".sampler.csv"))
        if srows:
            def mx(k):
                vals = [float(r[k]) for r in srows if r.get(k) not in (None, "")]
                return max(vals) if vals else float("nan")
            def mn(k):
                vals = [float(r[k]) for r in srows if r.get(k) not in (None, "")]
                return min(vals) if vals else float("nan")
            oth = [float(r["other_cpu_pct"]) for r in srows if r.get("other_cpu_pct") not in (None, "")]
            print(f"   sampler: {len(srows)} rows, ded max {mx('dedicated_MiB'):,.0f} / shared max {mx('shared_MiB'):,.0f} MiB, "
                  f"min free RAM {mn('free_RAM_MiB'):,.0f} MiB,"
                  + (f" background CPU max {max(oth):.1f}% mean {sum(oth)/len(oth):.1f}%" if oth else ""))


if __name__ == "__main__":
    main(sys.argv[1:])
