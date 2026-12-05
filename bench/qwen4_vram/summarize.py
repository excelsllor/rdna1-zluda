#!/usr/bin/env python3
"""Condense bench/qwen4_vram logs: llama-bench markdown rows (header-mapped), loader/context
buffer sizes, sampler peaks, and the RUN START/RUN END boundaries of a RunList block.

usage: py -3.11 summarize.py [tag ...]
"""
import csv
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(ROOT, "logs")

TS = re.compile(r"^\[(\d\d:\d\d:\d\d)\] ?(.*)$")
PEAK = re.compile(r"OBSERVED peak: VRAM dedicated ([\d,]+) MiB, WDDM shared\(spill\) ([\d,]+) MiB")
BUF = re.compile(r"(KV buffer size|compute buffer size|model buffer size|RS buffer size|"
                 r"KV self size|KV cache size|graph splits|n_ctx|flash_attn)")


def read_events(path):
    ev = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = TS.match(line.rstrip("\n"))
            ev.append((m.group(1), m.group(2)) if m else ("", line.rstrip("\n")))
    return ev


def split_table_row(text):
    if not text.startswith("|"):
        return None
    cells = [c.strip() for c in text.strip().strip("|").split("|")]
    return cells


def bench_rows(events):
    """Header-mapped parse of llama-bench markdown output."""
    out = []
    header = None
    tag = None
    for t, text in events:
        if text.startswith("RUN START"):
            m = re.search(r"\[(.+?)\]", text)
            tag = m.group(1) if m else text
            header = None
            continue
        cells = split_table_row(text)
        if not cells:
            if text.strip() == "":
                header = None if header and False else header
            continue
        if cells[0].lower() == "model":
            header = cells
            continue
        if header is None or set(cells[0]) <= set("- "):
            continue
        if len(cells) != len(header):
            continue
        d = dict(zip(header, cells))
        ts = d.get("t/s", "")
        m = re.match(r"([\d.]+)\s*(?:±\s*([\d.]+))?", ts)
        if not m:
            continue
        out.append({
            "time": t, "tag": tag,
            "ncmoe": d.get("n_cpu_moe", d.get("ncmoe", "")), "test": d.get("test", ""),
            "tk": d.get("type_k", "f16"), "tv": d.get("type_v", "f16"),
            "fa": d.get("fa", "auto"), "lm": d.get("lm", ""),
            "n": d.get("n_batch", ""), "ub": d.get("n_ubatch", ""),
            "avg": float(m.group(1)), "sd": float(m.group(2) or 0),
        })
    return out


def buf_lines(events):
    keep = []
    for t, text in events:
        if ("buffer size" in text or "graph splits" in text or "n_ctx " in text
                or text.startswith("build:") or "flash_attn" in text and "=" in text):
            keep.append((t, text.strip()))
    return keep


def main(tags):
    if not tags:
        tags = sorted(os.path.splitext(f)[0] for f in os.listdir(LOGS) if f.endswith(".log"))
    for tag in tags:
        lp = os.path.join(LOGS, tag + ".log")
        if not os.path.exists(lp):
            print(f"== {tag}: no log ==")
            continue
        ev = read_events(lp)
        print(f"\n== {tag} ==")
        rows = bench_rows(ev)
        if rows:
            print(f"   {'time':8} {'tag':26} {'ncmoe':>5} {'kv':>10} {'fa':>4} {'ub':>4} {'test':>7} {'t/s':>8} {'sd':>6}")
            for r in rows:
                print(f"   {r['time']:8} {(r['tag'] or '')[:26]:26} {r['ncmoe']:>5} "
                      f"{r['tk']+'/'+r['tv']:>10} {r['fa']:>4} {r['ub']:>4} {r['test']:>7} "
                      f"{r['avg']:8.2f} {r['sd']:6.2f}")
        else:
            print("   (no llama-bench rows)")
        bl = buf_lines(ev)
        if bl:
            print("   --- loader/context ---")
            for t, text in bl:
                print(f"   {t:8} {text}")
        peak = None
        for t, text in ev:
            m = PEAK.search(text)
            if m:
                peak = (m.group(1), m.group(2), t)
        if peak:
            print(f"   PEAK {peak[2]}: dedicated {peak[0]} MiB / shared spill {peak[1]} MiB")
        sp = os.path.join(LOGS, tag + ".sampler.csv")
        if os.path.exists(sp):
            with open(sp, newline="", encoding="utf-8", errors="replace") as f:
                srows = list(csv.DictReader(f))
            if srows:
                print("   --- sampler (time,ded,shared,freeRAM,WS,cpu,other) ---")
                for r in srows:
                    print("   {time} {dedicated_MiB:>6} {shared_MiB:>6} {free_RAM_MiB:>7} "
                          "{proc_WS_MiB:>8} {cpu_pct:>4} {other_cpu_pct:>5}".format(**{
                              k: (v if v != "" else "-") for k, v in r.items()}))


if __name__ == "__main__":
    main(sys.argv[1:])
