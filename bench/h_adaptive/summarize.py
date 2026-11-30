#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compact tables from a1/a1b/a2/a3/a4 JSONs."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load(n):
    p = HERE / n
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def tbl_rot(j, title):
    print("\n" + "=" * 132)
    print(title)
    print(f"{'тензор':34s} {'none':>8s} {'H':>8s} {'spread%':>8s} {'C16':>8s} {'C64':>8s} "
          f"{'C128':>8s} {'ev_H':>8s} {'ev_128':>8s} {'gain':>7s} {'>3 none':>8s} {'>3 H':>7s}")
    for k, v in j.items():
        if not isinstance(v, dict) or "H" not in v:
            continue
        d128 = v.get("D128", {})
        ser = np.array(v.get("D_series", []))
        print(f"{k:34s} {v['none']['sel']:8.5f} {v['H']['sel']:8.5f} "
              f"{100*ser.std()/ser.mean() if ser.size else float('nan'):8.2f} "
              f"{v.get('D16',{}).get('sel',float('nan')):8.5f} "
              f"{v.get('D64',{}).get('sel',float('nan')):8.5f} "
              f"{d128.get('sel',float('nan')):8.5f} {v['H']['eval']:8.5f} "
              f"{d128.get('eval',float('nan')):8.5f} "
              f"{100*(d128.get('eval',1)/v['H']['eval']-1):+6.2f}% "
              f"{100*v['none']['frac3']:7.1f}% {100*v['H']['frac3']:6.1f}%")


def tbl_center(j):
    print("\n" + "=" * 132)
    print("2. ЦЕНТР: pooled и Qwen-только")
    print(f"{'вариант':48s} {'bpw':>7s} {'pooled':>9s} {'gemma':>9s} {'Qwen':>9s}")
    for k, v in j.items():
        print(f"{k:48s} {v['bpw']:7.4f} {v['pooled']:9.5f} "
              f"{v.get('gemma', float('nan')):9.5f} {v.get('qwen', float('nan')):9.5f}")


def tbl_int3(j):
    print("\n" + "=" * 132)
    print("3. INT3 (pooled):")
    rows = []
    for k, v in j.items():
        for r in v["curve"]:
            rows.append((r["f"], r["bpw"], r["num"], v["den"]))
        for key, g in v["g16"].items():
            rows.append((f"g16_{key}", g["bpw"], g["num"], v["den"]))
        rows.append(("int3g32", 3.5, v["int3_num"], v["den"]))
        rows.append(("int4g32", 4.5, v["int4_num"], v["den"]))
        rows.append(("int4g16", 5.0, v["int4g16"]["num"], v["den"]))
    agg = {}
    for f, bpw, num, den in rows:
        key = str(f)
        a = agg.setdefault(key, [bpw, 0.0, 0.0])
        a[1] += num
        a[2] += den
    base = np.sqrt(agg["0.0"][1] / agg["0.0"][2])
    for key, (bpw, num, den) in agg.items():
        r = np.sqrt(num / den)
        print(f"{key:10s} bpw {bpw:6.4f} rel {r:9.5f} {100*(r/base-1):+8.1f}%")


if __name__ == "__main__":
    tbl_rot(load("a1_rotation.json"), "1. ПОСТ-H ЗНАКИ (W H) D: 5.0 bpw")
    tbl_rot(load("a1b_rotation_input.json"), "1b. ВХОДНЫЕ ЗНАКИ (W D) H: 5.0 bpw")
    tbl_center(load("a2_center.json"))
    tbl_int3(load("a3_int3.json"))
