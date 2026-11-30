#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Разбор лога реплики (logs/*.log) -> qb_gpu.json для отчёта.

Агрегация: для каждого (вариант, nw, rw) суммируем байты и время по всем формам,
чтобы получить один ГБ/с на вариант; per-shape значения остаются в rows_shapes.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(paths):
    rows = []
    shapes = []
    for path in paths:
        raw = (HERE / path).read_bytes()
        if raw[:2] == b"\xff\xfe":
            txt = raw.decode("utf-16-le", errors="replace")
        elif raw[:2] == b"\xfe\xff":
            txt = raw.decode("utf-16-be", errors="replace")
        else:
            txt = raw.decode("utf-8", errors="replace")
        cur = None
        for ln in txt.splitlines():
            m = re.match(r"###\s+(.+?)\s+N=(\d+)\s+K=(\d+)\s+groups/row=(\d+)", ln)
            if m:
                cur = dict(shape=m.group(1).strip(), N=int(m.group(2)),
                           K=int(m.group(3)), gpr=int(m.group(4)))
                shapes.append(cur)
                continue
            m = re.match(r"\s{2}(\S+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)%\s+([\d.]+)"
                         r"\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.]+)", ln)
            if m and cur:
                rows.append(dict(shape=cur["shape"], N=cur["N"], K=cur["K"], name=m.group(1),
                                 nw=int(m.group(2)), rw=int(m.group(3)), ms=float(m.group(4)),
                                 gbs=float(m.group(5)), pct=float(m.group(6)),
                                 rel=float(m.group(8)), isa=float(m.group(10))))
    if not rows:
        print("no rows parsed")
        return 1
    # агрегируем по (name, nw, rw): сумма байт / сумма времени
    agg = {}
    bpw = {}
    for r in rows:
        key = (r["name"], r["nw"], r["rw"])
        b = r["N"] * r["K"] * 0.0
        a = agg.setdefault(key, dict(bytes=0.0, time=0.0, rel=0.0, isa=[]))
        a["bytes"] += r["gbs"] * r["ms"] * 1e6     # GB/s * ms = MB*1e-3 -> bytes*1e-6
        a["time"] += r["ms"]
        a["rel"] = max(a["rel"], r["rel"])
        a["isa"].append(r["isa"])
    out_rows = []
    for (name, nw, rw), a in agg.items():
        gbs = a["bytes"] / a["time"] / 1e6          # -> GB/s (взвешенное по времени среднее)
        out_rows.append(dict(name=name, nw=nw, rw=rw, gbs=gbs, pct=gbs / 421.0 * 100.0,
                             isa=sum(a["isa"]) / len(a["isa"]), rel=a["rel"]))
    out_rows.sort(key=lambda r: (-r["gbs"]))
    best = {}
    for r in out_rows:
        if r["name"] not in best or r["gbs"] > best[r["name"]]["gbs"]:
            best[r["name"]] = r
    # лучший конфиг на каждую форму отдельно
    per_shape = {}
    for r in rows:
        key = (r["shape"], r["name"])
        if key not in per_shape or r["gbs"] > per_shape[key]["gbs"]:
            per_shape[key] = r
    data = dict(rows=[dict(name=k, bpw=0.0, gbs=v["gbs"], pct=v["pct"], isa=v["isa"],
                           rel=v["rel"], nw=v["nw"], rw=v["rw"]) for k, v in best.items()],
                rows_all=out_rows, rows_shapes=rows,
                per_shape=[dict(shape=k[0], name=k[1], gbs=v["gbs"], pct=v["pct"],
                                isa=v["isa"], nw=v["nw"], rw=v["rw"],
                                N=v["N"], K=v["K"]) for k, v in per_shape.items()])
    (HERE / "qb_gpu.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(f"parsed {len(rows)} rows, {len(shapes)} shapes -> qb_gpu.json")
    for k, v in best.items():
        print(f"  {k:7s} best nw={v['nw']} rw={v['rw']}  {v['gbs']:.1f} GB/s "
              f"({v['pct']:.1f}%)  ISA/grp {v['isa']:.0f}  rel_fro {v['rel']:.2e}")
    print("per shape (best config each):")
    for k, v in sorted(per_shape.items()):
        print(f"  {k[0]:24s} {k[1]:6s} {v['gbs']:7.1f} GB/s  nw={v['nw']} rw={v['rw']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] if len(sys.argv) > 1 else [r"logs\bench1.log"]))
