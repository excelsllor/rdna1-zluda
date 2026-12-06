#!/usr/bin/env python3
"""Count the ops of the graphs llama.cpp submits, from a GGML_SCHED_DEBUG=2 log.

usage: py -3.11 parse_sched.py sched.log
Prints, for every graph in the log, the node total and the MUL_MAT total, plus a
per-shape breakdown of the last graph (a single decode token).
"""
import re
import sys
from collections import Counter
from pathlib import Path

NODE = re.compile(r"node #\s*(\d+) \(\s*([A-Z_0-9]+)\):\s+(\S+)\s+\(\s*([^)]*)\)")


def main():
    text = Path(sys.argv[1]).read_text(errors="replace")
    graphs = []
    cur = []
    last_idx = -1
    for line in text.splitlines():
        m = NODE.search(line)
        if m:
            idx = int(m.group(1))
            if idx <= last_idx and cur:
                graphs.append(cur)
                cur = []
            last_idx = idx
            cur.append((m.group(2), m.group(3), m.group(4).strip()))
    if cur:
        graphs.append(cur)

    print(f"graphs found: {len(graphs)}")
    for i, g in enumerate(graphs):
        ops = Counter(op for op, _, _ in g)
        print(f"  graph {i:3d}: nodes={len(g):4d}  MUL_MAT={ops.get('MUL_MAT', 0):3d}  "
              f"GLU={ops.get('GLU', 0):3d}  MUL_MAT_ID={ops.get('MUL_MAT_ID', 0):3d}")

    if not graphs:
        return
    g = graphs[-1]
    ops = Counter(op for op, _, _ in g)
    print("\nlast graph, op histogram:")
    for op, n in ops.most_common():
        print(f"  {op:16s} {n:4d}")
    print("\nlast graph, MUL_MAT shapes:")
    for op, name, shape in g:
        if op == "MUL_MAT":
            print(f"  {name:34s} {shape}")


if __name__ == "__main__":
    main()
