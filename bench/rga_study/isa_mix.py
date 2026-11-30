# -*- coding: utf-8 -*-
"""Static instruction mix per kernel from an ISA disassembly dump.

Counts issued instructions per category (VALU / VMEM / SALU / LDS / other) from
`llvm-objdump -d` output or from RGA `--isa` output.  This is the denominator
side of a roofline model: it gives instructions-per-byte, not instruction cost
(latency/issue rate tables still have to come from the RDNA ISA reference).

Usage: python isa_mix.py <dump.txt> [--json out.json]
"""
import json
import re
import sys

CATS = [
    ("VALU", re.compile(r"^v_")),
    ("LDS", re.compile(r"^(ds_|v_readlane|v_writelane)")),
    ("VMEM", re.compile(r"^(global_|buffer_|flat_|scratch_|image_|tbuffer_)")),
    ("SMEM", re.compile(r"^(s_load|s_store|s_buffer_load|s_buffer_store)")),
    ("SALU", re.compile(r"^s_[a-z]")),
    ("BRANCH", re.compile(r"^(s_branch|s_cbranch|s_setpc|s_swappc|s_endpgm)")),
]

LABEL = re.compile(r"^(?:[0-9a-f]{16} <(.+)>:|@kernel (.+):|Disassembly for \"(.+)\")")


def classify(mnem):
    for name, rx in CATS:
        if rx.match(mnem):
            return name
    return "OTHER"


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    path = argv[1]
    out_json = None
    if "--json" in argv:
        out_json = argv[argv.index("--json") + 1]

    cur, res = None, {}
    for line in open(path, encoding="utf-8", errors="replace"):
        m = LABEL.match(line.strip())
        if m:
            cur = next(g for g in m.groups() if g)
            res.setdefault(cur, {})
            continue
        s = line.split("//")[0].strip()
        if not s or cur is None:
            continue
        mnem = s.split()[0]
        if not re.match(r"^[a-z][a-z0-9_]*$", mnem):
            continue
        c = classify(mnem)
        res[cur][c] = res[cur].get(c, 0) + 1

    rows = []
    for k, v in res.items():
        tot = sum(v.values())
        if not tot:
            continue
        rows.append(dict(kernel=k, total=tot, **{c: v.get(c, 0) for c, _ in CATS},
                         OTHER=v.get("OTHER", 0)))
    rows.sort(key=lambda r: -r["total"])

    w = max([len(r["kernel"]) for r in rows] + [6])
    print("%-*s %6s %6s %6s %6s %6s %6s %6s" %
          (w, "kernel", "total", "VALU", "VMEM", "SALU", "SMEM", "LDS", "OTHER"))
    for r in rows:
        print("%-*s %6d %6d %6d %6d %6d %6d %6d" %
              (w, r["kernel"], r["total"], r["VALU"], r["VMEM"], r["SALU"],
               r["SMEM"], r["LDS"], r["OTHER"]))
    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
        print("\nwrote %s (%d kernels)" % (out_json, len(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
