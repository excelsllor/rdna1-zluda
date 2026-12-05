#!/usr/bin/env python3
"""Compare two test-backend-ops console logs case by case.

    py -3.11 bench/tensile_regress/analyze.py LOG_A LOG_B [--label-a fallback --label-b tuned]

Reports per-case verdict changes (OK/FAIL/not supported), including duplicate case
names (some test cases print the same name twice, so the comparison is per name ->
multiset of verdicts, not per printed line).  Answers "does any test change verdict
between the two worlds", which a pass count alone cannot.
"""
import argparse
import collections
import re
import sys
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;]*m")
CASE = re.compile(r"^\s{2}(\S.*?):\s+(OK|FAIL|not supported.*|skipping large tensors.*|compare failed.*)$")


def norm(v: str) -> str:
    if v.startswith("not supported"):
        return "not supported"
    if v.startswith("skipping"):
        return "skipped"
    if v.startswith("compare failed"):
        return "compare failed"
    return v


def parse(path: Path) -> dict:
    txt = ANSI.sub("", path.read_text(errors="replace"))
    cases = collections.defaultdict(list)
    errors = []
    for ln in txt.splitlines():
        m = CASE.match(ln)
        if m:
            cases[m.group(1)].append(norm(m.group(2)))
            continue
        s = ln.strip()
        if "ERR =" in s or "hipError" in s or "Error in" in s:
            errors.append(s)
    return {"cases": dict(cases), "errors": errors}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--label-a", default="fallback")
    ap.add_argument("--label-b", default="tuned")
    ap.add_argument("--max-show", type=int, default=20)
    args = ap.parse_args()

    A = parse(Path(args.a))
    B = parse(Path(args.b))
    ca, cb = A["cases"], B["cases"]
    flat = lambda c: collections.Counter(v for vs in c.values() for v in vs)
    print(f"A = {args.label_a}: {sum(len(v) for v in ca.values())} cases "
          f"({dict(flat(ca))}) over {len(ca)} names")
    print(f"B = {args.label_b}: {sum(len(v) for v in cb.values())} cases "
          f"({dict(flat(cb))}) over {len(cb)} names")

    only_a = sorted(set(ca) - set(cb))
    only_b = sorted(set(cb) - set(ca))
    changed = sorted(n for n in set(ca) & set(cb)
                     if collections.Counter(ca[n]) != collections.Counter(cb[n]))
    print(f"only in A: {len(only_a)} | only in B: {len(only_b)} | verdict changed: {len(changed)}")
    for n in changed[:args.max_show]:
        print(f"  CHANGED {n}\n    A={ca[n]}  B={cb[n]}")
    for n in only_a[:args.max_show]:
        print(f"  ONLY-A {n}: {ca[n]}")
    for n in only_b[:args.max_show]:
        print(f"  ONLY-B {n}: {cb[n]}")

    ea, eb = set(A["errors"]), set(B["errors"])
    if ea - eb:
        print(f"errors only in A ({len(ea-eb)}):")
        for s in sorted(ea - eb)[:args.max_show]:
            print("  " + s)
    if eb - ea:
        print(f"errors only in B ({len(eb-ea)}):")
        for s in sorted(eb - ea)[:args.max_show]:
            print("  " + s)
    if not changed and not only_a and not only_b:
        print("VERDICT SETS IDENTICAL")
    return 0 if not changed else 1


if __name__ == "__main__":
    sys.exit(main())
