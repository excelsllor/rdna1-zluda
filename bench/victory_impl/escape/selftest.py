#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""End-to-end check of the escape-hatch prototype on a real ZLUDA dump.

1. triage the dump with a low HIGH threshold so the module becomes a suspect;
2. write a skip list from it (with a reason);
3. gate the *same* module          -> must refuse (exit 1);
4. gate a byte-different copy      -> must allow  (exit 0).

Run: python bench/victory_impl/escape/selftest.py [dump_dir]
Exit: 0 both gate decisions as expected, 1 otherwise.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DUMP = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "dump"


def run(*args):
    return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True)


def main():
    if not DUMP.is_dir() or not any(DUMP.glob("zluda_*_opt.ll")):
        print(f"no dumps in {DUMP}", file=sys.stderr)
        return 1
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        js, sl = tmp / "suspects.json", tmp / "skip.txt"
        r = run(HERE / "triage.py", "--dir", DUMP, "--json", js, "--skip-list", sl, "--high", "1")
        if r.returncode != 0:
            print(r.stdout, r.stderr, file=sys.stderr)
            return 1
        mod = sorted(DUMP.glob("zluda_*_opt.ll"))[0]
        # attach a reason to every entry, the way an operator would
        lines = [ln if ln.startswith("#") or "|" in ln else ln + "|wave/EXEC-sensitive kernel, mismatches on gfx1010"
                 for ln in sl.read_text().splitlines()]
        sl.write_text("\n".join(lines) + "\n", encoding="utf-8")

        deny = run(HERE / "gate.py", "--skip-list", sl, "--module", mod)
        other = tmp / "other_module.ll"
        other.write_text(mod.read_text(encoding="utf-8") + "\n; one byte different\n", encoding="utf-8")
        allow = run(HERE / "gate.py", "--skip-list", sl, "--module", other)

        print("--- triage ---")
        print(r.stdout.strip())
        print("--- gate on the dumped module (must refuse) ---")
        print(deny.stdout.strip(), f"exit={deny.returncode}")
        print("--- gate on a different module (must allow) ---")
        print(allow.stdout.strip(), f"exit={allow.returncode}")
        ok = deny.returncode == 1 and allow.returncode == 0
        print("SELFTEST", "PASS" if ok else "FAIL")
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
