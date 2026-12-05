"""GPU lock helper for the shared RX 5700 XT (see .rocmlibs/GPU_PROTOCOL.md).

  py -3.11 lock.py acquire [--ttl 12] [--owner decode-lookahead]
  py -3.11 lock.py check
  py -3.11 lock.py release

Acquire only succeeds if the lock is absent or past its own TTL. Never renews:
release, wait 60 s, acquire again.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
import time
from pathlib import Path

LOCK = Path(r"D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock")
OWNER = "decode-lookahead"


def read() -> tuple[str, float, int, str] | None:
    if not LOCK.exists():
        return None
    txt = LOCK.read_text(encoding="utf-8", errors="replace").strip()
    parts = txt.split()
    if len(parts) < 3:
        return ("<malformed:" + txt + ">", 0.0, 0, txt)
    owner, hhmmss, ttl = parts[0], parts[1], int(parts[2])
    try:
        h, m, s = (int(x) for x in hhmmss.split(":"))
    except ValueError:
        return (owner, 0.0, ttl, txt)
    now = dt.datetime.now()
    stamp = now.replace(hour=h, minute=m, second=s, microsecond=0).timestamp()
    if stamp > now.timestamp() + 60:  # clock skew guard
        stamp -= 86400
    return (owner, stamp, ttl, txt)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["acquire", "check", "release"])
    ap.add_argument("--ttl", type=int, default=12)
    ap.add_argument("--owner", default=OWNER)
    ap.add_argument("--wait", type=float, default=0.0, help="keep retrying for this many seconds")
    a = ap.parse_args()

    deadline = time.time() + a.wait
    while True:
        cur = read()
        if a.action == "check":
            if cur is None:
                print("free")
                return 0
            owner, stamp, ttl, txt = cur
            age = time.time() - stamp
            print(f"held by {owner} for {age:.0f}s, ttl {ttl} min, "
                  f"{'STALE' if age > ttl * 60 else 'FRESH'}: {txt}")
            return 0 if age > ttl * 60 else 1

        if a.action == "release":
            if cur is None:
                print("no lock")
                return 0
            owner = cur[0]
            if owner != a.owner:
                print(f"refusing to release lock held by {owner}", file=sys.stderr)
                return 1
            LOCK.unlink()
            print("released")
            return 0

        # acquire
        if cur is None or (time.time() - cur[1]) > cur[2] * 60:
            now = dt.datetime.now().strftime("%H:%M:%S")
            LOCK.write_text(f"{a.owner} {now} {a.ttl}\n", encoding="utf-8")
            time.sleep(0.3)
            after = read()
            if after and after[0] == a.owner:
                print(f"acquired {a.owner} {now} ttl {a.ttl} min")
                return 0
            print("lost the race", file=sys.stderr)
            if time.time() > deadline:
                return 1
            time.sleep(60)
            continue
        owner, stamp, ttl, txt = cur
        age = time.time() - stamp
        print(f"busy: {txt!r} age {age:.0f}s", file=sys.stderr)
        if time.time() >= deadline:
            return 1
        time.sleep(60)


if __name__ == "__main__":
    sys.exit(main())
