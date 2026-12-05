"""Serial driver for the lookahead/lookup decode study.

Runs one or more sides on the same prompt and n_predict, collects the achieved
decode speed, and compares the generated text against a greedy reference
(the plain llama-completion side) character by character.

  py -3.11 sweep.py --prompt prompts/prose.txt --n 128 --plain-ref \
      --run lookahead --run lookup --run "sweep:bin/lookahead_w2_n5_g2.exe"
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = [sys.executable]


def run_side(side: str, exe: str, prompt: Path, n: int, tag: str, logdir: Path,
             extra: list[str], fa: str = "0", kv: str = "", ctx: int = 2048,
             lookup_static: str = "") -> dict:
    argv = PY + [str(HERE / "ab_side.py"), side, "--prompt", str(prompt), "--n", str(n),
                 "--ctx", str(ctx), "--fa", fa, "--tag", tag, "--logdir", str(logdir)]
    if exe:
        argv += ["--exe", str(exe)]
    if kv:
        argv += ["--kv", kv]
    if lookup_static:
        argv += ["--lookup-static", lookup_static]
    if extra:
        argv += ["--extra", " ".join(extra)]
    t0 = time.monotonic()
    cp = subprocess.run(argv, capture_output=True, text=True, errors="replace")
    wall = time.monotonic() - t0
    info_path = logdir / f"{tag}.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    info["wall_s"] = round(wall, 2)
    info["rc"] = cp.returncode
    if cp.returncode != 0:
        info["error"] = (cp.stderr or "")[-800:]
    gen_path = logdir / f"{tag}.gen.txt"
    info["gen"] = gen_path.read_text(encoding="utf-8", errors="replace") if gen_path.exists() else ""
    return info


def diff_report(ref: str, cand: str) -> dict:
    if ref is None or cand is None:
        return {"identical": False, "note": "missing text"}
    i = 0
    for a, b in zip(ref, cand):
        if a != b:
            break
        i += 1
    return {
        "identical": ref.strip() == cand.strip(),
        "prefix_chars": i,
        "ref_chars": len(ref.strip()),
        "cand_chars": len(cand.strip()),
        "prefix_frac": round(i / max(1, len(ref.strip())), 4),
        "first_diff": None if i >= min(len(ref), len(cand)) else {
            "ref": ref[max(0, i - 30):i + 40], "cand": cand[max(0, i - 30):i + 40]},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--fa", default="0")
    ap.add_argument("--kv", default="")
    ap.add_argument("--run", action="append", required=True,
                    help="side, or sweep:<exe>")
    ap.add_argument("--lookup-static", default="")
    ap.add_argument("--logdir", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--rep", type=int, default=1, help="repeat every side N times")
    a = ap.parse_args()

    prompt = Path(a.prompt)
    logdir = Path(a.logdir) if a.logdir else HERE / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%H%M%S")

    rows = []
    ref_text = None
    for rep in range(a.rep):
        for spec in a.run:
            side, _, exe = spec.partition(":")
            tag = f"{stamp}-{side}{('-' + Path(exe).stem) if exe else ''}-{prompt.stem}-r{rep}"
            extras = []
            info = run_side(side, exe, prompt, a.n, tag, logdir, extras,
                            fa=a.fa, kv=a.kv, ctx=a.ctx, lookup_static=a.lookup_static)
            row = {"side": side, "exe": exe or None, "rep": rep, "tag": tag,
                   "tok_s": info.get("tok_s"), "n_out": info.get("n_out"),
                   "accept_pct": info.get("accept_pct"), "n_accept": info.get("n_accept"),
                   "n_drafted": info.get("n_drafted"), "ngram": info.get("ngram"),
                   "kv_mib": info.get("kv_mib"), "buf_mib": info.get("buf_mib"),
                   "rc": info.get("rc"), "wall_s": info.get("wall_s"),
                   "prompt_tok_s": info.get("prompt_tok_s")}
            if side == "plain":
                ref_text = info.get("gen", "")
            if ref_text is not None:
                row["match_ref"] = diff_report(ref_text, info.get("gen", ""))
            rows.append(row)
            ts = row["tok_s"]
            print(f"{tag:52s} {ts if ts is None else round(ts,1)} tok/s  "
                  f"acc={row['accept_pct']}  n={row['n_out']}  "
                  f"match={row['match_ref']['prefix_frac'] if 'match_ref' in row else '-'}",
                  flush=True)

    out = Path(a.out) if a.out else logdir / f"sweep-{prompt.stem}-{stamp}.json"
    payload = {"prompt": str(prompt), "n": a.n, "fa": a.fa, "kv": a.kv, "rows": rows,
               "ref_text": ref_text}
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")
    for r in rows:
        print(f"  {r['side']:10s} {'-' if not r['exe'] else Path(r['exe']).stem:24s} "
              f"{str(r['tok_s']):>8s} tok/s  rc={r['rc']}  match={r.get('match_ref', {}).get('prefix_frac')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
