"""One measurement side for the decode-lookahead/lookup study.

Runs either llama-completion.exe (greedy baseline), llama-lookahead.exe or
llama-lookup.exe on a fixed prompt with greedy sampling, extracts the achieved
decode speed, writes the full log + generated text, and prints exactly one
llama-bench-shaped line so that bench/quiet_gate.py can A/B two sides:

    tg128 = 143.10 +- 0.00

Usage:
  py -3.11 ab_side.py plain     --prompt prompts/prose.txt --n 128 [--extra "-fa 1"]
  py -3.11 ab_side.py lookahead --prompt prompts/prose.txt --n 128
  py -3.11 ab_side.py lookup    --prompt prompts/code.txt  --n 128 --lookup-static F:\\rocm\\ngram.bin
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROCM = Path(r"D:\Ai_Progs\rocm-sdk")
BUILD = Path(r"D:\Ai_Progs\llama.cpp\build-scratch\bin")
TENSILE = Path(r"F:\rocm\tensile-tuned")
MODEL = Path(r"F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf")
LOGS = HERE / "logs"

EXES = {
    "plain":     "llama-completion.exe",
    "lookahead": "llama-lookahead.exe",
    "lookup":    "llama-lookup.exe",
}

# greedy everywhere: a speculative method can only be called lossless against greedy
GREEDY = ["--temp", "0", "--top-k", "0", "--top-p", "1", "--min-p", "0",
          "--repeat-penalty", "1", "--dry-multiplier", "0", "--xtc-probability", "0"]

ANSI = re.compile(r"\x1b\[[0-9;]*m")

RE_EVAL = re.compile(
    r"(?:llama_perf_context_print|common_perf_print):\s+eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s+runs\s*"
    r"\(\s*([0-9.]+)\s*ms per token,\s*([0-9.]+)\s+tokens per second\)")
RE_PROMPT_EVAL = re.compile(
    r"(?:llama_perf_context_print|common_perf_print):\s+prompt eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s+tokens")
RE_DECODED = re.compile(r"decoded\s+(\d+)\s+tokens in\s+([0-9.]+)\s+seconds, speed:\s+([0-9.]+)\s+t/s")
RE_ENCODED = re.compile(r"encoded\s+(\d+)\s+tokens in\s+([0-9.]+)\s+seconds, speed:\s+([0-9.]+)\s+t/s")
RE_ACCEPT = re.compile(r"accept\s*=\s*([0-9.]+)%")
RE_NACCEPT = re.compile(r"n_accept\s*=\s*(\d+)")
RE_NDRAFT = re.compile(r"n_drafted\s*=\s*(\d+)")
RE_NGRAM = re.compile(r"\b([WNG]) =\s+(\d+)\s*$", re.M)
RE_KV = re.compile(r"(KV cache|kv_cache|K cache|V cache)[^\n]*?size\s*=\s*([0-9.]+)\s*MiB")
RE_BUF = re.compile(r"(model buffer size|compute buffer size|CPU_Mapped model buffer size)\s*=\s*([0-9.]+)\s*MiB")


def build_env() -> dict:
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([str(ROCM / "bin" / "rocblas.stock"),
                                   str(ROCM / "bin"), str(BUILD), env.get("PATH", "")])
    env["ROCBLAS_TENSILE_LIBPATH"] = str(TENSILE) if (TENSILE / "TensileLibrary_lazy_gfx1010.dat").exists() \
        else str(ROCM / "bin" / "rocblas" / "library")
    # keep llama.cpp chatter complete and deterministic
    for k in ("LLAMA_ARG_TEMPERATURE", "LLAMA_ARG_TOP_K", "LLAMA_ARG_TOP_P", "LLAMA_ARG_MIN_P"):
        env.pop(k, None)
    return env


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("side", choices=sorted(EXES))
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--fa", default="0")
    ap.add_argument("--kv", default="", help="e.g. 'q8_0:q8_0' -> -ctk q8_0 -ctv q8_0")
    ap.add_argument("--extra", default="", help="extra argv, shell-split")
    ap.add_argument("--lookup-static", default="")
    ap.add_argument("--lookup-dynamic", default="")
    ap.add_argument("--draft-max", type=int, default=8, help="lookup: max drafted tokens per step")
    ap.add_argument("--tag", default="")
    ap.add_argument("--logdir", default="")
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--exe", default="", help="override the executable (sweep builds)")
    ap.add_argument("--quiet", action="store_true", help="do not print the tg line (smoke runs)")
    ap.add_argument("--dry-run", action="store_true", help="print the argv and exit")
    args = ap.parse_args()

    logdir = Path(args.logdir) if args.logdir else LOGS
    logdir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"{args.side}-{Path(args.prompt).stem}-n{args.n}"

    exe = Path(args.exe) if args.exe else BUILD / EXES[args.side]
    if not exe.exists():
        print(f"ERROR: missing {exe}", file=sys.stderr)
        return 2

    argv = [str(exe), "-m", str(MODEL), "-ngl", "99", "-fa", args.fa,
            "-c", str(args.ctx), "-n", str(args.n),
            "-f", str(Path(args.prompt).resolve()),
            "--ignore-eos"] + GREEDY
    if args.side == "plain":
        argv += ["-no-cnv", "--no-display-prompt"]
    if args.kv:
        ctk, ctv = args.kv.split(":")
        argv += ["-ctk", ctk, "-ctv", ctv]
    if args.side == "lookup":
        argv += ["--spec-draft-n-max", str(args.draft_max)]
        if args.lookup_static:
            argv += ["-lcs", args.lookup_static]
        dyn = args.lookup_dynamic
        if dyn:
            # a per-run dynamic cache: a warm file from a previous run would
            # silently make later runs faster
            p = Path(dyn)
            for f in (p, p.with_suffix(p.suffix + ".orig")):
                if f.exists():
                    f.unlink()
            argv += ["-lcd", dyn]
    if args.extra:
        import shlex
        argv += shlex.split(args.extra)

    env = build_env()
    if args.dry_run:
        print(subprocess.list2cmdline(argv))
        print(f"PATH0={env['PATH'].split(os.pathsep)[0]}  TENSILE={env['ROCBLAS_TENSILE_LIBPATH']}")
        return 0
    t0 = time.monotonic()
    try:
        cp = subprocess.run(argv, env=env, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=args.timeout)
    except subprocess.TimeoutExpired as e:
        (logdir / f"{tag}.log").write_text((e.stdout or "") + "\n[timeout]\n" + (e.stderr or ""),
                                           encoding="utf-8", errors="replace")
        print(f"ERROR: timeout after {args.timeout}s ({tag})", file=sys.stderr)
        return 3
    wall = time.monotonic() - t0

    out, err = cp.stdout or "", cp.stderr or ""
    (logdir / f"{tag}.log").write_text(
        f"$ {subprocess.list2cmdline(argv)}\nwall={wall:.2f}s rc={cp.returncode}\n"
        f"----- stdout -----\n{out}\n----- stderr -----\n{err}\n", encoding="utf-8", errors="replace")

    speed = n_out = enc_speed = prompt_speed = None
    m = RE_EVAL.search(err)
    if m:
        n_out = int(m.group(2))
        speed = float(m.group(4))
    m2 = RE_DECODED.search(err)
    if m2:
        n_out = int(m2.group(1))
        speed = float(m2.group(3))
    m3 = RE_ENCODED.search(err)
    if m3:
        enc_speed = float(m3.group(3))
    m4 = RE_PROMPT_EVAL.search(err)
    if m4 and float(m4.group(1)) > 0:
        prompt_speed = int(m4.group(2)) / (float(m4.group(1)) / 1000.0)

    # generated text: stdout only (perf/log lines go to stderr in this revision),
    # minus the prompt echo, ANSI-free
    gen = ANSI.sub("", out)
    prompt_text = Path(args.prompt).read_text(encoding="utf-8")
    if args.side != "plain":
        key = prompt_text.strip()[-40:]
        i = gen.find(key)
        if i >= 0:
            gen = gen[i + len(key):]
    (logdir / f"{tag}.gen.txt").write_text(gen, encoding="utf-8")

    info = {
        "tag": tag, "side": args.side, "prompt": str(args.prompt), "n": args.n,
        "fa": args.fa, "kv": args.kv, "extra": args.extra, "rc": cp.returncode,
        "wall_s": round(wall, 2), "tok_s": speed, "n_out": n_out,
        "prompt_tok_s": prompt_speed, "enc_tok_s": enc_speed,
        "kv_mib": [float(x[1]) for x in RE_KV.findall(err)],
        "buf_mib": {x[0]: float(x[1]) for x in RE_BUF.findall(err)},
        "ngram": {x[0]: int(x[1]) for x in RE_NGRAM.findall(err)},
        "accept_pct": [float(x) for x in RE_ACCEPT.findall(err)],
        "n_accept": [int(x) for x in RE_NACCEPT.findall(err)],
        "n_drafted": [int(x) for x in RE_NDRAFT.findall(err)],
        "argv": argv,
    }
    (logdir / f"{tag}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    if cp.returncode != 0 or speed is None:
        tail = "\n".join((err or out).splitlines()[-12:])
        print(f"ERROR: {tag} rc={cp.returncode} speed={speed}\n{tail}", file=sys.stderr)
        return 4
    if not args.quiet:
        print(f"tg{n_out} = {speed:.2f} \u00b1 0.00")
    print(f"[{tag}] {speed:.2f} tok/s  n={n_out}  appear={info['accept_pct']} "
          f"ngram={info['ngram']}  kv={info['kv_mib']}  wall={wall:.1f}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
