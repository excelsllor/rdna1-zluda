"""Dispatch llama-bench from the bin dir named by $Q4KT_BIN.

quiet_gate.py runs one fixed argv for both sides; the two MMQ kernel variants
(roll p+hh at 15.7 KB and roll-p at 26.4 KB of code) live in separate build/bin
directories, so the side-specific binary is chosen through an env var that
quiet_gate sets per side (--base-env/--cand-env).

Everything after the script name is forwarded verbatim to llama-bench.exe.
"""
import os
import subprocess
import sys
from pathlib import Path

bin_dir = os.environ.get("Q4KT_BIN", r"D:\Ai_Progs\llama.cpp\build-bin\bin_pph")
exe = Path(bin_dir) / "llama-bench.exe"
if not exe.is_file():
    sys.exit(f"run_bench: missing {exe}")

# PATH order matters on this box: the *stock* rocblas.dll must come first or the
# HIP runtime dies with 0xC0000135.  The caller exports it; re-assert it here so
# a direct invocation behaves the same as a gated one.
stock = r"D:\Ai_Progs\rocm-sdk\bin\rocblas.stock"
rocblas_bin = r"D:\Ai_Progs\rocm-sdk\bin"
parts = os.environ.get("PATH", "").split(os.pathsep)
for extra in (rocblas_bin, stock):
    while extra in parts:
        parts.remove(extra)
os.environ["PATH"] = os.pathsep.join([stock, bin_dir, rocblas_bin] + parts)

sys.exit(subprocess.call([str(exe)] + sys.argv[1:]))
