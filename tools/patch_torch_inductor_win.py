#!/usr/bin/env python
"""Enable parallel Inductor compilation on Windows.

Why
---
PyTorch's Inductor compiles Triton kernels in a pool of worker processes
(``AsyncCompile.process_pool``).  On POSIX the pool is implemented by
``SubprocPool``: one persistent worker process per thread, connected through
``os.pipe()`` pairs which are passed to ``subprocess.Popen`` with ``pass_fds``.
Windows ``subprocess.Popen`` does not support ``pass_fds``, so the pool fails
with ``AssertionError: pass_fds not supported on Windows.``  The fallback
(``TORCHINDUCTOR_WORKER_START=spawn``) uses ``ProcessPoolExecutor``, but every
worker imports torch from scratch (seconds of startup), and the user script must
be guarded by ``if __name__ == "__main__"``; measured end-to-end it is slower
than sequential compilation.

What
----
This tool patches ``torch/_inductor/async_compile.py`` inside the *active*
Python environment so that, on Windows, the "process" pool becomes a
``ThreadPoolExecutor`` (``AsyncCompile.pool()``): Triton and its LLVM backend
release the GIL while generating code, so several kernels still compile
concurrently.  The POSIX code path is left untouched.

Measured on an RX 5700 XT / RDNA1 (12-layer MLP with gelu/silu/tanh/relu +
layer_norm + softmax, fresh caches, 3 runs): 8.30 s average with 1 thread,
7.12 s with 8 threads (1.16x).  Models whose compile time is dominated by
Triton codegen gain more.

Usage
-----
    venv\\Scripts\\python.exe tools\\patch_torch_inductor_win.py          # apply
    venv\\Scripts\\python.exe tools\\patch_torch_inductor_win.py --check  # status
    venv\\Scripts\\python.exe tools\\patch_torch_inductor_win.py --revert # undo

On success the tool writes ``<repo>\\.inductor_parallel`` containing the worker
count; ``run-zluda.cmd`` uses it to set ``TORCHINDUCTOR_COMPILE_THREADS`` when
the variable is not already defined, so patched environments compile in
parallel without extra setup.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

MARKER_NAME = ".inductor_parallel"

OLD = "            pool = SubprocPool(get_compile_threads())"
NEW = '''            if sys.platform == "win32":
                # Windows: subprocess.Popen(pass_fds=...) is POSIX-only, so the
                # persistent SubprocPool cannot be started. The spawn
                # ProcessPoolExecutor needs an __main__ guard and pays a multi-second
                # torch import per worker, which makes it slower than sequential
                # compilation in practice. Compile in threads instead: Triton and
                # its LLVM backend release the GIL, so compilations still overlap.
                # (patched by tools/patch_torch_inductor_win.py)
                pool = AsyncCompile.pool()
            else:
                # Wrapper around ProcessPoolExecutor forks in a new process we control
                pool = SubprocPool(get_compile_threads())'''

PATCHED_MARKER = "patched by tools/patch_torch_inductor_win.py"


def torch_dir(python: Path | None, explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    import importlib.util

    spec = importlib.util.find_spec("torch")
    if spec is None or not spec.origin:
        raise SystemExit(
            "torch is not importable from this Python; run the tool with the "
            "interpreter of the target environment (e.g. venv\\Scripts\\python.exe)"
        )
    return Path(spec.origin).resolve().parent


def async_compile_path(torch: Path) -> Path:
    path = torch / "_inductor" / "async_compile.py"
    if not path.is_file():
        raise SystemExit(f"not found: {path}")
    return path


def apply(torch: Path, threads: int, marker: Path) -> int:
    path = async_compile_path(torch)
    text = path.read_text(encoding="utf-8")
    if PATCHED_MARKER in text:
        print(f"already patched: {path}")
        write_marker(marker, threads)
        return 0
    if text.count(OLD) != 1:
        print(f"error: expected exactly one {OLD!r} in {path}, found {text.count(OLD)}")
        return 1
    backup = path.with_suffix(".py.bak_winpar")
    if not backup.exists():
        shutil.copy2(path, backup)
        print(f"backup: {backup}")
    path.write_text(text.replace(OLD, NEW), encoding="utf-8")
    print(f"patched: {path}")
    write_marker(marker, threads)
    return 0


def write_marker(marker: Path, threads: int) -> None:
    marker.write_text(f"{threads}\n", encoding="utf-8")
    print(f"marker: {marker} (threads={threads})")


def revert(torch: Path, marker: Path) -> int:
    path = async_compile_path(torch)
    backup = path.with_suffix(".py.bak_winpar")
    if PATCHED_MARKER not in path.read_text(encoding="utf-8"):
        print(f"not patched: {path}")
    elif not backup.exists():
        print(f"error: patched but backup is missing: {backup}")
        return 1
    else:
        shutil.copy2(backup, path)
        print(f"restored from backup: {path}")
    if marker.exists():
        marker.unlink()
        print(f"removed marker: {marker}")
    return 0


def check(torch: Path, marker: Path) -> int:
    path = async_compile_path(torch)
    patched = PATCHED_MARKER in path.read_text(encoding="utf-8")
    print(f"async_compile.py: {'patched' if patched else 'unpatched'} ({path})")
    print(f"marker: {'present' if marker.exists() else 'absent'} ({marker})")
    return 0 if patched else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torch-dir", help="torch package directory (default: from import)")
    parser.add_argument("--threads", type=int, default=8, help="worker count written to the marker (default 8)")
    parser.add_argument("--marker", help=f"path of the {MARKER_NAME} marker (default: <repo>/{MARKER_NAME})")
    parser.add_argument("--check", action="store_true", help="report status and exit")
    parser.add_argument("--revert", action="store_true", help="restore the original file")
    args = parser.parse_args()

    torch = torch_dir(None, args.torch_dir)
    marker = Path(args.marker).resolve() if args.marker else Path(__file__).resolve().parent.parent / MARKER_NAME
    if args.threads < 1:
        raise SystemExit("--threads must be >= 1")

    if args.revert:
        return revert(torch, marker)
    if args.check:
        return check(torch, marker)
    return apply(torch, args.threads, marker)


if __name__ == "__main__":
    sys.exit(main())
