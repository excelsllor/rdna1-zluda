"""FLA (flash-linear-attention) compatibility for ZLUDA on RDNA1.

FLA enables TF32 dots whenever torch reports an NVIDIA compute capability >= 8.
ZLUDA reports sm_86 (for PTX codegen), so FLA emits Triton kernels containing
`mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32`. ZLUDA's PTX parser does
not implement TF32 MMA (and RDNA1 has no tensor cores at all), so those kernels
cannot be loaded: Triton reports `RuntimeError: Triton Error [CUDA]: error`
(the parser silently returns an empty module).

This module switches FLA to IEEE fp32 dots, which ZLUDA supports well:

* sets ``TRITON_F32_DEFAULT=ieee`` so Triton's default fp32 ``tl.dot``
  precision is IEEE instead of TF32;
* flips ``fla.utils.IS_TF32_SUPPORTED`` to ``False`` so FLA's per-module
  precision constants (``SOLVE_TRIL_DOT_PRECISION``, ``CP_DOT_PRECISION``, ...)
  resolve to ``'ieee'`` when those modules are imported;
* rewrites ``tl.constexpr('tf32')`` constants in FLA modules that are already
  imported;
* purges stale Triton cache entries whose PTX still contains TF32 MMA
  instructions (compiled before this patch): such binaries can never load on
  ZLUDA and Triton would otherwise keep reusing them instead of recompiling
  with IEEE precision.

Usage::

    import zluda_ops.fla_compat as fla_compat
    fla_compat.install()

or rely on ``zluda_ops.auto`` (loaded by the venv ``zluda_auto.pth`` when
``ZLUDA_AUTO_OPS=1``), which calls :func:`maybe_install` unless
``ZLUDA_AUTO_FLA=0``.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import sys

_SAVED_CONSTEXPR = []  # (module, attr, original tl.constexpr)
_SAVED_ENV = []  # (name, original value or None)
_ORIG_IS_TF32 = []  # (module, attr, original object)


def _flutter(modules):
    """Yield (module, attr, value) for tl.constexpr('tf32'/'tf32x3') globals."""
    import triton.language as tl

    for name, mod in modules:
        try:
            items = list(vars(mod).items())
        except Exception:  # noqa: BLE001
            continue
        for attr, val in items:
            try:
                if isinstance(val, tl.constexpr) and val.value in ("tf32", "tf32x3"):
                    yield mod, attr, val
            except Exception:  # noqa: BLE001
                continue


def _fla_modules():
    return [
        (name, mod)
        for name, mod in list(sys.modules.items())
        if name == "fla" or name.startswith("fla.")
    ]


def _flip_tf32_constexpr():
    n = 0
    for mod, attr, val in _flutter(_fla_modules()):
        _SAVED_CONSTEXPR.append((mod, attr, val))
        setattr(mod, attr, __import__("triton").language.constexpr("ieee"))
        n += 1
    return n


def _force_env_ieee():
    for name in ("TRITON_F32_DEFAULT",):
        old = os.environ.get(name)
        _SAVED_ENV.append((name, old))
        os.environ[name] = "ieee"


def _triton_cache_dir() -> str:
    # Honour an explicit override ourselves: Triton resolves TRITON_CACHE_DIR
    # when its knobs/cache module is first imported, which may already have
    # happened before this module is imported.
    env = os.environ.get("TRITON_CACHE_DIR")
    if env:
        return env
    try:
        from triton.runtime.cache import default_cache_dir

        return default_cache_dir()
    except Exception:  # noqa: BLE001
        return os.path.join(os.path.expanduser("~"), ".triton", "cache")


def _purge_tf32_kernels(verbose: bool = False) -> int:
    """Delete stale Triton cache directories holding unloadable TF32 MMA PTX.

    Kernels compiled before ``TRITON_F32_DEFAULT``/precision constants were
    forced to IEEE contain ``mma.sync.aligned.m16n8k8...tf32``; ZLUDA's parser
    rejects those instructions, so the cached binary can never load.  Removing
    the entry makes Triton recompile from source with the current (IEEE)
    settings.  Only cache entries whose PTX mentions TF32 MMA are touched.
    """
    if os.environ.get("ZLUDA_FLA_PURGE_CACHE", "1") == "0":
        return 0
    root = _triton_cache_dir()
    if not os.path.isdir(root):
        return 0
    removed = 0
    for entry in os.listdir(root):
        path = os.path.join(root, entry)
        if not os.path.isdir(path):
            continue
        stale = False
        try:
            names = os.listdir(path)
        except OSError:
            continue
        for name in names:
            if not name.endswith(".ptx"):
                continue
            try:
                with open(os.path.join(path, name), "r", errors="ignore") as fh:
                    text = fh.read()
            except OSError:
                continue
            if "mma.sync.aligned.m16n8k8" in text and "tf32" in text:
                stale = True
                break
        if stale:
            shutil.rmtree(path, ignore_errors=True)
            removed += 1
    if verbose and removed:
        print(
            f"zluda_ops.fla_compat: purged {removed} stale TF32 kernel cache "
            f"entr{'y' if removed == 1 else 'ies'} from {root}",
            flush=True,
        )
    return removed


def install(verbose: bool = False) -> bool:
    """Patch FLA to use IEEE fp32 dots. Returns True if FLA is installed."""
    if os.environ.get("ZLUDA_FLA_DISABLE") == "1":
        return False
    try:
        import fla.utils as fla_utils  # noqa: F401
    except Exception:  # noqa: BLE001
        return False

    _force_env_ieee()

    _ORIG_IS_TF32.append((fla_utils, "IS_TF32_SUPPORTED", fla_utils.IS_TF32_SUPPORTED))
    fla_utils.IS_TF32_SUPPORTED = False
    try:
        import fla.utils.hardware as hw

        _ORIG_IS_TF32.append((hw, "IS_TF32_SUPPORTED", hw.IS_TF32_SUPPORTED))
        hw.IS_TF32_SUPPORTED = False
    except Exception:  # noqa: BLE001
        pass

    flipped = _flip_tf32_constexpr()
    _purge_tf32_kernels(verbose=verbose)
    if verbose:
        print(
            f"zluda_ops.fla_compat: IS_TF32_SUPPORTED=False, "
            f"TRITON_F32_DEFAULT=ieee, flipped {flipped} tf32 constexpr(s)",
            flush=True,
        )
    return True


def maybe_install(verbose: bool = False) -> bool:
    """Install only if FLA is importable in this environment."""
    if os.environ.get("ZLUDA_FLA_DISABLE") == "1":
        return False
    try:
        if importlib.util.find_spec("fla") is None:
            return False
    except (ImportError, ValueError):
        return False
    return install(verbose=verbose)


def installed() -> bool:
    return bool(_SAVED_CONSTEXPR or _ORIG_IS_TF32 or _SAVED_ENV)


def uninstall() -> bool:
    """Restore original environment and FLA module state."""
    for mod, attr, original in reversed(_SAVED_CONSTEXPR):
        try:
            setattr(mod, attr, original)
        except Exception:  # noqa: BLE001
            pass
    del _SAVED_CONSTEXPR[:]
    for mod, attr, original in reversed(_ORIG_IS_TF32):
        try:
            setattr(mod, attr, original)
        except Exception:  # noqa: BLE001
            pass
    del _ORIG_IS_TF32[:]
    for name, old in reversed(_SAVED_ENV):
        if old is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = old
    del _SAVED_ENV[:]
    return True


__all__ = ["install", "maybe_install", "uninstall", "installed"]
