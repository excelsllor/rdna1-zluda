"""Hard exit helper for the ZLUDA/RDNA1 stack (teardown-crash workaround).

Symptom: after cuFFT/cuSPARSE use, the process aborts during DLL_PROCESS_DETACH
(exit code -1073740791 / 0xC0000409, faulting module ucrtbase.dll, BEX64). The
crash is in the vendor FFT/sparse DLL detach path and is independent of the
ZLUDA DllMain (disabling its detach hook did not change the behaviour).

Workaround: flush the standard streams and terminate the process with
TerminateProcess, which skips DLL detach. This keeps exit codes sane for
scripts/CI. Call it at the end of a successful run, or install it as an atexit
handler via `install_atexit()` (opt-in; enable with ZLUDA_HARD_EXIT=1).

Usage:
    from zluda_ops.exit import hard_exit, install_atexit
    hard_exit(0)                 # explicit, after flushing your output
    install_atexit()             # or install once, exit normally afterwards
"""

import os
import sys


def hard_exit(code: int = 0):
    """Flush stdout/stderr and terminate without running DLL detach."""
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:  # noqa: BLE001
        pass
    if os.name == "nt":
        import ctypes

        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        k32.TerminateProcess(k32.GetCurrentProcess(), code & 0xFFFFFFFF)
    os._exit(code)


def install_atexit():
    """Register hard_exit as the last atexit handler (Windows only)."""
    if os.name != "nt":
        return False
    import atexit

    atexit.register(hard_exit, 0)
    return True


def auto_install_from_env():
    if os.environ.get("ZLUDA_HARD_EXIT", "") not in ("", "0", "false", "False"):
        return install_atexit()
    return False


__all__ = ["hard_exit", "install_atexit", "auto_install_from_env"]
