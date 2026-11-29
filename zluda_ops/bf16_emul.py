"""bf16 matmul via fp32 emulation for ZLUDA/RDNA1 (opt-in).

RDNA1 has no native bf16 hardware and rocBLAS routes bf16 GEMM to Half kernels
(~4.3-4.6 TF on RX 5700 XT). The fp32 path runs at 8-9 TF, so casting bf16
operands to fp32, multiplying and casting the result back is faster on this GPU
(measured 1.1x at 1024 up to 1.9x at 8192, 2026-11-29), with the same numerical
error (dominated by the bf16 output rounding).

Trade-off: operands are temporarily promoted to fp32, so peak memory during a
matmul grows (weights themselves stay bf16). For VRAM-tight models use it only
for GEMM-heavy paths (prefill), not for the whole model.

Usage:
    from zluda_ops import bf16_emul
    bf16_emul.install()      # patch torch mm/matmul/bmm/addmm/linear AND the @ operator
    ...
    bf16_emul.uninstall()
Environment shortcut: set ZLUDA_BF16_EMUL=1 before importing zluda_ops.auto.
"""

import torch
import torch.nn.functional as F

_STATE = {"installed": False, "calls": 0}
_ORIG = {}


def _bf16(x):
    return x.to(torch.bfloat16)


def _is_bf16_mm(a, b):
    return a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16


def _emul_mm(a, b):
    if _is_bf16_mm(a, b):
        _STATE["calls"] += 1
        return _bf16(_ORIG["mm"](a.float(), b.float()))
    return _ORIG["mm"](a, b)


def _emul_bmm(a, b):
    if _is_bf16_mm(a, b):
        _STATE["calls"] += 1
        return _bf16(_ORIG["bmm"](a.float(), b.float()))
    return _ORIG["bmm"](a, b)


def _emul_matmul(a, b):
    if _is_bf16_mm(a, b):
        _STATE["calls"] += 1
        return _bf16(_ORIG["matmul"](a.float(), b.float()))
    return _ORIG["matmul"](a, b)


def _emul_addmm(bias, a, b):
    if _is_bf16_mm(a, b):
        _STATE["calls"] += 1
        bias32 = bias.float() if bias is not None else None
        return _bf16(_ORIG["addmm"](bias32, a.float(), b.float()))
    return _ORIG["addmm"](bias, a, b)


def _emul_linear(x, weight, bias=None):
    if _is_bf16_mm(x, weight):
        _STATE["calls"] += 1
        out = _ORIG["linear"](x.float(), weight.float(),
                              bias.float() if bias is not None else None)
        return _bf16(out)
    return _ORIG["linear"](x, weight, bias)


def install():
    """Patch torch matmul ops (functions and Tensor operators) for bf16."""
    if _STATE["installed"]:
        return True
    _ORIG["mm"] = torch.mm
    _ORIG["bmm"] = torch.bmm
    _ORIG["matmul"] = torch.matmul
    _ORIG["addmm"] = torch.addmm
    _ORIG["linear"] = F.linear
    _ORIG["t_matmul"] = torch.Tensor.__matmul__
    _ORIG["t_mm"] = torch.Tensor.mm
    _ORIG["t_bmm"] = torch.Tensor.bmm
    torch.mm = _emul_mm
    torch.bmm = _emul_bmm
    torch.matmul = _emul_matmul
    torch.addmm = _emul_addmm
    F.linear = _emul_linear
    torch.Tensor.__matmul__ = lambda self, other: _emul_matmul(self, other)
    torch.Tensor.mm = lambda self, other: _emul_mm(self, other)
    torch.Tensor.bmm = lambda self, other: _emul_bmm(self, other)
    _STATE["installed"] = True
    return True


def uninstall():
    if not _STATE["installed"]:
        return False
    torch.mm = _ORIG["mm"]
    torch.bmm = _ORIG["bmm"]
    torch.matmul = _ORIG["matmul"]
    torch.addmm = _ORIG["addmm"]
    F.linear = _ORIG["linear"]
    torch.Tensor.__matmul__ = _ORIG["t_matmul"]
    torch.Tensor.mm = _ORIG["t_mm"]
    torch.Tensor.bmm = _ORIG["t_bmm"]
    _STATE["installed"] = False
    return True


def installed():
    return _STATE["installed"]


def stats():
    return {"installed": _STATE["installed"], "calls": _STATE["calls"]}


def auto_install_from_env():
    import os

    if os.environ.get("ZLUDA_BF16_EMUL", "") not in ("", "0", "false", "False"):
        return install()
    return False


__all__ = ["install", "uninstall", "installed", "stats", "auto_install_from_env"]
