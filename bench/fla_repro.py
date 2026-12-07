"""Reproduce FLA chunk-kernel load failure and capture the exact CUDA/ZLUDA error."""
import ctypes
import os
import traceback

os.environ.setdefault("TRITON_ALWAYS_COMPILE", "1")
import torch  # noqa: E402  (must load ZLUDA nvcuda first)
import triton  # noqa: E402
from triton.runtime import driver  # noqa: E402

DEV = "cuda"
H, K, V = 4, 32, 32
B, T = 2, 64
DT = torch.float16

# ---- wrap kernel binary loading ------------------------------------------
utils = driver.active.utils
orig_load = utils.load_binary


def probe_load(name, data, shared, device):
    print(f"[load] name={name} shared={shared} bytes={len(data)} head={data[:12]!r}", flush=True)
    try:
        return orig_load(name, data, shared, device)
    except Exception as exc:  # noqa: BLE001
        print(f"[load] FAILED {name}: {exc}", flush=True)
        try:
            lib = ctypes.WinDLL("nvcuda.dll")
            lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
            lib.cuModuleLoadData.restype = ctypes.c_int
            lib.cuGetErrorString.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
            lib.cuGetErrorString.restype = ctypes.c_int
            mod = ctypes.c_void_p()
            rc = lib.cuModuleLoadData(ctypes.byref(mod), data)
            msg = ctypes.c_char_p()
            lib.cuGetErrorString(rc, ctypes.byref(msg))
            print(f"[load] manual cuModuleLoadData rc={rc} msg={msg.value!r} module={mod.value}", flush=True)
        except Exception as inner:  # noqa: BLE001
            print(f"[load] manual load crashed: {inner}", flush=True)
        dump = os.path.join(os.path.dirname(__file__), "results", f"fla_fail_{name}.ptx")
        with open(dump, "wb") as f:
            f.write(data)
        print(f"[load] dumped {dump}", flush=True)
        raise


utils.load_binary = probe_load

# ---- log autotune configs ------------------------------------------------
from triton.runtime.autotuner import Autotuner  # noqa: E402

orig_bench = Autotuner._bench
bench_count = {"n": 0}


def probe_bench(self, *args, **kwargs):
    bench_count["n"] += 1
    cfg = kwargs.get("config")
    desc = None
    if cfg is not None:
        desc = f"kwargs={getattr(cfg, 'kwargs', None)} warps={getattr(cfg, 'num_warps', None)} stages={getattr(cfg, 'num_stages', None)}"
    print(f"[autotune] try #{bench_count['n']} {desc}", flush=True)
    try:
        return orig_bench(self, *args, **kwargs)
    except Exception:  # noqa: BLE001
        print(f"[autotune] config FAILED: {desc}", flush=True)
        raise


Autotuner._bench = probe_bench

torch.manual_seed(0)
q = torch.randn(B, T, H, K, device=DEV, dtype=DT)
k = torch.randn(B, T, H, K, device=DEV, dtype=DT)
v = torch.randn(B, T, H, V, device=DEV, dtype=DT)
g = torch.nn.functional.logsigmoid(torch.randn(B, T, H, K, device=DEV, dtype=DT))
beta = torch.rand(B, T, H, device=DEV, dtype=DT)

# ---- raw ops with correct shapes ---------------------------------------
from fla.ops.gla import chunk_gla  # noqa: E402

try:
    o = chunk_gla(q, k, v, g)
    print("OK chunk_gla", o[0].shape, "err vs torch? (skipped)", flush=True)
except Exception:  # noqa: BLE001
    print("FAIL chunk_gla\n" + "\n".join(traceback.format_exc().splitlines()[-8:]), flush=True)

from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa: E402

try:
    o = chunk_gated_delta_rule(q, k, v, g[..., 0].contiguous(), beta)
    print("OK chunk_gated_delta_rule", o[0].shape, flush=True)
except Exception:  # noqa: BLE001
    print("FAIL chunk_gated_delta_rule\n" + "\n".join(traceback.format_exc().splitlines()[-8:]), flush=True)

print("DONE", flush=True)
