"""Step through what triton's loadBinary does, on the dumped FLA PTX kernel."""
import ctypes
import glob
import os
import sys

import torch  # noqa: F401  (initialises ZLUDA nvcuda/context)
torch.zeros(1, device="cuda")
torch.cuda.synchronize()

lib = ctypes.WinDLL("nvcuda.dll")
lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
lib.cuModuleLoadData.restype = ctypes.c_int
lib.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
lib.cuModuleGetFunction.restype = ctypes.c_int
lib.cuFuncGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]
lib.cuFuncGetAttribute.restype = ctypes.c_int
lib.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
lib.cuDeviceGetAttribute.restype = ctypes.c_int
lib.cuGetErrorString.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
lib.cuGetErrorString.restype = ctypes.c_int


def err(rc):
    msg = ctypes.c_char_p()
    lib.cuGetErrorString(rc, ctypes.byref(msg))
    return f"rc={rc} {msg.value!r}"


def main(path):
    raw = open(path, "rb").read()
    name = None
    for line in raw.decode("utf-8", "replace").splitlines():
        s = line.strip()
        if s.startswith(".visible .entry") or s.startswith(".entry"):
            name = s.split()[-1].split("(")[0]
            break
    print("file:", os.path.basename(path), "bytes:", len(raw), "entry:", name, flush=True)

    mod = ctypes.c_void_p()
    rc = lib.cuModuleLoadData(ctypes.byref(mod), raw)
    print("cuModuleLoadData      ", err(rc), flush=True)
    if rc != 0:
        return
    fun = ctypes.c_void_p()
    rc = lib.cuModuleGetFunction(ctypes.byref(fun), mod, name.encode())
    print("cuModuleGetFunction   ", err(rc), flush=True)
    if rc != 0:
        return
    for attr, label in [(4, "NUM_REGS"), (3, "LOCAL_SIZE_BYTES"), (1, "SHARED_SIZE_BYTES"),
                        (8, "MAX_DYNAMIC_SHARED"), (0, "MAX_THREADS_PER_BLOCK")]:
        val = ctypes.c_int(0)
        rc = lib.cuFuncGetAttribute(ctypes.byref(val), attr, fun)
        print(f"cuFuncGetAttribute {label:<18}", err(rc), "value=", val.value, flush=True)
    for attr, label in [(97, "MAX_SHARED_PER_BLOCK_OPTIN"), (16, "MAX_SHARED_PER_MP"),
                        (81, "MAX_THREADS_PER_MP")]:
        val = ctypes.c_int(0)
        rc = lib.cuDeviceGetAttribute(ctypes.byref(val), attr, 0)
        print(f"cuDeviceGetAttribute {label:<18}", err(rc), "value=", val.value, flush=True)


if __name__ == "__main__":
    files = sys.argv[1:] or glob.glob(os.path.join(os.path.dirname(__file__), "results", "fla_fail_*.ptx"))
    for f in files:
        main(f)
        print("-" * 70, flush=True)
