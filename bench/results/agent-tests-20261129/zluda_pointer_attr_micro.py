"""Micro-diagnostic: why does cudart's cudaPointerGetAttributes report type=3?

Queries the same pointers at three layers:
  - real cudart64_110.dll (torch's runtime): cudaPointerGetAttributes
  - ZLUDA nvcuda.dll (driver API): cuPointerGetAttribute(s)
  - amdhip64_7.dll (HIP runtime): hipPointerGetAttribute
No torch runtime is used; cudart itself allocates the buffers.
"""

import ctypes
import json
from pathlib import Path

CUDART = r"G:\zluda\venv\Lib\site-packages\torch\lib\cudart64_110.dll"
NVCUDA = r"G:\zluda\target\release\nvcuda.dll"
HIP = r"G:\zluda\hip\bin\amdhip64_7.dll"
OUT = Path(r"G:\zluda\bench\results\infra\pointer_attr_micro.json")

SENT = 0x7FFFFFFF
rows = {}


def save():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=1), encoding="utf-8")


def add(key, val):
    rows[key] = val
    save()
    print(f"{key}: {json.dumps(val)}", flush=True)
    return val


# ---------------------------------------------------------------- cudart ----
cudart = ctypes.CDLL(CUDART)


class CudaPointerAttributes(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("device", ctypes.c_int),
                ("devicePointer", ctypes.c_void_p), ("hostPointer", ctypes.c_void_p)]


cudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
cudart.cudaMalloc.restype = ctypes.c_int
cudart.cudaHostAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
cudart.cudaHostAlloc.restype = ctypes.c_int
cudart.cudaFree.argtypes = [ctypes.c_void_p]
cudart.cudaFree.restype = ctypes.c_int
cudart.cudaFreeHost.argtypes = [ctypes.c_void_p]
cudart.cudaFreeHost.restype = ctypes.c_int
cudart.cudaPointerGetAttributes.argtypes = [ctypes.POINTER(CudaPointerAttributes), ctypes.c_void_p]
cudart.cudaPointerGetAttributes.restype = ctypes.c_int
cudart.cudaGetLastError.restype = ctypes.c_int


def cudart_attrs(label, ptr):
    a = CudaPointerAttributes()
    rc = int(cudart.cudaPointerGetAttributes(ctypes.byref(a), ctypes.c_void_p(ptr)))
    last = int(cudart.cudaGetLastError())
    return add("cudart_cudaPointerGetAttributes:" + label, {
        "ptr": f"0x{ptr:x}", "rc": rc, "last_error": last,
        "type": int(a.type), "device": int(a.device),
        "devicePointer": f"0x{a.devicePointer:x}" if a.devicePointer else None,
        "hostPointer": f"0x{a.hostPointer:x}" if a.hostPointer else None})


dev_raw = ctypes.c_void_p()
host_raw = ctypes.c_void_p()
rc_malloc = int(cudart.cudaMalloc(ctypes.byref(dev_raw), 1 << 20))
rc_host = int(cudart.cudaHostAlloc(ctypes.byref(host_raw), 1 << 20, 0))
add("cudaMalloc", {"rc": rc_malloc, "ptr": f"0x{dev_raw.value:x}" if dev_raw.value else None})
add("cudaHostAlloc", {"rc": rc_host, "ptr": f"0x{host_raw.value:x}" if host_raw.value else None})
cudart_attrs("cudaMalloc_buffer", int(dev_raw.value))
cudart_attrs("cudaHostAlloc_buffer", int(host_raw.value))

# ---------------------------------------------------------------- driver ----
nv = ctypes.CDLL(NVCUDA)
nv.cuPointerGetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_ulonglong]
nv.cuPointerGetAttribute.restype = ctypes.c_int
nv.cuPointerGetAttributes.argtypes = [
    ctypes.c_uint, ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_void_p), ctypes.c_ulonglong]
nv.cuPointerGetAttributes.restype = ctypes.c_int


def drv_singular(label, ptr, attr, size=4):
    stype = ctypes.c_int64 if size == 8 else ctypes.c_int
    v = stype(SENT)
    rc = int(nv.cuPointerGetAttribute(ctypes.byref(v), attr, ctypes.c_ulonglong(ptr)))
    return add(f"nvcuda_cuPointerGetAttribute:{label}:attr{attr}", {
        "ptr": f"0x{ptr:x}", "attr": attr, "rc": rc, "value": int(v.value)})


def drv_plural(label, ptr, attrs):
    n = len(attrs)
    a = (ctypes.c_int * n)(*attrs)
    vals = (ctypes.c_int64 * n)(*([SENT] * n))
    data = (ctypes.c_void_p * n)(
        *[ctypes.cast(ctypes.byref(vals, i * 8), ctypes.c_void_p) for i in range(n)])
    rc = int(nv.cuPointerGetAttributes(n, a, data, ctypes.c_ulonglong(ptr)))
    return add(f"nvcuda_cuPointerGetAttributes:{label}", {
        "ptr": f"0x{ptr:x}", "attrs": attrs, "rc": rc,
        "values": [int(vals[i]) for i in range(n)]})


for label, ptr in (("cudaMalloc_buffer", int(dev_raw.value)),
                   ("cudaHostAlloc_buffer", int(host_raw.value))):
    for attr in (2, 3, 4, 8, 9):
        drv_singular(label, ptr, attr)
    drv_plural(label, ptr, [2, 3, 4])
    drv_plural(label, ptr, [2, 3, 4, 8])

# ---------------------------------------------------------------- HIP -------
hip = ctypes.CDLL(HIP)
hip.hipPointerGetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
hip.hipPointerGetAttribute.restype = ctypes.c_int
for label, ptr in (("cudaMalloc_buffer", int(dev_raw.value)),
                   ("cudaHostAlloc_buffer", int(host_raw.value))):
    for attr in (2, 3, 4, 8):
        v = ctypes.c_int(SENT)
        rc = int(hip.hipPointerGetAttribute(ctypes.byref(v), attr, ctypes.c_void_p(ptr)))
        add(f"hip_hipPointerGetAttribute:{label}:attr{attr}",
            {"rc": rc, "value": int(v.value)})

# cleanup
if dev_raw.value:
    add("cudaFree_dev", {"rc": int(cudart.cudaFree(ctypes.c_void_p(dev_raw.value)))})
if host_raw.value:
    add("cudaFreeHost", {"rc": int(cudart.cudaFreeHost(ctypes.c_void_p(host_raw.value)))})
cudart.cudaGetLastError()
print(f"artifact: {OUT}", flush=True)
