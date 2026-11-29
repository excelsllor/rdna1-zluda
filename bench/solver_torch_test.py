import ctypes
import shutil
from pathlib import Path

import torch

torch.manual_seed(0)
n = 64
dll = r"G:\zluda\target\release\cusolver64_11.dll"
lib = ctypes.WinDLL(dll)
lib.cusolverDnCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
lib.cusolverDnCreate.restype = ctypes.c_int
lib.cusolverDnSgetrf_bufferSize.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                           ctypes.c_void_p, ctypes.c_int,
                                           ctypes.POINTER(ctypes.c_int)]
lib.cusolverDnSgetrf_bufferSize.restype = ctypes.c_int
lib.cusolverDnSgetrf.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                 ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
lib.cusolverDnSgetrf.restype = ctypes.c_int
lib.cusolverDnSgetrs.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                 ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
lib.cusolverDnSgetrs.restype = ctypes.c_int

h = ctypes.c_void_p()
print("create rc:", lib.cusolverDnCreate(ctypes.byref(h)))

# column-major device buffers: store (rows x cols) as (cols x rows) row-major
A_host = torch.randn(n, n)  # row-major
A_cm = A_host.t().contiguous().cuda()  # column-major (n x n), ld=n
B_host = torch.randn(n, 4)
B_cm = B_host.t().contiguous().cuda()  # column-major (n x 4)
ipiv = torch.zeros(n, device="cuda", dtype=torch.int32)
info = torch.zeros(1, device="cuda", dtype=torch.int32)
lwork = ctypes.c_int(0)
print("getrf_bufferSize rc:", lib.cusolverDnSgetrf_bufferSize(
    h, n, n, ctypes.c_void_p(A_cm.data_ptr()), n, ctypes.byref(lwork)))
ws = torch.zeros(max(lwork.value, 1), device="cuda", dtype=torch.float32)
print("getrf rc:", lib.cusolverDnSgetrf(
    h, n, n, ctypes.c_void_p(A_cm.data_ptr()), n,
    ctypes.c_void_p(ws.data_ptr()), ctypes.c_void_p(ipiv.data_ptr()),
    ctypes.c_void_p(info.data_ptr())), "info:", int(info.item()))
print("getrs rc:", lib.cusolverDnSgetrs(
    h, 0, n, 4, ctypes.c_void_p(A_cm.data_ptr()), n,
    ctypes.c_void_p(ipiv.data_ptr()), ctypes.c_void_p(B_cm.data_ptr()), n,
    ctypes.c_void_p(info.data_ptr())))
torch.cuda.synchronize()
X = B_cm.cpu().t()  # back to (n x 4) row-major
ref = torch.linalg.solve(A_host, B_host)
print("column-major solve max err:", float((X - ref).abs().max()))

# ------------------------------------------------------------------ torch test
vendor = Path(r"G:\zluda\venv\lib\site-packages\torch\lib\cusolver64_11.dll")
backup = vendor.with_suffix(".dll.vendor-backup")
if not backup.exists():
    shutil.copy2(vendor, backup)
    print("backed up vendor cusolver ->", backup.name)
ours = Path(dll)
if vendor.exists() and vendor.stat().st_size != ours.stat().st_size:
    shutil.copy2(ours, vendor)
    print("installed ZLUDA cusolver into torch/lib")

torch.manual_seed(1)
for n in (8, 64, 256):
    A = torch.randn(n, n, device="cuda")
    A = A @ A.T + n * torch.eye(n, device="cuda")
    B = torch.randn(n, n, device="cuda")
    try:
        x = torch.linalg.solve(A, B)
        torch.cuda.synchronize()
        err = float((A @ x - B).abs().max())
        print(f"torch.linalg.solve n={n}: OK residual={err:.2e}")
    except Exception as exc:  # noqa: BLE001
        print(f"torch.linalg.solve n={n}: FAIL {type(exc).__name__}: {str(exc)[:160]}")
    try:
        inv = torch.linalg.inv(A)
        torch.cuda.synchronize()
        err = float((A @ inv - torch.eye(n, device="cuda")).abs().max())
        print(f"torch.linalg.inv n={n}: OK residual={err:.2e}")
    except Exception as exc:  # noqa: BLE001
        print(f"torch.linalg.inv n={n}: FAIL {type(exc).__name__}: {str(exc)[:160]}")
print("done")
