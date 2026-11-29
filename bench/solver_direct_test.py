import ctypes
import sys

import torch

sys.path.insert(0, r"G:\zluda")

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
lib.cusolverDnSgetri_bufferSize.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                            ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
lib.cusolverDnSgetri_bufferSize.restype = ctypes.c_int
lib.cusolverDnSgetri.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                                 ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
lib.cusolverDnSgetri.restype = ctypes.c_int

torch.manual_seed(0)
n = 32
h = ctypes.c_void_p()
print("create rc:", lib.cusolverDnCreate(ctypes.byref(h)))

A_host = torch.randn(n, n, dtype=torch.float32)
A_host = A_host @ A_host.T + n * torch.eye(n)  # SPD-ish, well conditioned
b_host = torch.randn(n, 4, dtype=torch.float32)
A = A_host.cuda()
b = b_host.cuda()
ipiv = torch.zeros(n, device="cuda", dtype=torch.int32)
info = torch.zeros(1, device="cuda", dtype=torch.int32)

lwork = ctypes.c_int(0)
rc = lib.cusolverDnSgetrf_bufferSize(h, n, n, ctypes.c_void_p(A.data_ptr()), n,
                                     ctypes.byref(lwork))
print("getrf_bufferSize rc:", rc, "lwork:", lwork.value)
ws = torch.zeros(max(lwork.value, 1), device="cuda", dtype=torch.float32)
rc = lib.cusolverDnSgetrf(h, n, n, ctypes.c_void_p(A.data_ptr()), n,
                          ctypes.c_void_p(ws.data_ptr()),
                          ctypes.c_void_p(ipiv.data_ptr()),
                          ctypes.c_void_p(info.data_ptr()))
torch.cuda.synchronize()
print("getrf rc:", rc, "info:", int(info.item()))

LU = A.clone()
rc = lib.cusolverDnSgetrs(h, 0, n, 4, ctypes.c_void_p(A.data_ptr()), n,
                          ctypes.c_void_p(ipiv.data_ptr()),
                          ctypes.c_void_p(b.data_ptr()), n,
                          ctypes.c_void_p(info.data_ptr()))
torch.cuda.synchronize()
x = b.clone()
ref = torch.linalg.solve(A_host, b_host)
err = float((x.cpu() - ref).abs().max())
print("getrs rc:", rc, "solve max err:", err)

# getri: invert the LU-factored matrix A (currently holds LU)
lib.cusolverDnSgetri_bufferSize.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                            ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
rc = lib.cusolverDnSgetri_bufferSize(h, n, ctypes.c_void_p(A.data_ptr()), n,
                                     ctypes.byref(lwork))
inv = A.clone()  # LU
rc = lib.cusolverDnSgetri(h, n, ctypes.c_void_p(inv.data_ptr()), n,
                          ctypes.c_void_p(ipiv.data_ptr()),
                          ctypes.c_void_p(ws.data_ptr()), ws.numel(),
                          ctypes.c_void_p(info.data_ptr()))
torch.cuda.synchronize()
print("getri rc:", rc, "info:", int(info.item()))
inv_host = inv.cpu()
I = torch.eye(n)
err_inv = float((A_host @ inv_host - I).abs().max())
print("getri max err (A*inv - I):", err_inv)
print("done")
