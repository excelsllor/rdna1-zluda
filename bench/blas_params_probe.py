import ctypes
import torch

cu = ctypes.WinDLL("cublas64_11.dll")
so = ctypes.WinDLL(r"G:\zluda\target\release\cusolver64_11.dll")
h = ctypes.c_void_p()
cu.cublasCreate_v2.restype = ctypes.c_int
print("cublas create:", cu.cublasCreate_v2(ctypes.byref(h)))

n = 8
alpha = ctypes.c_float(1.0)
cu.cublasStrsm.restype = ctypes.c_int
cu.cublasStrsm.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                           ctypes.c_int, ctypes.c_int, ctypes.c_int,
                           ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_int,
                           ctypes.c_void_p, ctypes.c_int]
print("trsm combos (side,uplo,trans,diag)->rc:")
for side in (0, 1):
    for uplo in (0, 1):
        for trans in (0, 1):
            for diag in (0, 1):
                A = torch.randn(n, n, device="cuda")
                A = torch.triu(A) + 2 * n * torch.eye(n, device="cuda")  # upper, non-unit diag
                Bm = torch.randn(n, n, device="cuda")
                rc = cu.cublasStrsm(h, side, uplo, trans, diag, n, n,
                                    ctypes.byref(alpha), ctypes.c_void_p(A.data_ptr()),
                                    n, ctypes.c_void_p(Bm.data_ptr()), n)
                torch.cuda.synchronize()
                print(f"  side={side} uplo={uplo} trans={trans} diag={diag} -> rc={rc}")

# batched getrs with batch=1
so.cusolverDnCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
sh = ctypes.c_void_p()
print("solver create:", so.cusolverDnCreate(ctypes.byref(sh)))
A = torch.randn(n, n, device="cuda")
A = A @ A.T + n * torch.eye(n, device="cuda")
A_cm = A.t().contiguous()  # column-major LU input
ipiv = torch.zeros(n, device="cuda", dtype=torch.int32)
info = torch.zeros(1, device="cuda", dtype=torch.int32)
lw = ctypes.c_int(0)
so.cusolverDnSgetrf_bufferSize(sh, n, n, ctypes.c_void_p(A_cm.data_ptr()), n, ctypes.byref(lw))
ws = torch.zeros(max(lw.value, 1), device="cuda", dtype=torch.float32)
rc = so.cusolverDnSgetrf(sh, n, n, ctypes.c_void_p(A_cm.data_ptr()), n,
                         ctypes.c_void_p(ws.data_ptr()), ctypes.c_void_p(ipiv.data_ptr()),
                         ctypes.c_void_p(info.data_ptr()))
print("solver getrf rc:", rc, "info:", int(info.item()))
B = torch.randn(n, n, device="cuda")
B_cm = B.t().contiguous()
B_ptr = torch.tensor([B_cm.data_ptr()], device="cuda", dtype=torch.int64)
A_ptr = torch.tensor([A_cm.data_ptr()], device="cuda", dtype=torch.int64)
cu.cublasSgetrsBatched.restype = ctypes.c_int
cu.cublasSgetrsBatched.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                   ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
for trans in (0, 1):
    rc = cu.cublasSgetrsBatched(h, trans, n, n, ctypes.c_void_p(A_ptr.data_ptr()), n,
                                ctypes.c_void_p(ipiv.data_ptr()), ctypes.c_void_p(B_ptr.data_ptr()),
                                n, ctypes.c_void_p(info.data_ptr()), 1)
    torch.cuda.synchronize()
    print(f"batched getrs trans={trans} rc={rc}")
print("done")
