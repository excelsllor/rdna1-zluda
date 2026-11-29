"""Verify third-party claims about the ZLUDA/RDNA1 stack, one case per process.

Each invocation runs ONE case and prints a single line:
    CASE_RESULT {"case": ..., "status": "PASS/FAIL/ABORT", ...}
An external driver runs every case in its own process (so panics/AVs do not
kill the run) with tools/gpu_lock_run.ps1.

Usage (under run-zluda.cmd):
  venv\\Scripts\\python.exe bench/thirdparty_claims.py --case blaslt_matmul_f16
  venv\\Scripts\\python.exe bench/thirdparty_claims.py --list
"""

import argparse
import ctypes
import json
import os
import sys

HALF = 0x2  # CUDA_R_16F


def _torch_path(name):
    import torch

    cand = os.path.join(os.path.dirname(torch.__file__), "lib", name)
    return cand if os.path.exists(cand) else name


def _cudart():
    return ctypes.WinDLL(_torch_path("cudart64_110.dll"))


def _nvcuda():
    return ctypes.WinDLL("nvcuda.dll")


def _tensor(name):
    import torch

    return getattr(torch, name)


# ---------------------------------------------------------------- cuBLASLt
def blaslt_matmul_f16():
    import torch

    lt = ctypes.WinDLL("cublasLt64_11.dll")
    lt.cublasLtCreate.restype = ctypes.c_int
    h = ctypes.c_void_p()
    rc_create = lt.cublasLtCreate(ctypes.byref(h))
    out = {"rc_create": rc_create}
    if rc_create != 0:
        return {"status": "FAIL", "detail": out}
    M = N = K = 64
    # True column-major buffers: store (rows x cols) as (cols x rows) row-major.
    A = (torch.randn(M, K, dtype=torch.float16) * 0.1)
    B = (torch.randn(K, N, dtype=torch.float16) * 0.1)
    A_buf = A.t().contiguous().cuda()  # column-major (M,K), ld=M
    B_buf = B.t().contiguous().cuda()  # column-major (K,N), ld=K
    C_buf = torch.zeros((N, M), device="cuda", dtype=torch.float16).t().contiguous()
    ref = (A.float() @ B.float()).cuda()

    desc = ctypes.c_void_p()
    rc_desc = lt.cublasLtMatmulDescCreate(ctypes.byref(desc), 68, 0)  # COMPUTE_32F, scale 32F
    ad = ctypes.c_void_p(); bd = ctypes.c_void_p(); cd = ctypes.c_void_p()
    rc_a = lt.cublasLtMatrixLayoutCreate(ctypes.byref(ad), 2, M, K, M)
    rc_b = lt.cublasLtMatrixLayoutCreate(ctypes.byref(bd), 2, K, N, K)
    rc_c = lt.cublasLtMatrixLayoutCreate(ctypes.byref(cd), 2, M, N, M)
    alpha = ctypes.c_float(1.0)
    beta = ctypes.c_float(0.0)
    rc_mm = lt.cublasLtMatmul(h, desc, ctypes.byref(alpha),
                              ctypes.c_void_p(A_buf.data_ptr()), ad,
                              ctypes.c_void_p(B_buf.data_ptr()), bd,
                              ctypes.byref(beta),
                              ctypes.c_void_p(C_buf.data_ptr()), cd,
                              ctypes.c_void_p(C_buf.data_ptr()), cd,
                              None, None, 0, ctypes.c_void_p(0))
    torch.cuda.synchronize()
    got = C_buf.t().float()
    rel = float((got - ref).abs().max() / (ref.abs().max() + 1e-9))
    out.update({"rc_matmul": rc_mm, "rc_descs": [rc_desc, rc_a, rc_b, rc_c],
                "relerr": round(rel, 4),
                "max_abs": round(float((got - ref).abs().max()), 4),
                "finite": bool(torch.isfinite(got).all())})
    if rc_mm == 0 and rel > 0.05:
        out["status"] = "CONFIRMED_BAD"
    elif rc_mm == 0 and rel <= 0.01:
        out["status"] = "OK"
    else:
        out["status"] = "FAIL"
    return out


def _vendor_lt():
    import torch

    path = os.path.join(os.path.dirname(torch.__file__), "lib", "cublasLt64_11.dll")
    return ctypes.WinDLL(path)


def blaslt_vendor_modname():
    import torch

    lt = _vendor_lt()
    lt.cublasLtGetVersion.restype = ctypes.c_size_t
    return {"status": "OK", "status_name": str(lt.cublasLtGetStatusName(0)),
            "module": "torch/lib/cublasLt64_11.dll (NVIDIA vendor)",
            "size_mb": round(os.path.getsize(os.path.join(
                os.path.dirname(torch.__file__), "lib", "cublasLt64_11.dll")) / 1e6, 1)}


def blaslt_vendor_get_version():
    lt = _vendor_lt()
    lt.cublasLtGetVersion.restype = ctypes.c_size_t
    return {"status": "OK", "version": int(lt.cublasLtGetVersion())}


def blaslt_vendor_matmul_f16():
    import torch

    lt = _vendor_lt()
    h = ctypes.c_void_p()
    rc0 = lt.cublasLtCreate(ctypes.byref(h))
    M = N = K = 64
    A = torch.randn(M, K, dtype=torch.float16) * 0.1
    B = torch.randn(K, N, dtype=torch.float16) * 0.1
    A_buf = A.t().contiguous().cuda()
    B_buf = B.t().contiguous().cuda()
    C_buf = torch.zeros((N, M), device="cuda", dtype=torch.float16).t().contiguous()
    ref = (A.float() @ B.float()).cuda()
    desc = ctypes.c_void_p()
    rc_desc = lt.cublasLtMatmulDescCreate(ctypes.byref(desc), 68, 0)
    ad = ctypes.c_void_p(); bd = ctypes.c_void_p(); cd = ctypes.c_void_p()
    rc_a = lt.cublasLtMatrixLayoutCreate(ctypes.byref(ad), 2, M, K, M)
    rc_b = lt.cublasLtMatrixLayoutCreate(ctypes.byref(bd), 2, K, N, K)
    rc_c = lt.cublasLtMatrixLayoutCreate(ctypes.byref(cd), 2, M, N, M)
    alpha = ctypes.c_float(1.0)
    beta = ctypes.c_float(0.0)
    rc_mm = lt.cublasLtMatmul(h, desc, ctypes.byref(alpha),
                              ctypes.c_void_p(A_buf.data_ptr()), ad,
                              ctypes.c_void_p(B_buf.data_ptr()), bd,
                              ctypes.byref(beta),
                              ctypes.c_void_p(C_buf.data_ptr()), cd,
                              ctypes.c_void_p(C_buf.data_ptr()), cd,
                              None, None, 0, ctypes.c_void_p(0))
    torch.cuda.synchronize()
    got = C_buf.t().float()
    rel = float((got - ref).abs().max() / (ref.abs().max() + 1e-9))
    if rc_mm == 0 and rel > 0.05:
        status = "CONFIRMED_BAD"
    elif rc_mm == 0 and rel <= 0.01:
        status = "OK"
    else:
        status = "FAIL"
    return {"status": status, "rc_create": rc0, "rc_matmul": rc_mm,
            "rc_descs": [rc_desc, rc_a, rc_b, rc_c],
            "relerr": round(rel, 4), "finite": bool(torch.isfinite(got).all())}


def blaslt_get_version():
    lt = ctypes.WinDLL("cublasLt64_11.dll")
    lt.cublasLtGetVersion.restype = ctypes.c_size_t
    return {"status": "OK", "version": int(lt.cublasLtGetVersion())}


def blaslt_get_cudart_version():
    lt = ctypes.WinDLL("cublasLt64_11.dll")
    lt.cublasLtGetCudartVersion.restype = ctypes.c_size_t
    return {"status": "OK", "version": int(lt.cublasLtGetCudartVersion())}


# ---------------------------------------------------------------- cuDNN8
def _cudnn8():
    import torch  # noqa: F401

    return ctypes.WinDLL("cudnn64_8.dll")


def cudnn8_version():
    c = _cudnn8()
    c.cudnnGetVersion.restype = ctypes.c_size_t
    import torch

    return {"status": "OK", "cudnn8_version": int(c.cudnnGetVersion()),
            "torch_cudnn_version": torch.backends.cudnn.version()}


def _conv_desc():
    c = _cudnn8()
    handle = ctypes.c_void_p()
    c.cudnnCreate(ctypes.byref(handle))
    x = ctypes.c_void_p(); w = ctypes.c_void_p(); conv = ctypes.c_void_p(); y = ctypes.c_void_p()
    c.cudnnCreateTensorDescriptor(ctypes.byref(x))
    c.cudnnCreateTensorDescriptor(ctypes.byref(y))
    c.cudnnSetTensor4dDescriptor(x, 0, 0, 2, 3, 16, 16)  # NCHW fp32
    c.cudnnSetTensor4dDescriptor(y, 0, 0, 2, 8, 16, 16)
    c.cudnnCreateFilterDescriptor(ctypes.byref(w))
    c.cudnnSetFilter4dDescriptor(w, 0, 0, 8, 3, 3, 3)
    c.cudnnCreateConvolutionDescriptor(ctypes.byref(conv))
    c.cudnnSetConvolution2dDescriptor(conv, 1, 1, 1, 1, 1, 1, 1, 0)
    return c, handle, x, w, conv, y


class _AlgoPerf(ctypes.Structure):
    _fields_ = [("algo", ctypes.c_int), ("status", ctypes.c_int),
                ("time", ctypes.c_float), ("memory", ctypes.c_size_t),
                ("determinism", ctypes.c_int), ("mathType", ctypes.c_int),
                ("reserved", ctypes.c_int * 3)]


def cudnn8_algo_query():
    c, h, x, w, conv, y = _conv_desc()
    arr = (_AlgoPerf * 8)()
    returned = ctypes.c_int(0)
    rc = c.cudnnGetConvolutionForwardAlgorithm_v7(
        h, x, w, conv, y, 8, ctypes.byref(returned), arr)
    algos = [(arr[i].algo, arr[i].status) for i in range(max(0, returned.value))]
    bad = any(a not in range(0, 9) for a, _ in algos)
    return {"status": "CONFIRMED_BAD" if (rc == 0 and bad) else ("OK" if rc == 0 else "FAIL"),
            "rc": rc, "returned": returned.value, "algos": algos}


def cudnn8_workspace():
    c, h, x, w, conv, y = _conv_desc()
    sizes = {}
    for algo in range(8):
        sz = ctypes.c_size_t(0)
        rc = c.cudnnGetConvolutionForwardWorkspaceSize(h, x, w, conv, y, algo,
                                                       ctypes.byref(sz))
        sizes[algo] = {"rc": rc, "size": int(sz.value)}
    bad = any(v["rc"] != 0 for v in sizes.values())
    return {"status": "CONFIRMED_BAD" if bad else "OK", "sizes": sizes}


def cudnn8_conv_forward():
    import torch

    c, h, xd, wd, conv, yd = _conv_desc()
    x = torch.randn(2, 3, 16, 16, device="cuda", dtype=torch.float32)
    w = torch.randn(8, 3, 3, 3, device="cuda", dtype=torch.float32)
    y = torch.empty(2, 8, 16, 16, device="cuda", dtype=torch.float32)
    alpha = ctypes.c_float(1.0); beta = ctypes.c_float(0.0)
    sz = ctypes.c_size_t(0)
    c.cudnnGetConvolutionForwardWorkspaceSize(h, xd, wd, conv, yd, 0, ctypes.byref(sz))
    ws = torch.empty(max(1, sz.value), device="cuda", dtype=torch.uint8) if sz.value else None
    rc = c.cudnnConvolutionForward(
        h, ctypes.byref(alpha), xd, ctypes.c_void_p(x.data_ptr()), wd,
        ctypes.c_void_p(w.data_ptr()), conv, 0,
        ctypes.c_void_p(ws.data_ptr()) if ws is not None else None, sz.value,
        ctypes.byref(beta), yd, ctypes.c_void_p(y.data_ptr()))
    torch.cuda.synchronize()
    return {"status": "OK" if rc == 0 else "FAIL", "rc_fwd": rc,
            "workspace": int(sz.value)}


def _panic(name, restype=ctypes.c_size_t):
    c = _cudnn8()
    fn = getattr(c, name)
    fn.restype = restype
    return {"status": "OK", "value": int(fn())}


def cudnn8_conv_numerics():
    import torch

    c, h, xd, wd, conv, yd = _conv_desc()
    # CUDNN_TENSOR_NCHW=0, CUDNN_DATA_FLOAT=0 descriptors are already set in _conv_desc.
    x = torch.randn(2, 3, 16, 16, device="cuda", dtype=torch.float32)
    w = torch.randn(8, 3, 3, 3, device="cuda", dtype=torch.float32)
    y = torch.zeros(2, 8, 16, 16, device="cuda", dtype=torch.float32)
    ref = torch.nn.functional.conv2d(x, w, padding=1)
    alpha = ctypes.c_float(1.0); beta = ctypes.c_float(0.0)
    sz = ctypes.c_size_t(0)
    c.cudnnGetConvolutionForwardWorkspaceSize(h, xd, wd, conv, yd, 0, ctypes.byref(sz))
    ws = torch.empty(max(1, sz.value), device="cuda", dtype=torch.uint8) if sz.value else None
    rc = c.cudnnConvolutionForward(
        h, ctypes.byref(alpha), xd, ctypes.c_void_p(x.data_ptr()), wd,
        ctypes.c_void_p(w.data_ptr()), conv, 0,
        ctypes.c_void_p(ws.data_ptr()) if ws is not None else None, sz.value,
        ctypes.byref(beta), yd, ctypes.c_void_p(y.data_ptr()))
    torch.cuda.synchronize()
    err = float((y - ref).abs().max()) if rc == 0 else None
    bad = rc == 0 and err > 0.01
    return {"status": "CONFIRMED_BAD_IF_RC0" if bad else ("OK" if rc == 0 and err <= 0.01 else "FAIL"),
            "rc": rc, "max_abs_err": err, "workspace": int(sz.value)}


def cudnn8_getcudartversion():
    return _panic("cudnnGetCudartVersion")


def cudnn8_getmaxdeviceversion():
    return _panic("cudnnGetMaxDeviceVersion")


def cudnn8_getlasterrorstring():
    c = _cudnn8()
    c.cudnnGetLastErrorString.restype = ctypes.c_char_p
    return {"status": "OK", "value": str(c.cudnnGetLastErrorString())}


# ---------------------------------------------------------------- cuSPARSE

def cusparse_scsrmv():
    import torch

    lib = ctypes.WinDLL("cusparse64_11.dll")
    h = ctypes.c_void_p()
    rc0 = lib.cusparseCreate(ctypes.byref(h))
    val = torch.tensor([1.0, 2.0, 3.0, 4.0], device="cuda", dtype=torch.float32)
    row = torch.tensor([0, 2, 3, 4], device="cuda", dtype=torch.int32)
    col = torch.tensor([0, 1, 2, 0], device="cuda", dtype=torch.int32)
    x = torch.ones(3, device="cuda", dtype=torch.float32)
    y = torch.zeros(3, device="cuda", dtype=torch.float32)
    alpha = ctypes.c_float(1.0)
    beta = ctypes.c_float(0.0)
    lib.cusparseScsrmv.restype = ctypes.c_int
    lib.cusparseScsrmv.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float), ctypes.c_void_p]
    rc = lib.cusparseScsrmv(
        h, 0, 3, 3, 4, ctypes.byref(alpha), None,
        ctypes.c_void_p(val.data_ptr()), ctypes.c_void_p(row.data_ptr()),
        ctypes.c_void_p(col.data_ptr()), ctypes.c_void_p(x.data_ptr()),
        ctypes.byref(beta), ctypes.c_void_p(y.data_ptr()))
    torch.cuda.synchronize()
    ref = torch.tensor([[1.0, 2.0, 0.0], [0.0, 0.0, 3.0], [4.0, 0.0, 0.0]],
                       device="cuda") @ x
    err = float((y - ref).abs().max())
    ok = rc == 0 and err < 1e-6
    return {"status": "OK" if ok else "FAIL", "rc_create": rc0, "rc": rc,
            "err": err, "y": y.tolist()}


def cusparse_exports():
    import torch  # noqa: F401

    lib = ctypes.WinDLL("cusparse64_11.dll")
    names = ["cusparseSdense2csr", "cusparseScsrmv", "cusparseCreateCsr",
             "cusparseSpMM", "cusparseSetStream", "cusparseXcoo2csr",
             "cusparseScoo2csr", "cusparseSpMV"]
    present = {}
    for n in names:
        try:
            getattr(lib, n)
            present[n] = True
        except AttributeError:
            present[n] = False
    missing = [n for n, ok in present.items() if not ok]
    return {"status": "CONFIRMED_BAD" if missing else "OK",
            "present": present, "missing": missing}


def torch_csr_mm():
    import torch

    idx = torch.randint(0, 64, (2, 256), device="cuda")
    coo = torch.sparse_coo_tensor(idx, torch.randn(256, device="cuda"), (64, 64)).coalesce()
    csr = coo.to_sparse_csr()
    dense = torch.randn(64, 16, device="cuda")
    out = torch.sparse.mm(csr, dense)
    torch.cuda.synchronize()
    ref = coo.to_dense() @ dense
    err = float((out - ref).abs().max())
    return {"status": "OK" if err < 1e-3 else "FAIL", "err": round(err, 6),
            "shape": tuple(out.shape)}


# ---------------------------------------------------------------- torch surface
def torch_fft():
    import torch

    x = torch.randn(256, device="cuda")
    y = torch.fft.ifft(torch.fft.fft(x)).real
    torch.cuda.synchronize()
    return {"status": "OK", "err": float((x - y).abs().max())}


def torch_cudagraph():
    import torch

    s = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    a = torch.randn(256, 256, device="cuda", dtype=torch.float16)
    b = torch.empty_like(a)
    with torch.cuda.stream(s):
        torch.matmul(a, a, out=b)
    torch.cuda.synchronize()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g):
            torch.matmul(a, a, out=b)
    torch.cuda.synchronize()
    return {"status": "OK", "graph_created": True}


def torch_sparse_coo_mm():
    import torch

    idx = torch.randint(0, 64, (2, 256), device="cuda")
    coo = torch.sparse_coo_tensor(idx, torch.randn(256, device="cuda"), (64, 64)).coalesce()
    dense = torch.randn(64, 16, device="cuda")
    out = torch.sparse.mm(coo, dense)
    torch.cuda.synchronize()
    ref = coo.to_dense() @ dense
    return {"status": "OK", "err": float((out - ref).abs().max())}


def torch_linalg_solve():
    import torch

    a = torch.randn(64, 64, device="cuda", dtype=torch.float32) + 10 * torch.eye(64, device="cuda")
    b = torch.randn(64, 8, device="cuda", dtype=torch.float32)
    x = torch.linalg.solve(a, b)
    torch.cuda.synchronize()
    return {"status": "OK", "shape": tuple(x.shape)}


def torch_linalg_inv():
    import torch

    a = torch.randn(64, 64, device="cuda", dtype=torch.float32) + 10 * torch.eye(64, device="cuda")
    x = torch.linalg.inv(a)
    torch.cuda.synchronize()
    return {"status": "OK", "shape": tuple(x.shape)}


def _sdpa(default):
    import torch
    import torch.nn.functional as F

    q = torch.randn(1, 8, 256, 64, device="cuda", dtype=torch.float16)
    if default:
        y = F.scaled_dot_product_attention(q, q, q, is_causal=True)
    else:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel(SDPBackend.MATH):
            y = F.scaled_dot_product_attention(q, q, q, is_causal=True)
    torch.cuda.synchronize()
    return {"status": "OK", "finite": bool(torch.isfinite(y).all())}


def torch_sdpa_math():
    return _sdpa(False)


def torch_sdpa_default():
    return _sdpa(True)


def torch_randint():
    import torch

    x = torch.randint(0, 1000, (1024,), device="cuda")
    torch.cuda.synchronize()
    return {"status": "OK", "min": int(x.min()), "max": int(x.max())}


# ---------------------------------------------------------------- memory classes
def _ptr_tensor():
    import torch

    t = torch.zeros(1024, device="cuda", dtype=torch.float32)
    return t


def mem_cudaMallocManaged():
    cr = _cudart()
    cr.cudaMallocManaged.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
    p = ctypes.c_void_p()
    rc = cr.cudaMallocManaged(ctypes.byref(p), 1024, 1)
    return {"status": "OK" if rc == 0 else "FAIL", "rc": rc, "ptr": bool(p.value)}


def mem_cudaMallocAsync():
    cr = _cudart()
    cr.cudaMallocAsync.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_void_p]
    p = ctypes.c_void_p()
    rc = cr.cudaMallocAsync(ctypes.byref(p), 1024, ctypes.c_void_p(0))
    return {"status": "OK" if rc == 0 else "FAIL", "rc": rc}


def mem_cudaMemset2D():
    cr = _cudart()
    t = _ptr_tensor()
    cr.cudaMemset2D.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                                ctypes.c_size_t, ctypes.c_size_t]
    rc = cr.cudaMemset2D(ctypes.c_void_p(t.data_ptr()), 64, 0, 32, 2)
    import torch

    torch.cuda.synchronize()
    return {"status": "OK" if rc == 0 else "FAIL", "rc": rc}


def mem_cudaHostRegister():
    cr = _cudart()
    buf = ctypes.create_string_buffer(4096)
    cr.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
    rc = cr.cudaHostRegister(buf, 4096, 1)
    return {"status": "OK" if rc == 0 else "FAIL", "rc": rc}


def mem_cuMemCreate():
    nv = _nvcuda()
    # CUmemAllocationProp: type(int), location{type(int),id(int)}, win32HandleMetaData(void*), allocFlags union (4 ints)
    class Loc(ctypes.Structure):
        _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]

    class Prop(ctypes.Structure):
        _fields_ = [("type", ctypes.c_int), ("location", Loc),
                    ("win32HandleMetaData", ctypes.c_void_p),
                    ("allocFlags", ctypes.c_int * 4)]

    prop = Prop()
    prop.type = 1  # CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = 1  # DEVICE
    handle = ctypes.c_uint64()
    rc = nv.cuMemCreate(ctypes.byref(handle), 4096, ctypes.byref(prop), 0)
    return {"status": "OK" if rc == 0 else "FAIL", "rc": rc}


def mem_cuGraphCreate():
    nv = _nvcuda()
    g = ctypes.c_void_p()
    try:
        rc = nv.cuGraphCreate(ctypes.byref(g), 0)
        return {"status": "OK" if rc == 0 else "FAIL", "rc": rc, "ptr": bool(g.value)}
    except AttributeError:
        return {"status": "MISSING_EXPORT", "function": "cuGraphCreate"}


# ---------------------------------------------------------------- cublas math mode
def cublas_mathmode():
    import torch  # noqa: F401

    lib = ctypes.WinDLL("cublas64_11.dll")
    h = ctypes.c_void_p()
    lib.cublasCreate_v2.restype = ctypes.c_int
    rc0 = lib.cublasCreate_v2(ctypes.byref(h))
    results = {0: None, 1: None, 2: None}
    for flag in (0, 1, 2, 3, 4):
        rc = lib.cublasSetMathMode(h, flag)
        results[flag] = rc
    bad = any(rc not in (0, 14) for rc in results.values())
    return {"status": "CONFIRMED_BAD" if (results[1] != 0 or results[2] != 0) else "OK",
            "rc_create": rc0, "rc_by_flag": results}


# ---------------------------------------------------------------- new probes
def cudnn8_algo_query_bwd():
    c = _cudnn8()
    handle = ctypes.c_void_p()
    c.cudnnCreate(ctypes.byref(handle))
    dy = ctypes.c_void_p(); w = ctypes.c_void_p(); conv = ctypes.c_void_p(); dx = ctypes.c_void_p()
    c.cudnnCreateTensorDescriptor(ctypes.byref(dy))
    c.cudnnCreateTensorDescriptor(ctypes.byref(dx))
    c.cudnnSetTensor4dDescriptor(dy, 0, 0, 2, 8, 16, 16)
    c.cudnnSetTensor4dDescriptor(dx, 0, 0, 2, 3, 16, 16)
    c.cudnnCreateFilterDescriptor(ctypes.byref(w))
    c.cudnnSetFilter4dDescriptor(w, 0, 0, 8, 3, 3, 3)
    c.cudnnCreateConvolutionDescriptor(ctypes.byref(conv))
    c.cudnnSetConvolution2dDescriptor(conv, 1, 1, 1, 1, 1, 1, 1, 0)

    class AlgoPerf(ctypes.Structure):
        _fields_ = [("algo", ctypes.c_int), ("status", ctypes.c_int),
                    ("time", ctypes.c_float), ("memory", ctypes.c_size_t),
                    ("determinism", ctypes.c_int), ("mathType", ctypes.c_int),
                    ("reserved", ctypes.c_int * 3)]

    arr = (AlgoPerf * 8)()
    returned = ctypes.c_int(0)
    rc = c.cudnnGetConvolutionBackwardDataAlgorithm_v7(
        handle, w, dy, conv, dx, 8, ctypes.byref(returned), arr)
    algos = [(arr[i].algo, arr[i].status) for i in range(max(0, returned.value))]
    sizes = {}
    for algo in range(8):
        sz = ctypes.c_size_t(0)
        r = c.cudnnGetConvolutionBackwardDataWorkspaceSize(
            handle, w, dy, conv, dx, algo, ctypes.byref(sz))
        sizes[algo] = (r, int(sz.value))
    return {"status": "OK" if rc == 0 else "FAIL", "rc": rc,
            "returned": returned.value, "algos": algos,
            "workspace": {str(k): v for k, v in sizes.items()}}


def cudnn8_backward():
    import torch

    c = _cudnn8()
    handle = ctypes.c_void_p()
    c.cudnnCreate(ctypes.byref(handle))
    dy = ctypes.c_void_p(); w = ctypes.c_void_p(); conv = ctypes.c_void_p(); dx = ctypes.c_void_p()
    c.cudnnCreateTensorDescriptor(ctypes.byref(dy))
    c.cudnnCreateTensorDescriptor(ctypes.byref(dx))
    c.cudnnSetTensor4dDescriptor(dy, 0, 0, 2, 8, 16, 16)
    c.cudnnSetTensor4dDescriptor(dx, 0, 0, 2, 3, 16, 16)
    c.cudnnCreateFilterDescriptor(ctypes.byref(w))
    c.cudnnSetFilter4dDescriptor(w, 0, 0, 8, 3, 3, 3)
    c.cudnnCreateConvolutionDescriptor(ctypes.byref(conv))
    c.cudnnSetConvolution2dDescriptor(conv, 1, 1, 1, 1, 1, 1, 1, 0)
    dy_t = torch.randn(2, 8, 16, 16, device="cuda")
    w_t = torch.randn(8, 3, 3, 3, device="cuda")
    dx_t = torch.zeros(2, 3, 16, 16, device="cuda")
    alpha = ctypes.c_float(1.0); beta = ctypes.c_float(0.0)
    sz = ctypes.c_size_t(0)
    c.cudnnGetConvolutionBackwardDataWorkspaceSize(
        handle, w, dy, conv, dx, 0, ctypes.byref(sz))
    ws = torch.empty(max(1, sz.value), device="cuda", dtype=torch.uint8) if sz.value else None
    rc = c.cudnnConvolutionBackwardData(
        handle, ctypes.byref(alpha), w, ctypes.c_void_p(w_t.data_ptr()),
        dy, ctypes.c_void_p(dy_t.data_ptr()), conv, 0,
        ctypes.c_void_p(ws.data_ptr()) if ws is not None else None, sz.value,
        ctypes.byref(beta), dx, ctypes.c_void_p(dx_t.data_ptr()))
    torch.cuda.synchronize()
    ref = torch.nn.grad.conv2d_input((2, 3, 16, 16), w_t, dy_t, padding=1)
    err = float((dx_t - ref).abs().max()) if rc == 0 else None
    return {"status": "OK" if rc == 0 and err is not None and err < 0.01 else "FAIL",
            "rc": rc, "max_abs_err": err, "workspace": int(sz.value)}


def cusparse_dense2csr():
    import torch

    lib = ctypes.WinDLL("cusparse64_11.dll")
    h = ctypes.c_void_p()
    lib.cusparseCreate(ctypes.byref(h))
    m, n = 8, 8
    A = torch.zeros(m, n, device="cuda", dtype=torch.float32)
    A[0, 0] = 1.0; A[1, 2] = 2.0; A[3, 1] = 3.0; A[7, 7] = 4.0
    # cuSPARSE legacy dense2csr expects A in column-major order (lda >= m)
    A_cm = A.t().contiguous()
    nnz_per_row_host = (A != 0).sum(dim=1).to(torch.int32)
    nnz = int(nnz_per_row_host.sum().item())
    nnz_per_row = nnz_per_row_host.cuda()
    csr_val = torch.zeros(nnz, device="cuda", dtype=torch.float32)
    csr_row = torch.zeros(m + 1, device="cuda", dtype=torch.int32)
    csr_col = torch.zeros(nnz, device="cuda", dtype=torch.int32)
    lib.cusparseSdense2csr.restype = ctypes.c_int
    lib.cusparseSdense2csr.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                       ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                       ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                       ctypes.c_void_p]
    rc = lib.cusparseSdense2csr(h, m, n, None, ctypes.c_void_p(A_cm.data_ptr()), m,
                                ctypes.c_void_p(nnz_per_row.data_ptr()),
                                ctypes.c_void_p(csr_val.data_ptr()),
                                ctypes.c_void_p(csr_row.data_ptr()),
                                ctypes.c_void_p(csr_col.data_ptr()))
    torch.cuda.synchronize()
    csr = torch.sparse_csr_tensor(csr_row.cpu(), csr_col.cpu(), csr_val.cpu(),
                                  size=(m, n))
    dense = csr.to_dense()
    err = float((dense - A.cpu()).abs().max())
    return {"status": "OK" if rc == 0 and err < 1e-6 else "FAIL", "rc": rc,
            "err": err, "nnz": nnz}


def cudnn8_getlasterror():
    c = _cudnn8()
    buf = ctypes.create_string_buffer(256)
    c.cudnnGetLastErrorString.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    c.cudnnGetLastErrorString.restype = None
    c.cudnnGetLastErrorString(ctypes.cast(buf, ctypes.c_void_p), 256)
    return {"status": "OK", "value": buf.value.decode("utf-8", "replace")}


def cuda_array_texture():
    import torch

    cr = _cudart()
    arr = ctypes.c_void_p()
    cr.cudaMallocArray.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                                   ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint]
    # channel format desc is a struct; pass null to test API presence
    rc = cr.cudaMallocArray(ctypes.byref(arr), None, 16, 16, 0)
    return {"status": "OK" if rc == 0 else "FAIL", "rc": rc,
            "note": "null channel desc expected to fail; API reachability probe"}


def cuda_cooperative_attr():
    import torch

    cr = _cudart()
    val = ctypes.c_int(0)
    cr.cudaDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
    rc = cr.cudaDeviceGetAttribute(ctypes.byref(val), 95, 0)  # cudaDevAttrCooperativeLaunch
    return {"status": "OK" if rc == 0 else "FAIL", "rc": rc,
            "cooperative_launch": int(val.value)}


CASES = {
    "blaslt_matmul_f16": blaslt_matmul_f16,
    "blaslt_vendor_modname": blaslt_vendor_modname,
    "blaslt_vendor_get_version": blaslt_vendor_get_version,
    "blaslt_vendor_matmul_f16": blaslt_vendor_matmul_f16,
    "blaslt_get_version": blaslt_get_version,
    "blaslt_get_cudart_version": blaslt_get_cudart_version,
    "cudnn8_version": cudnn8_version,
    "cudnn8_algo_query": cudnn8_algo_query,
    "cudnn8_workspace": cudnn8_workspace,
    "cudnn8_conv_forward": cudnn8_conv_forward,
    "cudnn8_algo_query_bwd": cudnn8_algo_query_bwd,
    "cudnn8_backward": cudnn8_backward,
    "cudnn8_getlasterror": cudnn8_getlasterror,
    "cusparse_dense2csr": cusparse_dense2csr,
    "cuda_array_texture": cuda_array_texture,
    "cuda_cooperative_attr": cuda_cooperative_attr,
    "cudnn8_conv_numerics": cudnn8_conv_numerics,
    "cudnn8_getcudartversion": cudnn8_getcudartversion,
    "cudnn8_getmaxdeviceversion": cudnn8_getmaxdeviceversion,
    "cusparse_scsrmv": cusparse_scsrmv,
    "cusparse_exports": cusparse_exports,
    "torch_csr_mm": torch_csr_mm,
    "torch_fft": torch_fft,
    "torch_cudagraph": torch_cudagraph,
    "torch_sparse_coo_mm": torch_sparse_coo_mm,
    "torch_linalg_solve": torch_linalg_solve,
    "torch_linalg_inv": torch_linalg_inv,
    "torch_sdpa_math": torch_sdpa_math,
    "torch_sdpa_default": torch_sdpa_default,
    "torch_randint": torch_randint,
    "mem_cudaMallocManaged": mem_cudaMallocManaged,
    "mem_cudaMallocAsync": mem_cudaMallocAsync,
    "mem_cudaMemset2D": mem_cudaMemset2D,
    "mem_cudaHostRegister": mem_cudaHostRegister,
    "mem_cuMemCreate": mem_cuMemCreate,
    "mem_cuGraphCreate": mem_cuGraphCreate,
    "cublas_mathmode": cublas_mathmode,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        print("\n".join(sorted(CASES)))
        return 0
    fn = CASES.get(args.case)
    if fn is None:
        print(f"CASE_RESULT {json.dumps({'case': args.case, 'status': 'UNKNOWN'})}")
        return 2
    try:
        detail = fn()
        print("CASE_RESULT " + json.dumps({"case": args.case, **detail},
                                          default=str))
        return 0
    except Exception as exc:  # noqa: BLE001
        print("CASE_RESULT " + json.dumps({"case": args.case, "status": "ERROR",
                                           "error": f"{type(exc).__name__}: {str(exc)[:300]}"},
                                          default=str))
        return 1


if __name__ == "__main__":
    sys.exit(main())
