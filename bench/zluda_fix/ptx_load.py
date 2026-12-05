# ptx_load.py -- load one PTX module through ZLUDA's driver API and time the
# translation. Used to measure how expensive one FA-MMA kernel is to translate.
#
# usage: py -3.11 ptx_load.py <module.ptx> [function-name-substring]
import ctypes as C
import os
import sys
import time

root = r'D:\Ai_Progs\Zluda'
dll = os.path.join(root, 'target', 'release', 'nvcuda.dll')

cuda = C.WinDLL(dll)
CUresult = C.c_int
cuda.cuInit.argtypes = [C.c_uint]
cuda.cuInit.restype = CUresult
cuda.cuCtxCreate_v2.argtypes = [C.POINTER(C.c_void_p), C.c_uint, C.c_int]
cuda.cuCtxCreate_v2.restype = CUresult
cuda.cuModuleLoadData.argtypes = [C.POINTER(C.c_void_p), C.c_void_p]
cuda.cuModuleLoadData.restype = CUresult
cuda.cuModuleGetFunction.argtypes = [C.POINTER(C.c_void_p), C.c_void_p, C.c_char_p]
cuda.cuModuleGetFunction.restype = CUresult
cuda.cuGetErrorName.argtypes = [CUresult, C.POINTER(C.c_char_p)]
cuda.cuGetErrorName.restype = CUresult


def err_name(code):
    p = C.c_char_p()
    cuda.cuGetErrorName(code, C.byref(p))
    return p.value.decode() if p.value else str(code)


r = cuda.cuInit(0)
print('cuInit ->', r, err_name(r))
if r != 0:
    sys.exit(1)
ctx = C.c_void_p()
r = cuda.cuCtxCreate_v2(C.byref(ctx), 0, 0)
print('cuCtxCreate ->', r, err_name(r))
if r != 0:
    sys.exit(1)

path = sys.argv[1]
want = sys.argv[2] if len(sys.argv) > 2 else None
text = open(path, 'rb').read() + b'\0'
t0 = time.time()
mod = C.c_void_p()
r = cuda.cuModuleLoadData(C.byref(mod), C.cast(C.c_char_p(text), C.c_void_p))
dt = time.time() - t0
print('cuModuleLoadData -> %s %s in %.1f s' % (r, err_name(r), dt))
if r != 0:
    sys.exit(1)

# find the kernel name inside the PTX text to resolve it
import re
names = re.findall(rb'\.(?:visible )?entry\s+([A-Za-z0-9_$]+)', text)
print('kernels in module:', [n.decode() for n in names])
if want:
    for n in names:
        if want.encode() in n:
            fn = C.c_void_p()
            t0 = time.time()
            r = cuda.cuModuleGetFunction(C.byref(fn), mod, n)
            print('cuModuleGetFunction(%s) -> %s %s in %.2f s' % (n.decode()[:40], r, err_name(r), time.time() - t0))
            break
