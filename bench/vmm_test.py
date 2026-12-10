"""Test ZLUDA's CUDA VMM (virtual memory management) API on top of HIP VMM.

Runs after torch has initialized CUDA, then calls the driver entry points that
torch's expandable_segments allocator uses: cuMemGetAllocationGranularity,
cuMemAddressReserve, cuMemCreate, cuMemMap, cuMemSetAccess, cuMemUnmap,
cuMemAddressFree, cuMemRelease, cuMemRetainAllocationHandle,
cuMemGetAllocationPropertiesFromHandle.
"""

import ctypes
import sys

import torch

NVCUDA = r"G:\zluda\target\release\nvcuda.dll"


class CUmemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_uint), ("id", ctypes.c_int)]


class CUmemAllocationPropAllocFlags(ctypes.Structure):
    _fields_ = [
        ("compressionType", ctypes.c_ubyte),
        ("gpuDirectRDMACapable", ctypes.c_ubyte),
        ("usage", ctypes.c_ushort),
        ("reserved", ctypes.c_ubyte * 4),
    ]


class CUmemAllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_uint),
        ("requestedHandleTypes", ctypes.c_uint),
        ("location", CUmemLocation),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags", CUmemAllocationPropAllocFlags),
    ]


class CUmemAccessDesc(ctypes.Structure):
    _fields_ = [("location", CUmemLocation), ("flags", ctypes.c_uint)]


CUDA_SUCCESS = 0


def main():
    torch.cuda.init()
    torch.zeros(1, device="cuda")
    print(f"torch {torch.__version__} device={torch.cuda.get_device_name(0)}")

    lib = ctypes.WinDLL(NVCUDA)
    failures = []

    def check(name, rc):
        print(f"{name}: rc={rc}")
        if rc != CUDA_SUCCESS:
            failures.append(f"{name} rc={rc}")
        return rc

    granularity = ctypes.c_size_t(0)
    prop = CUmemAllocationProp()
    prop.type = 1  # CU_MEM_ALLOCATION_TYPE_PINNED
    prop.requestedHandleTypes = 0
    prop.location.type = 1  # CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = 0

    lib.cuMemGetAllocationGranularity.argtypes = [
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(CUmemAllocationProp),
        ctypes.c_uint,
    ]
    lib.cuMemGetAllocationGranularity.restype = ctypes.c_int
    check("cuMemGetAllocationGranularity(MINIMUM)", lib.cuMemGetAllocationGranularity(ctypes.byref(granularity), ctypes.byref(prop), 0))
    gran_min = granularity.value
    check("cuMemGetAllocationGranularity(RECOMMENDED)", lib.cuMemGetAllocationGranularity(ctypes.byref(granularity), ctypes.byref(prop), 1))
    print(f"granularity min={gran_min} recommended={granularity.value}")

    size = 2 * 1024 * 1024
    size = (size + gran_min - 1) // gran_min * gran_min

    addr = ctypes.c_ulonglong(0)
    lib.cuMemAddressReserve.argtypes = [
        ctypes.POINTER(ctypes.c_ulonglong),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_ulonglong,
        ctypes.c_ulonglong,
    ]
    lib.cuMemAddressReserve.restype = ctypes.c_int
    if check("cuMemAddressReserve", lib.cuMemAddressReserve(ctypes.byref(addr), size, gran_min, 0, 0)):
        return 1
    print(f"reserved addr=0x{addr.value:x} size={size}")

    handle = ctypes.c_ulonglong(0)
    lib.cuMemCreate.argtypes = [
        ctypes.POINTER(ctypes.c_ulonglong),
        ctypes.c_size_t,
        ctypes.POINTER(CUmemAllocationProp),
        ctypes.c_ulonglong,
    ]
    lib.cuMemCreate.restype = ctypes.c_int
    if check("cuMemCreate", lib.cuMemCreate(ctypes.byref(handle), size, ctypes.byref(prop), 0)):
        return 1

    prop_out = CUmemAllocationProp()
    lib.cuMemGetAllocationPropertiesFromHandle.argtypes = [
        ctypes.POINTER(CUmemAllocationProp),
        ctypes.c_ulonglong,
    ]
    lib.cuMemGetAllocationPropertiesFromHandle.restype = ctypes.c_int
    check(
        "cuMemGetAllocationPropertiesFromHandle",
        lib.cuMemGetAllocationPropertiesFromHandle(ctypes.byref(prop_out), handle.value),
    )
    print(f"properties: type={prop_out.type} location.type={prop_out.location.type} id={prop_out.location.id}")

    lib.cuMemMap.argtypes = [ctypes.c_ulonglong, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_ulonglong, ctypes.c_ulonglong]
    lib.cuMemMap.restype = ctypes.c_int
    check("cuMemMap", lib.cuMemMap(addr.value, size, 0, handle.value, 0))

    access = CUmemAccessDesc()
    access.location.type = 1
    access.location.id = 0
    access.flags = 3  # CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    lib.cuMemSetAccess.argtypes = [
        ctypes.c_ulonglong,
        ctypes.c_size_t,
        ctypes.POINTER(CUmemAccessDesc),
        ctypes.c_size_t,
    ]
    lib.cuMemSetAccess.restype = ctypes.c_int
    check("cuMemSetAccess", lib.cuMemSetAccess(addr.value, size, ctypes.byref(access), 1))

    # Write via the driver, read back and verify.
    lib.cuMemsetD8_v2.argtypes = [ctypes.c_ulonglong, ctypes.c_ubyte, ctypes.c_size_t]
    lib.cuMemsetD8_v2.restype = ctypes.c_int
    check("cuMemsetD8_v2", lib.cuMemsetD8_v2(addr.value, 0x2A, size))

    host = (ctypes.c_ubyte * size)()
    lib.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_size_t]
    lib.cuMemcpyDtoH_v2.restype = ctypes.c_int
    check("cuMemcpyDtoH_v2", lib.cuMemcpyDtoH_v2(host, addr.value, size))
    bad = sum(1 for b in host if b != 0x2A)
    print(f"memory verify: {size - bad}/{size} bytes == 0x2A")
    if bad:
        failures.append(f"{bad} bytes != 0x2A")

    # cuMemRetainAllocationHandle on the mapped address must round-trip the handle.
    retained = ctypes.c_ulonglong(0)
    lib.cuMemRetainAllocationHandle.argtypes = [ctypes.POINTER(ctypes.c_ulonglong), ctypes.c_void_p]
    lib.cuMemRetainAllocationHandle.restype = ctypes.c_int
    check(
        "cuMemRetainAllocationHandle",
        lib.cuMemRetainAllocationHandle(ctypes.byref(retained), ctypes.c_void_p(addr.value)),
    )
    print(f"retained handle=0x{retained.value:x} (original=0x{handle.value:x})")

    lib.cuMemRelease.argtypes = [ctypes.c_ulonglong]
    lib.cuMemRelease.restype = ctypes.c_int
    check("cuMemRelease(retained)", lib.cuMemRelease(retained.value))

    lib.cuMemUnmap.argtypes = [ctypes.c_ulonglong, ctypes.c_size_t]
    lib.cuMemUnmap.restype = ctypes.c_int
    check("cuMemUnmap", lib.cuMemUnmap(addr.value, size))

    lib.cuMemAddressFree.argtypes = [ctypes.c_ulonglong, ctypes.c_size_t]
    lib.cuMemAddressFree.restype = ctypes.c_int
    check("cuMemAddressFree", lib.cuMemAddressFree(addr.value, size))

    check("cuMemRelease(original)", lib.cuMemRelease(handle.value))

    if failures:
        print("FAIL: " + "; ".join(failures))
        return 1
    print("VMM OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
