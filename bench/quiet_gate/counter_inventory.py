"""Probe: which PDH counters exist / return data on this machine.

Read-only: enumerates performance counters. No GPU work is launched.
"""
import ctypes
import ctypes.wintypes as wt
import time

pdh = ctypes.WinDLL("pdh.dll")
pdh.PdhOpenQueryW.argtypes = [wt.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]
pdh.PdhOpenQueryW.restype = wt.LONG
pdh.PdhAddEnglishCounterW.argtypes = [ctypes.c_void_p, wt.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]
pdh.PdhAddEnglishCounterW.restype = wt.LONG
pdh.PdhCollectQueryData.argtypes = [ctypes.c_void_p]
pdh.PdhCollectQueryData.restype = wt.LONG
pdh.PdhGetFormattedCounterArrayW.argtypes = [ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD),
                                             ctypes.POINTER(wt.DWORD), ctypes.c_void_p]
pdh.PdhGetFormattedCounterArrayW.restype = wt.LONG
pdh.PdhGetFormattedCounterValue.argtypes = [ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD), ctypes.c_void_p]
pdh.PdhGetFormattedCounterValue.restype = wt.LONG


class _Val(ctypes.Union):
    _fields_ = [("longValue", wt.LONG), ("doubleValue", ctypes.c_double),
                ("largeValue", ctypes.c_longlong), ("AnsiStringValue", ctypes.c_char_p),
                ("WideStringValue", wt.LPWSTR)]


class VAL(ctypes.Structure):
    _fields_ = [("CStatus", wt.DWORD), ("u", _Val)]


class ITEM(ctypes.Structure):
    _fields_ = [("szName", wt.LPWSTR), ("FmtValue", VAL)]


FMT = 0x200


def probe(path):
    q = ctypes.c_void_p()
    pdh.PdhOpenQueryW(None, 0, ctypes.byref(q))
    c = ctypes.c_void_p()
    rc = pdh.PdhAddEnglishCounterW(q, path, 0, ctypes.byref(c)) & 0xFFFFFFFF
    info = {"path": path, "add_rc": rc}
    if rc:
        pdh.PdhCloseQuery(q)
        return info
    pdh.PdhCollectQueryData(q)
    time.sleep(0.35)
    pdh.PdhCollectQueryData(q)
    size, count = wt.DWORD(0), wt.DWORD(0)
    rc = pdh.PdhGetFormattedCounterArrayW(c, FMT, ctypes.byref(size), ctypes.byref(count), None) & 0xFFFFFFFF
    if rc == 0x800007D2:
        raw = ctypes.create_string_buffer(size.value)
        rc = pdh.PdhGetFormattedCounterArrayW(c, FMT, ctypes.byref(size), ctypes.byref(count), raw) & 0xFFFFFFFF
        arr = ctypes.cast(raw, ctypes.POINTER(ITEM))
        vals = [arr[i].FmtValue.u.doubleValue for i in range(count.value) if arr[i].FmtValue.CStatus in (0, 1)]
        info.update(array_rc=hex(rc), count=count.value, nvalid=len(vals),
                    total=round(sum(vals), 3), vmax=round(max(vals), 3) if vals else None,
                    vmin=round(min(vals), 3) if vals else None)
    else:
        ctype = wt.DWORD(0)
        v = VAL()
        rc = pdh.PdhGetFormattedCounterValue(c, FMT, ctypes.byref(ctype), ctypes.byref(v)) & 0xFFFFFFFF
        info.update(single_rc=hex(rc), ctype=ctype.value, status=v.CStatus,
                    value=round(v.u.doubleValue, 3) if ctype.value else None,
                    array_probe_rc=hex(rc) if False else hex(rc))
    pdh.PdhCloseQuery(q)
    return info


CANDS = [
    r"\GPU Engine(*)\Utilization Percentage",
    r"\GPU Engine(pid_4*)\Utilization Percentage",
    r"\GPU Adapter Memory(*)\Dedicated Usage",
    r"\GPU Adapter Memory(*)\Shared Usage",
    r"\GPU Local Adapter Memory(*)\Local Usage",
    r"\GPU Non Local Adapter Memory(*)\Non Local Usage",
    r"\GPU Process Memory(*)\Dedicated Usage",
    r"\Processor(_Total)\% Processor Time",
    r"\Processor(_Total)\% User Time",
    r"\Processor Information(_Total)\% Processor Utility",
    r"\Processor Information(_Total)\% Processor Performance",
    r"\System\Processor Queue Length",
    r"\Memory\Available MBytes",
    r"\Memory\Committed Bytes",
    r"\Thermal Zone Information(*)\Temperature",
    r"\Thermal Zone Information(*)\% Passive Limit",
    r"\Power Meter(*)\Power",
    r"\GPU Engine(*)\Running Time",
]

for path in CANDS:
    info = probe(path)
    status = "OK" if info.get("add_rc") == 0 else f"ADD_FAIL 0x{info['add_rc']:08X}"
    detail = {k: v for k, v in info.items() if k not in ("path", "add_rc")}
    print(f"{status:22} {path}\n{'':22} {detail}")
