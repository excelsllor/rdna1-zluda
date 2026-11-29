"""Ad-hoc CUDA runtime / memory / streams / graphs probe for ZLUDA on RDNA1.

Requested area: CUDA runtime, memory management, streams/events, CUDA graphs.
Every check is a PASS/FAIL row, persisted incrementally to
bench/results/infra/cuda_runtime_probe.json (so a late crash keeps earlier rows).

Torch-only checks run first; raw cudart/driver/HIP pointer-attribute diagnostics
run last because they can leave runtime error state behind.
"""

import ctypes
import json
import os
import sys
import time
import traceback
from pathlib import Path

import torch

OUT = Path(r"G:\zluda\bench\results\infra\cuda_runtime_probe.json")
CUDART = r"G:\zluda\venv\Lib\site-packages\torch\lib\cudart64_110.dll"
NVCUDA = r"G:\zluda\target\release\nvcuda.dll"
ITEMS = []


class ProbeFailure(Exception):
    def __init__(self, msg, extra=None):
        super().__init__(msg)
        self.extra = extra


def record(name, status, detail="", extra=None):
    row = {"name": name, "status": status, "detail": str(detail)[:400]}
    if extra:
        row.update(extra)
    ITEMS.append(row)
    print(f"{status:4s} {name:34s} {row['detail'][:170]}", flush=True)
    try:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(ITEMS, indent=1), encoding="utf-8")
    except Exception as exc:  # artifact write must not mask the check result
        print(f"WARN could not write {OUT}: {exc}", flush=True)


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def probe(name, fn):
    try:
        extra = fn()
        torch.cuda.synchronize()
        record(name, "PASS", "ok", extra if isinstance(extra, dict) else None)
    except ProbeFailure as exc:
        record(name, "FAIL", str(exc), exc.extra)
    except Exception as exc:  # noqa: BLE001 - every check must be reported
        record(name, "FAIL", f"{type(exc).__name__}: {exc}",
               {"traceback": traceback.format_exc()[-700:]})


# ---------------------------------------------------------------- checks ----


def device_context():
    props = torch.cuda.get_device_properties(0)
    return {
        "device_name": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "compute_capability": f"{props.major}.{props.minor}",
        "multi_processor_count": props.multi_processor_count,
        "total_mem_mb": round(props.total_memory / 1024 ** 2, 1),
        "current_stream": str(torch.cuda.current_stream()),
    }


def alloc_copy_free():
    n = 4 * 1024 * 1024  # 16 MiB fp32
    host = torch.arange(n, dtype=torch.float32)
    t0 = torch.cuda.memory_allocated()
    d = torch.empty_like(host, device="cuda")            # device alloc
    alloc_delta = torch.cuda.memory_allocated() - t0
    d.copy_(host, non_blocking=False)                    # H2D
    back = torch.empty_like(host)                        # ordinary pageable host
    back.copy_(d, non_blocking=False)                    # D2H
    check(torch.equal(back, host), "D2H payload mismatch")
    d2 = torch.empty_like(d)                             # second device alloc
    d2.copy_(d, non_blocking=False)                      # D2D
    check(bool(torch.equal(d2, d)), "D2D payload mismatch")
    d.fill_(3.5)                                         # device memset
    check(bool((d == 3.5).all()), "memset(fill_) did not take effect")
    check(bool(torch.equal(d, d2.fill_(3.5))), "same-size buffers mismatch")
    reserved_before = torch.cuda.memory_reserved()
    del d, d2
    torch.cuda.empty_cache()
    reserved_after = torch.cuda.memory_reserved()
    check(reserved_after <= reserved_before, "reserved memory grew after free")
    return {
        "elems": n,
        "bytes": n * 4,
        "allocated_delta_bytes": alloc_delta,
        "h2d_d2h_d2d": "bit-exact",
        "memset": "ok",
        "reserved_before_free_mb": round(reserved_before / 1024 ** 2, 1),
        "reserved_after_free_mb": round(reserved_after / 1024 ** 2, 1),
    }


def streams_events():
    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()
    torch.cuda.synchronize()
    x = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    w1 = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    w2 = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    ev_ready = torch.cuda.Event()
    ev1 = torch.cuda.Event(enable_timing=True)
    ev2 = torch.cuda.Event(enable_timing=True)
    ev_ready.record()                       # default stream: inputs are ready
    s1.wait_event(ev_ready)                 # fork
    s2.wait_event(ev_ready)
    with torch.cuda.stream(s1):
        y1 = x @ w1
        ev1.record()                        # records on s1
    with torch.cuda.stream(s2):
        y2 = x @ w2
        ev2.record()                        # records on s2
    cur = torch.cuda.current_stream()
    cur.wait_event(ev1)                     # join back onto default stream
    cur.wait_event(ev2)
    out = y1 + y2
    torch.cuda.synchronize()
    ref = (x @ w1) + (x @ w2)
    join_err = float((out.float() - ref.float()).abs().max())
    check(join_err < 1.0, f"fork/join result mismatch, max_err={join_err}")
    elapsed = float(ev1.elapsed_time(ev2))
    check(0.0 <= elapsed < 10000.0, f"implausible event elapsed_time={elapsed} ms")

    # non-blocking pinned H2D issued on a side stream while the device is busy
    n = 4 * 1024 * 1024
    pinned = torch.empty(n, dtype=torch.float32, pin_memory=True)
    pinned.uniform_(0.0, 1.0)
    dcopy = torch.empty(n, dtype=torch.float32, device="cuda")
    busy = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    with torch.cuda.stream(s1):
        dcopy.copy_(pinned, non_blocking=True)
        s1.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s2):
        busy2 = busy @ busy
    s1.synchronize()
    s2.synchronize()
    check(torch.equal(dcopy.cpu(), pinned), "async pinned H2D payload mismatch")
    check(bool(torch.isfinite(busy2).all()), "concurrent matmul produced non-finite")
    return {
        "streams": 2,
        "events": 3,
        "elapsed_between_streams_ms": round(elapsed, 3),
        "fork_join_err": join_err,
        "async_pinned_h2d": "bit-exact",
        "concurrent_matmul": "finite",
    }


def pinned_flag():
    """Requested check: is_pinned() must be True for pin_memory allocations."""
    p = torch.empty(1024 * 1024, dtype=torch.float32, pin_memory=True)
    plain = torch.empty(1024 * 1024, dtype=torch.float32)
    dev = torch.empty(1024 * 1024, dtype=torch.float32, device="cuda")
    r = plain.pin_memory()
    obs = {
        "is_pinned_empty_pin_memory": bool(p.is_pinned()),
        "is_pinned_pageable_cpu": bool(plain.is_pinned()),
        "is_pinned_cuda_device": bool(dev.is_pinned()),
        "is_pinned_tensor_pin_memory": bool(r.is_pinned()),
    }
    # Functional behaviour of the "pinned" buffer: async H2D + D2H round trip.
    src = torch.randn(1024 * 1024)
    p.copy_(src)
    d = p.cuda(non_blocking=True)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    d2 = torch.empty_like(src, device="cuda")
    with torch.cuda.stream(s):
        d2.copy_(p, non_blocking=True)
    torch.cuda.current_stream().wait_stream(s)
    back = torch.empty_like(src)
    back.copy_(d2, non_blocking=True)
    torch.cuda.synchronize()
    obs["cuda_non_blocking_payload"] = "ok" if torch.equal(d.cpu(), src) else "mismatch"
    obs["pinned_roundtrip_payload"] = "ok" if torch.equal(back, src) else "mismatch"
    check(obs["cuda_non_blocking_payload"] == "ok", "cuda(non_blocking=True) payload mismatch")
    check(obs["pinned_roundtrip_payload"] == "ok", "pinned round-trip payload mismatch")

    problems = []
    if not obs["is_pinned_empty_pin_memory"]:
        problems.append("torch.empty(pin_memory=True).is_pinned() is False")
    if obs["is_pinned_pageable_cpu"]:
        problems.append("pageable CPU tensor reports is_pinned() True")
    if obs["is_pinned_cuda_device"]:
        problems.append("CUDA device tensor reports is_pinned() True")
    if not obs["is_pinned_tensor_pin_memory"]:
        problems.append("pageable.pin_memory().is_pinned() is False")
    if problems:
        raise ProbeFailure("; ".join(problems), obs)
    return obs


def mem_get_info():
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free0, total = torch.cuda.mem_get_info()
    check(total > 0, "mem_get_info total == 0")
    check(free0 > 0, "mem_get_info free == 0")
    check(free0 <= total, "mem_get_info free > total")
    check(2.0 <= total / 1024 ** 3 <= 32.0, f"implausible total {total} bytes")
    nbytes = 256 * 1024 * 1024
    big = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    big.fill_(1)
    torch.cuda.synchronize()
    free1, total1 = torch.cuda.mem_get_info()
    drop = free0 - free1
    check(drop >= nbytes * 0.8,
          f"free did not drop for a 256 MiB alloc (drop={drop / 2**20:.1f} MiB)")
    del big
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    free2, total2 = torch.cuda.mem_get_info()
    recovered = free2 - free1
    check(recovered >= nbytes * 0.8,
          f"free did not recover after free (recovered={recovered / 2**20:.1f} MiB)")
    return {
        "total_mb": round(total / 2 ** 20, 1),
        "free_before_alloc_mb": round(free0 / 2 ** 20, 1),
        "free_after_alloc_mb": round(free1 / 2 ** 20, 1),
        "free_after_free_mb": round(free2 / 2 ** 20, 1),
        "drop_mb": round(drop / 2 ** 20, 1),
        "recovered_mb": round(recovered / 2 ** 20, 1),
        "total_stable": bool(total == total1 == total2),
        "torch_allocated_mb": round(torch.cuda.memory_allocated() / 2 ** 20, 1),
        "torch_reserved_mb": round(torch.cuda.memory_reserved() / 2 ** 20, 1),
    }


def pinned_transfer_timing():
    """Does a non_blocking H2D from a pin_memory buffer actually overlap/async?"""
    nbytes = 128 * 1024 * 1024
    s = torch.cuda.Stream()
    pageable = torch.empty(nbytes // 4, dtype=torch.float32)
    pinned = torch.empty(nbytes // 4, dtype=torch.float32, pin_memory=True)
    d_page = torch.empty(nbytes // 4, dtype=torch.float32, device="cuda")
    d_pin = torch.empty(nbytes // 4, dtype=torch.float32, device="cuda")
    pageable.normal_()
    pinned.normal_()
    torch.cuda.synchronize()

    def one(src, dst):
        s.synchronize()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        with torch.cuda.stream(s):
            ev0.record()
            dst.copy_(src, non_blocking=True)
            host_call_ms = (time.perf_counter() - t0) * 1000.0
            ev1.record()
        ts = time.perf_counter()
        s.synchronize()
        sync_ms = (time.perf_counter() - ts) * 1000.0
        return {
            "host_call_ms": round(host_call_ms, 3),
            "stream_event_ms": round(float(ev0.elapsed_time(ev1)), 3),
            "sync_wait_ms": round(sync_ms, 3),
        }

    one(pageable, d_page)  # warmup
    one(pinned, d_pin)
    runs_page = [one(pageable, d_page) for _ in range(2)]
    runs_pin = [one(pinned, d_pin) for _ in range(2)]

    def best(runs, key):
        return min(r[key] for r in runs)

    page_host = best(runs_page, "host_call_ms")
    pin_host = best(runs_pin, "host_call_ms")
    page_ev = best(runs_page, "stream_event_ms")
    pin_ev = best(runs_pin, "stream_event_ms")
    pin_sync = best(runs_pin, "sync_wait_ms")
    check(bool(torch.equal(d_pin.cpu(), pinned)), "pinned H2D payload mismatch")
    return {
        "bytes": nbytes,
        "pageable": {"host_call_ms": page_host, "stream_event_ms": page_ev,
                     "effective_gbs": round(nbytes / (max(page_ev, page_host) / 1000.0) / 1e9, 2)},
        "pinned": {"host_call_ms": pin_host, "stream_event_ms": pin_ev,
                   "sync_wait_ms": pin_sync,
                   "effective_gbs": round(nbytes / (max(pin_ev, pin_host) / 1000.0) / 1e9, 2)},
        "host_call_pinned_vs_pageable": round(pin_host / page_host, 2) if page_host else None,
        "note": ("host_call_ms ~= real PCIe transfer time means the non_blocking H2D "
                 "blocks the host (no async overlap); stream_event_ms ~= 0 then only "
                 "means the host call did the copy, not that events are broken"),
        "transfer_bit_exact": True,
    }


def event_timing_accuracy():
    """Compare stream-event timing with wall clock on a compute-bound op."""
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    b = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    for _ in range(3):
        _ = a @ b
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    with torch.cuda.stream(s):
        ev0.record()
        _ = a @ b
        ev1.record()
    s.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    ev_ms = float(ev0.elapsed_time(ev1))
    ratio = ev_ms / wall_ms if wall_ms > 0 else None
    check(ev_ms > 0.0, "event elapsed_time == 0 for a 4096^2 fp16 matmul")
    check(ratio is not None and 0.3 <= ratio <= 3.0,
          f"event timer disagrees with wall clock: ev={ev_ms:.2f}ms wall={wall_ms:.2f}ms")
    return {
        "op": "matmul 4096x4096 fp16 on side stream",
        "event_ms": round(ev_ms, 3),
        "wall_ms": round(wall_ms, 3),
        "event_over_wall": round(ratio, 3),
    }


def graph_capture_replay():
    torch.cuda.synchronize()
    side = torch.cuda.Stream()
    x = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    w = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    ones = torch.ones(1024, 1024, device="cuda", dtype=torch.float16)
    y = torch.empty(1024, 1024, device="cuda", dtype=torch.float16)
    z = torch.empty(1024, 1024, device="cuda", dtype=torch.float16)

    # Warm up the exact ops on the capture side stream first.
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            torch.mm(x, w, out=y)
            torch.add(y, ones, out=z)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    cap = {}
    with torch.cuda.graph(graph, stream=side):
        cap["capturing_inside"] = bool(torch.cuda.is_current_stream_capturing())
        torch.mm(x, w, out=y)
        torch.add(y, ones, out=z)
    cap["capturing_after"] = bool(torch.cuda.is_current_stream_capturing())

    # Replay with new input data: output must match an eager reference.
    x_new = torch.randn_like(x)
    x.copy_(x_new)
    graph.replay()
    torch.cuda.synchronize()
    ref_y = x_new @ w
    ref_z = ref_y + ones
    err_y = float((y.float() - ref_y.float()).abs().max())
    err_z = float((z.float() - ref_z.float()).abs().max())
    check(cap["capturing_inside"], "is_current_stream_capturing() False while capturing")
    check(not cap["capturing_after"], "still capturing after graph context")
    check(err_y < 0.5, f"graph replay mismatch (y), max_err={err_y}")
    check(err_z < 0.5, f"graph replay mismatch (z), max_err={err_z}")

    # Replay determinism and repeated replay.
    snap = z.clone()
    graph.replay()
    graph.replay()
    torch.cuda.synchronize()
    same = bool(torch.equal(z, snap))
    check(same, "two graph replays of identical input differ")
    err2 = float((z.float() - ref_z.float()).abs().max())
    try:
        pool_bytes = int(graph.pool())
    except Exception:  # pool() is optional
        pool_bytes = None
    return {
        "capture_stream": "non-default side stream",
        "capturing_inside_context": cap["capturing_inside"],
        "capturing_after_context": cap["capturing_after"],
        "replays": 3,
        "replay_err_y": err_y,
        "replay_err_z": err_z,
        "deterministic_across_replays": same,
        "replay_err_after_extra_replays": err2,
        "graph_pool_ptr": pool_bytes,
    }


# ------------------------------------------------- diagnostics (run last) ----


def driver_pointer_attributes_diag():
    """What memory type does ZLUDA's own nvcuda.dll report for these pointers?"""
    lib = ctypes.CDLL(NVCUDA)
    lib.cuPointerGetAttribute.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_ulonglong]
    lib.cuPointerGetAttribute.restype = ctypes.c_int
    lib.cuPointerGetAttributes.argtypes = [
        ctypes.c_uint, ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_ulonglong]
    lib.cuPointerGetAttributes.restype = ctypes.c_int

    out = {"nvcuda": NVCUDA}

    def singular(label, ptr):
        val = ctypes.c_int(-1)
        rc = int(lib.cuPointerGetAttribute(
            ctypes.byref(val), 2, ctypes.c_ulonglong(ptr)))
        out[label] = {"cuPointerGetAttribute_rc": rc, "memory_type": int(val.value)}

    def plural(label, ptr):
        attrs = (ctypes.c_int * 1)(2)
        value = (ctypes.c_int * 1)(-1)
        data = (ctypes.c_void_p * 1)(ctypes.cast(value, ctypes.c_void_p))
        rc = int(lib.cuPointerGetAttributes(
            1, attrs, data, ctypes.c_ulonglong(ptr)))
        out[label] = {"cuPointerGetAttributes_rc": rc, "memory_type": int(value[0])}

    pinned = torch.empty(1024 * 1024, dtype=torch.float32, pin_memory=True)
    dev = torch.empty(1024 * 1024, dtype=torch.float32, device="cuda")
    page = torch.empty(1024 * 1024, dtype=torch.float32)
    singular("torch_pin_memory_tensor", pinned.data_ptr())
    singular("torch_cuda_device_tensor", dev.data_ptr())
    singular("torch_pageable_tensor", page.data_ptr())
    plural("torch_pin_memory_tensor_plural", pinned.data_ptr())
    plural("torch_cuda_device_tensor_plural", dev.data_ptr())

    if hasattr(lib, "cuMemHostGetFlags"):
        lib.cuMemHostGetFlags.argtypes = [
            ctypes.POINTER(ctypes.c_uint), ctypes.c_void_p]
        lib.cuMemHostGetFlags.restype = ctypes.c_int
        flags = ctypes.c_uint(0xFFFFFFFF)
        rc = int(lib.cuMemHostGetFlags(
            ctypes.byref(flags), ctypes.c_void_p(pinned.data_ptr())))
        out["cuMemHostGetFlags"] = {"rc": rc, "flags": int(flags.value)}
    else:
        out["cuMemHostGetFlags"] = "not_exported"

    if hasattr(lib, "cuMemHostAlloc"):
        lib.cuMemHostAlloc.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
        lib.cuMemHostAlloc.restype = ctypes.c_int
        p = ctypes.c_void_p()
        rc = int(lib.cuMemHostAlloc(ctypes.byref(p), 1 << 20, 0))
        out["cuMemHostAlloc"] = {
            "rc": rc, "ptr": f"0x{p.value:x}" if p.value else None}
        if rc == 0 and p.value:
            singular("raw_cuMemHostAlloc_tensor", int(p.value))
            if hasattr(lib, "cuMemFreeHost"):
                lib.cuMemFreeHost.argtypes = [ctypes.c_void_p]
                lib.cuMemFreeHost.restype = ctypes.c_int
                out["cuMemFreeHost_rc"] = int(lib.cuMemFreeHost(p))
    else:
        out["cuMemHostAlloc"] = "not_exported"
    out["cuda_enum_expectations"] = {
        "CU_MEMORYTYPE_HOST": 1, "CU_MEMORYTYPE_DEVICE": 2,
        "CU_MEMORYTYPE_ARRAY": 3, "CU_MEMORYTYPE_UNIFIED": 4}
    return out


def hip_pointer_attributes_diag():
    """What raw hipMemoryType does the HIP runtime report for the same pointers?"""
    hip_path = os.path.join(
        os.environ.get("HIP_PATH", r"G:\zluda\hip"), "bin", "amdhip64_7.dll")
    hip = ctypes.CDLL(hip_path)
    hip.hipPointerGetAttribute.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    hip.hipPointerGetAttribute.restype = ctypes.c_int
    out = {"hip_runtime": hip_path}

    def q(label, ptr):
        val = ctypes.c_int(-1)
        rc = int(hip.hipPointerGetAttribute(
            ctypes.byref(val), 2, ctypes.c_void_p(ptr)))
        out[label] = {"hipPointerGetAttribute_rc": rc, "memory_type": int(val.value)}

    pinned = torch.empty(1024 * 1024, dtype=torch.float32, pin_memory=True)
    dev = torch.empty(1024 * 1024, dtype=torch.float32, device="cuda")
    q("torch_pin_memory_tensor", pinned.data_ptr())
    q("torch_cuda_device_tensor", dev.data_ptr())
    out["hip_enum_reference"] = {
        "hipMemoryTypeUnregistered": 0, "hipMemoryTypeHost": 1,
        "hipMemoryTypeDevice": 2, "hipMemoryTypeArray": 3,
        "hipMemoryTypeUnified": 4}
    return out


def cudart_pointer_attributes_diag():
    """Replay exactly what torch's is_pinned() sees through cudart64_110."""
    cudart = ctypes.CDLL(CUDART)

    class CudaPointerAttributes(ctypes.Structure):
        _fields_ = [
            ("type", ctypes.c_int),
            ("device", ctypes.c_int),
            ("devicePointer", ctypes.c_void_p),
            ("hostPointer", ctypes.c_void_p),
        ]

    cudart.cudaPointerGetAttributes.argtypes = [
        ctypes.POINTER(CudaPointerAttributes), ctypes.c_void_p]
    cudart.cudaPointerGetAttributes.restype = ctypes.c_int
    cudart.cudaGetLastError.restype = ctypes.c_int
    cudart.cudaHostGetFlags.argtypes = [
        ctypes.POINTER(ctypes.c_uint), ctypes.c_void_p]
    cudart.cudaHostGetFlags.restype = ctypes.c_int
    cudart.cudaHostAlloc.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
    cudart.cudaHostAlloc.restype = ctypes.c_int
    cudart.cudaFreeHost.argtypes = [ctypes.c_void_p]
    cudart.cudaFreeHost.restype = ctypes.c_int

    out = {"cudart": CUDART}

    def clear_err():
        return int(cudart.cudaGetLastError())

    def attrs_of(label, ptr):
        a = CudaPointerAttributes()
        err = int(cudart.cudaPointerGetAttributes(
            ctypes.byref(a), ctypes.c_void_p(ptr)))
        last_err = clear_err()
        out[label] = {
            "ptr": f"0x{ptr:x}",
            "err": err,
            "last_error_after_call": last_err,
            "type": int(a.type),
            "device": int(a.device),
            "devicePointer": f"0x{a.devicePointer:x}" if a.devicePointer else None,
            "hostPointer": f"0x{a.hostPointer:x}" if a.hostPointer else None,
        }

    pinned = torch.empty(1024 * 1024, dtype=torch.float32, pin_memory=True)
    page = torch.empty(1024 * 1024, dtype=torch.float32)
    dev = torch.empty(1024 * 1024, dtype=torch.float32, device="cuda")
    attrs_of("torch_pin_memory_tensor", pinned.data_ptr())
    attrs_of("torch_pageable_tensor", page.data_ptr())
    attrs_of("torch_cuda_device_tensor", dev.data_ptr())

    flags = ctypes.c_uint(0)
    err = int(cudart.cudaHostGetFlags(
        ctypes.byref(flags), ctypes.c_void_p(pinned.data_ptr())))
    out["cudaHostGetFlags_pinned_tensor"] = {
        "err": err, "flags": int(flags.value), "last_error_after_call": clear_err()}

    raw = ctypes.c_void_p()
    err_alloc = int(cudart.cudaHostAlloc(ctypes.byref(raw), 1 << 20, 0))
    out["cudaHostAlloc"] = {"err": err_alloc,
                            "last_error_after_call": clear_err()}
    if err_alloc == 0 and raw.value:
        out["cudaHostAlloc"]["ptr"] = f"0x{raw.value:x}"
        attrs_of("raw_cudaHostAlloc_buffer", int(raw.value))
        flags_raw = ctypes.c_uint(0)
        err = int(cudart.cudaHostGetFlags(
            ctypes.byref(flags_raw), ctypes.c_void_p(raw.value)))
        out["cudaHostAlloc"]["cudaHostGetFlags"] = {
            "err": err, "flags": int(flags_raw.value),
            "last_error_after_call": clear_err()}
        out["cudaHostAlloc"]["cudaFreeHost_err"] = int(cudart.cudaFreeHost(
            ctypes.c_void_p(raw.value)))
        clear_err()

    out["is_pinned_tensor_flag"] = bool(pinned.is_pinned())
    out["note"] = (
        "torch's CUDAHooks::isPinnedPtr does cudaPointerGetAttributes and returns "
        "attr.type == cudaMemoryTypeHost (1). Expected for pin_memory buffer: "
        "err=0 type=1; for device memory: err=0 type=2")
    return out


def summary():
    n_checks = len(ITEMS)
    n_pass = sum(1 for r in ITEMS if r["status"] == "PASS")
    n_fail = sum(1 for r in ITEMS if r["status"] == "FAIL")
    detail = f"{n_pass}/{n_checks} checks passed, {n_fail} failed"
    record("SUMMARY", "PASS" if n_fail == 0 else "FAIL", detail)
    print(f"SUMMARY {detail}", flush=True)
    print(f"artifact: {OUT}", flush=True)


def main():
    # Torch-only checks first: they must be reportable even if a raw-diagnostic
    # ctypes call leaves the CUDA runtime error state dirty.
    probe("device_context", device_context)
    probe("runtime_alloc_copy_free", alloc_copy_free)
    probe("runtime_streams_events", streams_events)
    probe("runtime_pinned_flag", pinned_flag)
    probe("runtime_mem_get_info", mem_get_info)
    probe("pinned_transfer_timing", pinned_transfer_timing)
    probe("event_timing_accuracy", event_timing_accuracy)
    probe("cuda_graph_capture_replay", graph_capture_replay)
    # Diagnostics only (they explain a FAIL above, they are not requirements).
    probe("driver_pointer_attributes_diag", driver_pointer_attributes_diag)
    probe("hip_pointer_attributes_diag", hip_pointer_attributes_diag)
    probe("cudart_pointer_attributes_diag", cudart_pointer_attributes_diag)
    summary()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001 - persist top-level failure as an item
        record("TOPLEVEL_EXCEPTION", "FAIL", traceback.format_exc()[-400:])
        sys.exit(1)
