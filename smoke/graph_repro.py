"""Minimal CUDA-graph capture reproducer for ZLUDA (G4).

Two independent probes:
  A) torch.cuda.CUDAGraph capture (what the model needs)
  B) raw cudart runtime API via ctypes (cudaStreamBeginCapture/EndCapture/
     GraphInstantiate/GraphLaunch) to find which single call returns 801
  C) raw driver API (nvcuda.dll) to see which cu* graph entry points exist
"""
import ctypes
import sys
import traceback
from pathlib import Path

import torch

LIB = Path(torch.__file__).parent / "lib"
print(f"[env] torch={torch.__version__} hip={torch.version.hip} cuda={torch.version.cuda}")
print(f"[env] device={torch.cuda.get_device_name(0)}")


def probe_a_torch():
    print("\n=== A) torch.cuda.CUDAGraph ===")
    try:
        x = torch.ones(1024, 1024, device="cuda", dtype=torch.float16)
        y = torch.empty_like(x)
        torch.cuda.synchronize()

        # warmup on a side stream (required by torch before capture)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                torch.matmul(x, x)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g):
                y.copy_(x)
                y.add_(1.0)
                z = torch.matmul(x, x)
            print("[A] capture OK (copy+add+matmul)")
        except Exception as e:
            print(f"[A] capture FAILED: {e!r}")
            return

        y.fill_(0)
        g.replay()
        torch.cuda.synchronize()
        print(f"[A] replay result y[0,0]={y[0, 0].item()} (expect 2.0)")
        g.replay()
        g.replay()
        torch.cuda.synchronize()
        ref = torch.ones_like(y) + 1.0
        refz = torch.matmul(torch.ones_like(x), torch.ones_like(x))
        print(f"[A] replay x3 y matches x+1: {torch.equal(y, ref)}"
              f"  matmul matches: {torch.allclose(z, refz, atol=1e-2)}")
    except Exception:
        traceback.print_exc()


def probe_b_runtime():
    print("\n=== B) raw runtime API (cudart64_110.dll) ===")
    rt = ctypes.WinDLL(str(LIB / "cudart64_110.dll"))
    c_void_p = ctypes.c_void_p
    c_int = ctypes.c_int
    c_size = ctypes.c_size_t
    c_ull = ctypes.c_ulonglong

    def chk(name, rc):
        print(f"[B] {name:34s} -> {rc}")
        return rc

    stream = c_void_p()
    chk("cudaStreamCreate", rt.cudaStreamCreate(ctypes.byref(stream)))
    status = c_int(0)
    chk("cudaStreamIsCapturing(before)", rt.cudaStreamIsCapturing(stream, ctypes.byref(status)))
    print(f"[B]   status={status.value} (0=none)")

    rc = rt.cudaStreamBeginCapture(stream, c_int(1))
    chk("cudaStreamBeginCapture(ThreadLocal)", rc)
    if rc != 0:
        return
    chk("cudaStreamIsCapturing(during)", rt.cudaStreamIsCapturing(stream, ctypes.byref(status)))
    print(f"[B]   status={status.value} (1=active)")
    cap_id = c_ull(0)
    graph_info = c_void_p()
    n_dep = c_size(0)
    deps = ctypes.POINTER(c_void_p)()
    rc = rt.cudaStreamGetCaptureInfo(stream, ctypes.byref(status), ctypes.byref(cap_id))
    chk("cudaStreamGetCaptureInfo", rc)
    # a couple of captured ops
    buf = torch.zeros(256, device="cuda", dtype=torch.float32)
    chk("cudaMemsetAsync", rt.cudaMemsetAsync(c_void_p(buf.data_ptr()), c_int(0), c_size(1024), stream))

    graph = c_void_p()
    rc = rt.cudaStreamEndCapture(stream, ctypes.byref(graph))
    chk("cudaStreamEndCapture", rc)
    if rc != 0:
        return
    print(f"[B]   graph={graph.value:#x}")
    nn = c_size(0)
    chk("cudaGraphGetNodes(NULL)", rt.cudaGraphGetNodes(graph, None, ctypes.byref(nn)))
    print(f"[B]   nodes={nn.value}")

    err_node = c_ull(0)
    log_buf = ctypes.create_string_buffer(512)
    exec_h = c_void_p()
    rc = rt.cudaGraphInstantiate(ctypes.byref(exec_h), graph, ctypes.byref(err_node),
                                 log_buf, c_size(512))
    chk("cudaGraphInstantiate", rc)
    print(f"[B]   exec={exec_h.value} err_node={err_node.value} log={log_buf.value!r}")
    if rc != 0:
        return

    chk("cudaGraphUpload", rt.cudaGraphUpload(exec_h, stream))
    chk("cudaGraphLaunch", rt.cudaGraphLaunch(exec_h, stream))
    chk("cudaStreamSynchronize", rt.cudaStreamSynchronize(stream))
    got = buf.view(-1)[0].item()
    print(f"[B]   after launch buf[0]={got}")

    # graph exec update path (torch uses it for replay with changing shapes? cheap to check)
    rc = rt.cudaGraphExecUpdate(exec_h, graph, ctypes.byref(err_node), log_buf)
    chk("cudaGraphExecUpdate(old sig)", rc)
    chk("cudaGraphExecDestroy", rt.cudaGraphExecDestroy(exec_h))
    chk("cudaGraphDestroy", rt.cudaGraphDestroy(graph))
    chk("cudaStreamDestroy", rt.cudaStreamDestroy(stream))


def probe_c_driver():
    print("\n=== C) raw driver API (nvcuda.dll exports) ===")
    drv = ctypes.WinDLL("nvcuda.dll")
    for name in ["cuGraphCreate", "cuGraphAddKernelNode", "cuGraphAddMemcpyNode",
                 "cuGraphInstantiate", "cuGraphInstantiateWithFlags", "cuGraphLaunch",
                 "cuGraphUpload", "cuGraphGetNodes", "cuGraphExecUpdate",
                 "cuStreamBeginCapture", "cuStreamBeginCapture_v2",
                 "cuStreamEndCapture", "cuStreamIsCapturing",
                 "cuStreamGetCaptureInfo", "cuStreamGetCaptureInfo_v2",
                 "cuGraphExecDestroy", "cuGraphDestroy", "cuGraphExecGetFlags"]:
        try:
            getattr(drv, name)
            print(f"[C] {name:32s} exported")
        except AttributeError:
            print(f"[C] {name:32s} MISSING")
    # call cuGraphCreate
    c_void_p = ctypes.c_void_p
    g = c_void_p()
    rc = drv.cuGraphCreate(ctypes.byref(g), ctypes.c_uint(0))
    print(f"[C] cuGraphCreate -> {rc}")
    st = ctypes.c_int(0)
    rc = drv.cuStreamIsCapturing(c_void_p(None), ctypes.byref(st))
    print(f"[C] cuStreamIsCapturing(NULL) -> {rc} status={st.value}")
    rc = drv.cuStreamBeginCapture_v2(c_void_p(None), ctypes.c_int(1))
    print(f"[C] cuStreamBeginCapture_v2(NULL,ThreadLocal) -> {rc}")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "abc"
    if "a" in which:
        probe_a_torch()
    if "b" in which:
        probe_b_runtime()
    if "c" in which:
        probe_c_driver()
