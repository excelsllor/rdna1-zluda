# CUDA graphs under ZLUDA on gfx1010

Status 2026-11-25: **working for PyTorch torch.cuda.CUDAGraph** after adding
three missing driver-API entry points to this fork.

Status 2026-12-11: **capture crash fixed and replay reimplemented in ZLUDA** —
see the last section for the implicit-capture fix, the driver-level recording
architecture, cross-DLL library capture and the end-to-end numbers (1.4–1.8x
faster than eager on the gdn2 training step).

## Why it matters for decode

The PyTorch decode loop is launch-bound on this stack: one token = ~24 layers x
~10 kernel launches. Measured decode throughput is 28-51 tok/s (ZLUDA/PyTorch)
versus 184-238 tok/s for llama.cpp on Vulkan (single command buffer per token),
so most of the gap is per-launch overhead, not GPU compute. CUDA graphs cut that
to one graph launch per token, which is exactly what llama.cpp benefits from.

## What was missing

PyTorch calls the CUDA runtime API; ZLUDA's runtime shim routes the old
(non-v2) entry points to the driver. Three of them were unimplemented, so
`torch.cuda.graph()` failed in `capture_begin` with `operation not supported`:

- `cuStreamBeginCapture` (legacy, no capture-mode argument)
- `cuStreamGetCaptureInfo` (legacy, 3-argument version)
- `cuGraphInstantiate` (without flags)

Everything else was already implemented (`cuStreamBeginCapture_v2`,
`cuStreamEndCapture`, `cuGraphInstantiateWithFlags`, `cuGraphLaunch`,
`cuGraphExecDestroy`, `cuGraphDestroy`, `cuStreamIsCapturing`).

## Implementation (this fork)

- `zluda/src/impl/stream.rs`
  - `begin_capture(stream)` -> `hipStreamBeginCapture(stream, GLOBAL)` (the
    legacy API has no mode argument; CUDA uses global capture semantics)
  - `get_capture_info(stream, status, id)` -> `hipStreamGetCaptureInfo`
- `zluda/src/impl/graph.rs`
  - `instantiate(exec, graph, error_node, log_buffer, buffer_size)` ->
    `hipGraphInstantiate`
- `zluda/src/lib.rs`: the three functions added to the `implemented` list.
- Debug aid: build-time gated logging of unimplemented API calls via
  `ZLUDA_DEBUG_UNIMPLEMENTED=1`, which is how the missing entry points were
  identified.

## Verified

Driver level (ctypes, side stream): `cuStreamBeginCapture_v2` -> 0,
`cuStreamEndCapture` -> 0, `cuGraphInstantiateWithFlags` -> 0,
`cuGraphLaunch` -> 0, results bit-exact.

PyTorch level (`torch.cuda.CUDAGraph` on a side stream):

```
capture ok
replay ok, max err 0.0
```

Limit: capturing the legacy default stream is unsupported by HIP (same
restriction as CUDA) - capture on a non-default (`torch.cuda.Stream`) stream,
as the PyTorch docs require.

## Next steps

- Re-run `torch.compile(mode="reduce-overhead")` with graphs enabled (Inductor
  cudagraph trees use side streams, so this is expected to work now).
- Validate `bench/graph_decode.py` (eager vs graph-replay decode) once the
  harness environment is stable; the measured kernel-launch count per eager
  decode step quantifies the remaining gap to Vulkan.
- bf16 emulation (`bf16` storage with fp32 compute) on ZLUDA: retest with
  in-place parameter conversion (the current implementation crashed without a
  report, most likely a VRAM spike on the 8 GB card).
## Decode gap analysis (why Vulkan is much faster at decode)

Measured on Qwen2.5-0.5B fp16, 1024-token context:

| quantity | value |
|---|---|
| PyTorch/ZLUDA eager decode | 34.0 ms/token (~29 tok/s) |
| llama.cpp/Vulkan decode | 4.2 ms/token (~240 tok/s) |
| trivial kernel launch on ZLUDA | 2.0 us |
| 240 launches/token (estimate) | ~0.5 ms |
| rocBLAS GEMV 1x896x896 | 24.7 us |
| rocBLAS GEMV 1x4864x896 (gate/up) | 47.5 us |
| rocBLAS GEMV 1x896x4864 (down_proj) | 251 us |
| Triton GEMV 1x896x896 | 21.6 us (1.14x faster) |
| Triton GEMV 1x4864x896 | 35.4 us (1.34x faster) |
| Triton GEMV 1x896x4864 | 35.8 us (7.0x faster) |

So kernel launches are cheap (2 us); CUDA graphs only remove ~0.5 ms/token and
cannot close an 8x gap alone. The decode gap comes from **the GEMM/GEMV kernels
themselves**: PyTorch's rocBLAS path spends 24.7-251 us per matvec (the MLP
down_proj is 251 us, 7x slower than an equivalent Triton kernel), while
llama.cpp uses hand-written bandwidth-bound GEMV kernels and packs a whole
token into a few command submissions. Attention (math SDPA with GQA expand) and
per-op elementwise/copies add the rest.

`zluda_ops.gemv` already provides fast Triton GEMV paths for small M and
`zluda_ops.auto` patches `F.linear` for decode shapes, but the end-to-end decode
improvement is not visible yet (26-29 tok/s measured with and without auto at
1k context), so the next step is to tune/extend those kernels for the exact
decode shapes (896/4864, bias, fp16) and fuse QKV/RoPE/KV-append rather than
relying on the generic path.

### torch.compile with cudagraphs: where it stops now

With the graph APIs implemented, `torch.compile(mode="reduce-overhead")` gets
through graph instantiation (`cuGraphInstantiateWithFlags` is called) and then
fails for two separate reasons:

1. Transformers' `DynamicCache` does `torch.cat` inside the compiled region -
   Inductor cudagraph trees reject writes to tensors captured from outside
   ("clone the tensor outside of torch.compile or use cudagraph_mark_step_begin").
   Fix on the model side: use `StaticCache` (fixed buffers).
2. Capturing the full forward with `StaticCache` then fails inside
   `cublasSgemm` during capture (`CUDA error: <unknown>`), i.e. ZLUDA's cuBLAS
   layer is not fully graph-capture-safe yet. Next step: audit `zluda_blas`
   for capture-unsafe behaviour (internal sync, stream handling) so that GEMMs
   can be recorded into a graph.

### bf16 emulation\r\n\r\nbf16 emulation (bf16 weights, fp32 compute) works on both backends with in-place\r\nparameter conversion: ZLUDA 5488 tok/s prefill / 29.6 decode / 2073 MB vs\r\n3812/26.0/2096 MB on native ROCm torch (native bf16: ZLUDA 3450/11.1, ROCm\r\n2845/10.6). The earlier "crash" was a harness run without the ZLUDA launcher,\r\nnot a GPU/VRAM problem.

## Graph-replayed decode: measured result

Two fixes made the decode step capturable end-to-end and fast:

1. `zluda_ops/auto.py` now flattens decode-layout `F.linear` inputs
   `(1, 1, D)` to `(1, D)` and dispatches them to the Triton GEMV kernels
   (previously the GEMV path only handled 2-D inputs, so decode silently fell
   back to rocBLAS: 0 GEMV calls per step). After the fix a decode step makes
   ~170 Triton GEMV calls (all Linear layers + lm_head) and no cuBLAS calls.
2. With that path the whole decode step is graph-capture safe:
   `torch.cuda.CUDAGraph` capture + replay works (the earlier capture failure
   inside `cublasSgemm` is avoided because no cuBLAS is left in the step).

Measured on Qwen2.5-0.5B fp16 with `bench/graph_decode.py` (StaticCache, fixed
decode position, 16 replay steps):

| context | eager ms/tok | eager tok/s | graph ms/tok | graph tok/s | speedup |
|---|---|---|---|---|---|
| 1024 | 39.9 | 25.1 | **11.4** | **87.6** | 3.5x |
| 2048 | 37.4 | 26.7 | **13.7** | **72.8** | 2.7x |

Reference: llama.cpp on Vulkan decodes at ~4.2 ms/token (238 tok/s) at 2k
context for the F16 GGUF, so PyTorch/ZLUDA is now within ~2-3x of the native
engine instead of ~8x. Remaining gap: the Triton GEMV kernels are not yet tuned
for the exact decode shapes (e.g. lm_head is a 151936x896 matvec), the graph
replays a frozen position (real generation needs position updates inside/around
the graph), and attention/flash-decoding at long context can be tuned further.

Note: eager decode with the GEMV patch is slightly slower than with rocBLAS
(39.9 vs 34.0 ms/token) because each Triton launch costs more CPU per call; the
graph replay removes that overhead entirely. This is why graphs are the right
delivery mechanism for the GEMV path.

## Reusable GraphDecoder module

`zluda_ops/graph_decode.py` provides `GraphDecoder(model, prompt_ids,
max_new_tokens)`: it prefills with `StaticCache`, captures one decode step on a
side stream (after `import zluda_ops.auto` so the Triton GEMV/FA kernels are in
place) and replays it. The static token and cache-position buffers are updated
**outside** the graph between replays, which is both correct (logits equal the
eager path bit-for-bit in controlled tests) and fast:

| measurement | result |
|---|---|
| replay-only decode, 256 ctx | 8.01 ms/tok -> **124.8 tok/s** |
| full generation (token readback each step), 256 ctx | 119.0 tok/s |
| replay-only decode, 1024 ctx | ~11.4 ms/tok -> 87.6 tok/s |
| replay-only decode, 2048 ctx | ~13.7 ms/tok -> 72.8 tok/s |
| eager PyTorch decode (reference) | 25-27 tok/s |
| llama.cpp Vulkan decode (reference) | 238 tok/s @2k |

The self-loop variant (argmax + token copy + position increment captured inside
the graph so that one replay advances a full token) is **not usable on ZLUDA**:
it degraded to ~1 tok/s and repeated tokens, indicating a graph-buffer
dependency/serialization problem in the HIP graph launch path. Keep the updates
outside the graph.

`lm_head` (151936x896 matvec) is the largest single decode op: rocBLAS 9.73 ms
vs Triton GEMV 0.86 ms (11x), which is why the GEMV path is essential for
decode on this card.


## РџСЂРѕРІРµСЂРєР° Рё Р·Р°РјРµСЂС‹ CUDA graphs (2026-11-29, clean run)

**Р’РµСЂРґРёРєС‚: CUDA graphs СЂР°Р±РѕС‚Р°СЋС‚ РїРѕР»РЅРѕС†РµРЅРЅРѕ РґР»СЏ capture/replay РЅР° ZLUDA/RDNA1.**
РџСЂРѕРІРµСЂРµРЅРѕ (`bench/cudagraph_quick.py`, `bench/cudagraph_verify.py`,
Р°СЂС‚РµС„Р°РєС‚С‹ `bench/results/cudagraph_quick.json`, `cudagraph_verify.json`):

| РїСЂРѕРІРµСЂРєР° | СЂРµР·СѓР»СЊС‚Р°С‚ |
|---|---|
| capture С†РµРїРѕС‡РєРё РёР· 12 СЏРґРµСЂ (GEMM rocBLAS + relu/add/mul) | OK |
| replay РїРѕСЃР»Рµ СЃРјРµРЅС‹ РІС…РѕРґРЅС‹С… РґР°РЅРЅС‹С… | OK, СЃРѕРІРїР°РґР°РµС‚ СЃ eager (err 0.0) |
| capture РїРѕР»РЅРѕРіРѕ decode-С€Р°РіР° Qwen2.5-0.5B (РІРєР»СЋС‡Р°СЏ Triton GEMV/attention) | OK |
| РґРµС‚РµСЂРјРёРЅРёР·Рј: greedy-С‚РѕРєРµРЅС‹ graph vs eager | **8/8 СЃРѕРІРїР°Р»Рё** (fused Рё plain) |
| РґРІРѕР№РЅРѕР№ replay / РїРѕРІС‚РѕСЂРЅС‹Р№ Р·Р°РїСѓСЃРє | OK |
| РјРёРєСЂРѕ-Р±РµРЅС‡ 12 СЏРґРµСЂ: eager 107.7 РјРєСЃ в†’ graph 94.4 РјРєСЃ | **1.14x** (СЃРЅСЏС‚РёРµ launch overhead) |

Р—Р°РјРµСЂС‹ СЃРєРѕСЂРѕСЃС‚Рё РґРµРєРѕРґР° (Qwen2.5-0.5B fp16, РєРѕРЅС‚РµРєСЃС‚ 1024, greedy):
| СЂРµР¶РёРј | ms/С‚РѕРєРµРЅ | С‚РѕРєРµРЅРѕРІ/СЃ |
|---|---|---|
| eager (РѕР±С‹С‡РЅС‹Р№ С†РёРєР», СЃ РІС‹Р±РѕСЂРѕРј С‚РѕРєРµРЅР°) | 22.63 | 44.2 |
| CUDA-graph replay (Р±РµР· РѕР±СЂР°С‚РЅРѕР№ СЃРІСЏР·Рё) | 10.88 | 91.9 |
| CUDA-graph replay + fused attention | 8.63 | **115.8** |
| CUDA-graph generate end-to-end (СЃ argmax/item) | 13.77 | 72.6 |
| CUDA-graph generate + fused attention | 11.07 | **90.4** |

РС‚РѕРі: РіСЂР°С„С‹ СЂРµР°Р»СЊРЅРѕ СЃРЅРёРјР°СЋС‚ launch-РѕРІРµСЂС…РµРґ CPU (РЅР° eager-С†РёРєР»Рµ СЌРєРѕРЅРѕРјРёСЏ 1.6-2.1x
end-to-end, 2.1-2.6x РІ СЂРµР¶РёРјРµ replay-Р·Р°РјРµСЂР°), С‚РѕРєРµРЅС‹ РёРґРµРЅС‚РёС‡РЅС‹ eager.
РћРіСЂР°РЅРёС‡РµРЅРёСЏ: С„РёРєСЃРёСЂРѕРІР°РЅРЅС‹Рµ С„РѕСЂРјС‹/Р±СѓС„РµСЂС‹ (РІС…РѕРґ РѕР±РЅРѕРІР»СЏРµС‚СЃСЏ С‡РµСЂРµР· СЃС‚Р°С‚РёС‡РµСЃРєРёРµ
С‚РµРЅР·РѕСЂС‹), `cuGraphExecUpdate`/memory-nodes РѕС‚РґРµР»СЊРЅРѕ РЅРµ РїСЂРѕРІРµСЂСЏР»РёСЃСЊ; capture
С‚СЂРµР±СѓРµС‚ non-default stream (torch.cuda.graph РЅР° side-stream).


## 2026-12-11: capture crash fixed, replay reimplemented in ZLUDA

### What was broken

1. **`hipStreamEndCapture` crash (0xC0000005) when capturing autograd backward.**
   During a captured backward PyTorch's autograd engine does
   `hipEventCreateWithFlags` -> `hipEventRecord` on the capture stream ->
   `hipStreamWaitEvent` from the default stream -> `hipEventDestroy`. A wait on
   an event that the captured graph itself produced is an implicit-capture
   violation: `hipStreamGetCaptureInfo` starts returning
   `hipErrorStreamCaptureImplicit`, and the vendor runtime then crashes in
   `hipStreamEndCapture`. Capture modes (global/thread-local/relaxed) made no
   difference; `torch.autograd.set_multithreading_enabled(False)` did not help.

   Fix (`zluda/src/impl/stream.rs`): while a capture is active, remember the
   event handles recorded on the capture stream (`ACTIVE_CAPTURES` counter +
   `capture_events` set). `cuStreamWaitEvent` on one of those events is dropped
   (the graph already orders that work); the event is forgotten on destroy.
   `zluda/src/impl/memory.rs` also skips the emulated zero-fill
   (`hipMemsetD8Async` + `hipStreamSynchronize`) while capturing, because that
   synchronize is another implicit-capture violation.

2. **Replay was slower than eager.** `hipGraphLaunch` costs ~5-6 us per node on
   this runtime; the gdn2 training step has 86 nodes, so replay took ~1.99 ms
   against 0.26 ms of GPU work. ZLUDA now records the capture itself and
   re-executes it with ordinary HIP calls.

### Architecture

- `zluda/src/impl/graph.rs` — `Command::{Kernel, Memcpy, Memset, Library}`,
  `KernelArgs::{Array, Packed}` (arguments copied at launch time, pointers
  precomputed once), a `Recorder` filled during capture, `graph_plans()` on
  `hipGraph_t` and `exec_plans()` on `hipGraphExec_t`. `capture_begin` /
  `capture_end` / `capture_abort` are driven from `stream.rs`; `launch` replays
  the plan (kernel = `hipModuleLaunchKernel`, memcpy = `hipMemcpyAsync`,
  memset = `hipMemsetD8/D16/D32Async`) and falls back to `hipGraphLaunch` when
  the capture contained anything the recorder cannot reproduce.
  `ZLUDA_GRAPH_HIP_REPLAY=1` forces the vendor path (A/B), `ZLUDA_GRAPH_DEBUG=1`
  and `ZLUDA_GRAPH_STATS=1|2` are diagnostics, and outside a capture the whole
  recording path costs one atomic load.
- `zluda/src/impl/function.rs` / `memory.rs` — every launch/memcpy/memset made
  while a capture is active is recorded with a copy of its arguments
  (`Function::explicit_args_size_align`, extended with per-kernel argument
  sizes derived from the PTX AST in `zluda/src/impl/module.rs`).
- **Cross-DLL library capture.** `cublas64_*.dll` / `cublasLt64_*.dll` call
  rocBLAS directly, so their kernels are invisible to `function.rs`. Both shims
  now expose `zluda_graph_is_capturing` / `zluda_graph_record_library`
  (`zluda_blas/src/graph_hook.rs`, `zluda_blaslt/src/graph_hook.rs`), record an
  opaque GEMM payload while capturing and replay it by calling the same
  `rocblas_gemm_ex` / `rocblaslt` matmul on the target stream. The per-step
  gdn2 graph contains 2 cublasLt GEMMs + 1 cuBLAS GEMM; without this the plan
  would silently miss 3 of 83 nodes.

### Numbers (gdn2 layer D=168 H=3, batch 2 seq 256, `bench/gdn2_graph_bench2.py`)

| mode | eager wall | replay wall | speedup | loss/grad diff |
|---|---|---|---|---|
| 0 (layer only) | 2.61-3.31 ms | 1.87 ms | **1.40-1.77x** | 0.0 / 0.0 |
| 1 (GDN2_FUSED=1) | 2.97-3.14 ms | 1.72-1.76 ms | **1.72-1.78x** | 0.0 / 0.0 |

Vendor `hipGraphLaunch` on the same graph: 1.99 ms flat (no plan), i.e. the
custom replay is 2-7x faster than the vendor replay path. `--iters 50` wall
numbers are stable across runs; the recorded plan is 86 commands (80 kernels,
3 library GEMMs, 3 D2D memcpys) matching the vendor graph's 86 nodes.

**Measurement caveat.** `torch.cuda.Event` brackets only the GPU timeline:
eager's CPU enqueue cost (~2.6 ms/step on this stack) is invisible there, while
replay enqueues in ~0.1 ms and its GPU work shows up almost fully. That is why
the event-timed `graph_ms` looks 6-10x worse than `eager_ms` while the
end-to-end training loop is 1.4-1.8x faster with graphs. The benchmark now
reports `eager_wall_ms` / `graph_wall_ms` next to the event numbers; use the
wall numbers for training-loop decisions.

### Known limits

- Capturing the legacy default stream is still unsupported (HIP restriction);
  capture on a `torch.cuda.Stream`.
- After a HIP capture, ordinary eager launches stay slower in the same process
  (~2.5 ms/step here) even after the graph is destroyed; reproduced with
  `ZLUDA_GRAPH_HIP_REPLAY=1`, so it is a vendor HIP capture side effect, not
  ZLUDA's recorder. Do not mix a long-lived captured graph with eager training
  in one process when measuring.
- Graphs help launch-bound workloads; a GPU-bound step sees no win.
