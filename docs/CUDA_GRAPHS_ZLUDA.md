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


## Проверка и замеры CUDA graphs (2026-11-29, clean run)

**Вердикт: CUDA graphs работают полноценно для capture/replay на ZLUDA/RDNA1.**
Проверено (`bench/cudagraph_quick.py`, `bench/cudagraph_verify.py`,
артефакты `bench/results/cudagraph_quick.json`, `cudagraph_verify.json`):

| проверка | результат |
|---|---|
| capture цепочки из 12 ядер (GEMM rocBLAS + relu/add/mul) | OK |
| replay после смены входных данных | OK, совпадает с eager (err 0.0) |
| capture полного decode-шага Qwen2.5-0.5B (включая Triton GEMV/attention) | OK |
| детерминизм: greedy-токены graph vs eager | **8/8 совпали** (fused и plain) |
| двойной replay / повторный запуск | OK |
| микро-бенч 12 ядер: eager 107.7 мкс → graph 94.4 мкс | **1.14x** (снятие launch overhead) |

Замеры скорости декода (Qwen2.5-0.5B fp16, контекст 1024, greedy):
| режим | ms/токен | токенов/с |
|---|---|---|
| eager (обычный цикл, с выбором токена) | 22.63 | 44.2 |
| CUDA-graph replay (без обратной связи) | 10.88 | 91.9 |
| CUDA-graph replay + fused attention | 8.63 | **115.8** |
| CUDA-graph generate end-to-end (с argmax/item) | 13.77 | 72.6 |
| CUDA-graph generate + fused attention | 11.07 | **90.4** |

Итог: графы реально снимают launch-оверхед CPU (на eager-цикле экономия 1.6-2.1x
end-to-end, 2.1-2.6x в режиме replay-замера), токены идентичны eager.
Ограничения: фиксированные формы/буферы (вход обновляется через статические
тензоры), `cuGraphExecUpdate`/memory-nodes отдельно не проверялись; capture
требует non-default stream (torch.cuda.graph на side-stream).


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

### 2026-12-11 (2): every rocBLAS GEMM entry point records into the plan

Real-model training graphs have thousands of nodes, and their GEMMs are
launched inside rocBLAS rather than through the CUDA driver API. The recorder
used to see only `rocblas_gemm_ex`, so a graph with 10,293 kernel nodes
recorded 10,173, `capture_matches_graph` rejected the plan and the launch fell
back to vendor `hipGraphLaunch` - which costs ~100 us per node on RDNA1
Windows (~1 s for that graph, slower than eager).

`zluda_blas/src/graph_hook.rs` now records every entry point that can launch a
rocBLAS kernel. Scalar arguments are copied by value at capture time (host
`alpha`/`beta` would otherwise dangle), device pointers are stored as `usize`,
and replay re-issues the same rocBLAS call on the graph's stream:

| kind | recorded entry point | replay |
|------|----------------------|--------|
| 1 | `rocblas_gemm_ex` | `rocblas_gemm_ex` |
| 2 | `rocblas_hgemm` | `rocblas_hgemm` |
| 3 | `rocblas_sgemm` | `rocblas_sgemm` |
| 4 | `rocblas_sgemm_strided_batched` | `rocblas_sgemm_strided_batched` |
| 5 | `rocblas_gemm_batched_ex` | `rocblas_gemm_batched_ex` |
| 6 | `rocblas_gemm_strided_batched_ex` | `rocblas_gemm_strided_batched_ex` |
| 7 | ZLUDA's M=1 GEMV kernel (`try_gemv_m1`) | `gemv::launch` |

Which form maps where: 3-D matmuls (`torch.bmm`, `torch.baddbmm`, batched
linear) land in 4/6, the legacy `cublasSgemm`/`cublasHgemm` API in 2/3, plain
`cublasGemmEx`/hipBLASLt-routed matmuls in 1, M=1 decode matvecs in 7.

Verification (`bench/graph_lib_entries.py`, one captured graph per form, replay vs
eager): `mm` fp16/fp32/bf16, `addmm`, `bmm` fp16/fp32, `baddbmm`, `mv` - all
`maxdiff 0.0`, 8/8 plans used (`[graph] launch replay commands=N`), zero
"recorded commands do not match the vendor graph" lines; identical with
`ROCBLAS_USE_HIPBLASLT=0`. GDN-2 bench still matches and stays fast: wall
1.29x (mode 0) / 1.40x (mode 1), loss/grad diff 0.0.

Expected effect on the real model: with all 10,293 nodes in the plan the CPU
side of a replay is ~1.3 us/node (~13-15 ms) plus GPU time, instead of the
vendor's ~1 s.
## 2026-12-11 (3): library-kernel slack, cached replay entry points, GPU/CPU probe

A real training model with 10 293 kernel nodes exposed two problems that the
synthetic benchmarks did not show.

**1. Vendor graphs legitimately contain kernels that the plan does not have.**
The plan records every launch that goes through the CUDA driver API and every
rocBLAS/hipBLASLt call as one `Library` command. A library call can launch more
than one HIP kernel (split-K GEMMs, epilogue kernels), so the vendor graph then
has *more* kernel nodes than the plan has `Kernel` + `Library` commands. The old
check required exact equality and therefore rejected the whole graph (10 293
vendor kernels vs 10 281 recorded commands), falling back to the vendor
`hipGraphLaunch` path. `capture_matches_graph` now requires
`vendor_kernels >= recorded_kernels` (plus exact memcpy/memset counts) and prints
how many extra kernel nodes belong to library calls; those kernels are replayed
by re-issuing the library call itself. Everything that goes through the CUDA API
is still recorded, so the vendor graph can never contain *fewer* kernel nodes
than the plan. `ZLUDA_GRAPH_STRICT=1` restores the exact equality check for
diagnostics.

**2. The replay entry point of the shims was resolved per command.** A
`GetModuleHandleA`/`GetProcAddress` pair costs several microseconds under the
loader lock and dominated plans with thousands of library calls. Both shim entry
points are now resolved once per DLL and cached in a `OnceLock`
(`cached_library_replay`). Measured on `gemm400` (400 × 96³ fp16 `torch.mm`):

| case | eager wall | replay wall (before) | replay wall (after) |
|---|---|---|---|
| 400 GEMMs | 3.7 ms | 10.7 ms (2.6x slower) | **1.9 ms (2.0x faster)** |
| 800 elementwise kernels | 2.3 ms | 0.5 ms | **0.7 ms** |

`bench/graph_lib_entries.py` still reports 8/8 `maxdiff 0.0`; GDN-2: mode 0
`wall eager 2.312 ms -> replay 2.010 ms (1.15x)`, mode 1
`2.410 -> 1.714 ms (1.41x)`.

**3. `ZLUDA_GRAPH_SYNC=1` probe.** For diagnosing "the graph is slower than
eager" reports it now waits for the replay stream inside `cuGraphLaunch` and
prints `[graph] replay gpu (synced) … ms, total … ms` next to the existing CPU
total. GDN-2 numbers with the probe: CPU 0.06 ms, GPU 1.9 ms per replay — i.e.
the plan itself is not the bottleneck; the remaining step time is outside the
replay (Python/autograd/framework overhead). Do not leave the probe enabled: it
serializes host and device.

## 2026-12-13: replay is only fast while there is free VRAM

Diagnosing a user report ("DSA model: eager 377 ms, graph replay 1230 ms") produced a
clean attribution and one important operational rule.

The same plan (10,623 commands: 9,631 kernels, 650 library calls, 342 copies) measured
376-379 ms right after a capture, i.e. exactly eager (377-383 ms) and exactly the vendor
`hipGraphLaunch` (377-383 ms). When the capture-time allocator pool was close to full the
identical replays took 1230-1312 ms, and eager steps after the capture degraded to
1142-1173 ms as well, so the graph was not the slow part.

Root cause: `torch.cuda.graph` keeps every transient allocation of the captured steps
alive in its private pool. For this model the pool reserved ~6 GiB of the 8 GiB card and
left only ~388 MiB free. Any subsequent work (eager or replay) then allocates inside that
small window, and `hipMalloc`/`hipFree` churn makes everything roughly 3x slower. Calling
`torch.cuda.empty_cache()` after the capture cannot help: the pool is owned by the graph.

Mitigation that works: call `torch.cuda.empty_cache()` **before** capture. Measured with
the same model: free VRAM pre-capture 7465 MiB (reserved 144 MiB), post-capture free
3160 MiB, eager after the capture 459-473 ms, replay 376-378 ms. Reproduced twice.

Also refuted here: the "each replayed kernel gets its own stream / implicit
serialization" hypothesis. Instrumentation in `zluda/src/impl/function.rs` and
`zluda/src/impl/graph.rs` showed eager launches and the replay running on the same
stream (`stream=0x0`, the legacy default stream; the capture side stream is an internal
one). A prototype `ZLUDA_GRAPH_REPLAY_STREAM=1` path (dedicated non-blocking stream with
an event bridge) measured 1.19x end-to-end on GDN-2 versus 1.25x for the default path -
no win, and it was reverted.

Per-command GPU events (`ZLUDA_GRAPH_STATS=3`) for the 10,623-command plan: kernels
556 ms, library calls 98 ms, copies 9 ms (events add ~30 us per command and inflate the
total, so use them for shares, not absolutes).

Practical rule for graph benchmarks: keep the allocator pool small with
`torch.cuda.empty_cache()` before capture, compare wall-clock (not event) timings, and
expect a captured pool to reduce free VRAM for everything that runs afterwards.