# CUDA graphs under ZLUDA on gfx1010

Status 2026-11-25: **working for PyTorch `torch.cuda.CUDAGraph`** after adding
three missing driver-API entry points to this fork.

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
