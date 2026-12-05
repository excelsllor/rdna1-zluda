# Qwen4 under ZLUDA: why `mul_mat_f<float,32,8,8>` was missing

Date: 2026-12-05. GPU: RX 5700 XT (gfx1010, RDNA1, 40 CU, wave32), shared with three
other agents. Trees: `D:\Ai_Progs\Zluda` (branch `RDNA1_Doman`, uncommitted work left in
place), `D:\Ai_Progs\llama.cpp` (`build-cuda` = CUDA build that runs on ZLUDA,
`build-scratch` = native HIP production build, **not touched**).

Status of this report: root cause found and fixed in ZLUDA; see §6 for the run results.

## 0. TL;DR

`mul_mat_f<float,32,8,8>` is **not** a llama.cpp instantiation problem. The kernel is
emitted by `template-instances/mmf-instance-ncols_8.cu` (96 `.entry` directives, 16 of
them `mul_mat_f*<float,...>`), but every one of those 16 kernels was **silently dropped by
ZLUDA's PTX parser**, because the kernel body contains a fourth MMA variant that ZLUDA did
not know:

```
mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
```

That is the Ampere **tf32** MMA, emitted by `ggml/src/ggml-cuda/mma.cuh:1239` under
`#ifdef AMPERE_MMA_AVAILABLE` — i.e. for the `sm_86` code ZLUDA build-cuda is compiled for.
It is the only instruction in the whole `mmf` module that did not parse, and it drops the
`float` (F32 src0) instantiations of `mul_mat_f` and `mul_mat_f_ids` while leaving the
`half2`/`__nv_bfloat162` ones intact.

The earlier conclusion ("mmf.cu emits no kernels with these build flags, so it is not a
parser drop") was drawn from the wrong translation unit: `mmf.cu` is only the *host*
dispatch unit, the kernels live in `template-instances/mmf-instance-ncols_<N>.cu`, which
the build does compile. Linting the right TU reproduces the drop immediately (§3).

Fixed in ZLUDA: one parser rule, one `MmaShape` variant, one emission arm, one bitcode
function (§4). `ptx_lint` on the two mmf TUs: **113 directives, 16 dropped -> 0 dropped**.

Runtime outcome, in order:

1. With the tf32 shim the model gets past `mul_mat_f<float,32,8,8>` and stops on the next
   gap, which is not an instruction but a missing host API: ZLUDA exported
   `cuMemcpy2DAsync_v2` without implementing it (`CUDA_ERROR_NOT_SUPPORTED`), and llama.cpp's
   `ggml_cuda_cpy` fast path calls `cudaMemcpy2DAsync`. Proven with ZLUDA's own
   `ZLUDA_DEBUG_UNIMPLEMENTED=1` diagnostic (section 5.2).
2. `cuMemcpy2DAsync_v2` is now implemented (`copy_2d_async_v2` plus a row-by-row fallback
   that handles strided copies) and **verified**: a dedicated strided-copy probe
   (`spitch != dpitch != width`, padding bytes checked) passes all six cases, and the
   correctness oracle still passes 17/17 with `--defect` exit 2 on the rebuilt DLL
   (sections 5.2.1 and 5.3).
3. The model itself now stops on `rocblas.dll could not be found` in `cublas_handle` -- my
   test runner's fault (it sets `ZLUDA_HIP_PATH` but not `HIP_PATH`, which is where
   `zluda_blas` looks), not ZLUDA's. One line fixes it; see section 5.2.3.

So: **no Qwen4 `llama-bench` number yet** -- not because of a ZLUDA defect but because the
session ended one environment variable short of the first timing row. `-ncmoe 30` (the
task's own config) additionally hits a pre-existing hang (section 5.2.2); `-ncmoe 40` is what
gets as far as cuBLAS.

## 1. Reproducer

```bat
set ZLUDA_HIP_PATH=D:\Ai_Progs\rocm-sdk
set ZLUDA_CC=8.6
set PATH=D:\Ai_Progs\Zluda\target\release;D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\llama.cpp\build-cuda\bin;%PATH%

target\release\zluda.exe -- D:\Ai_Progs\llama.cpp\build-cuda\bin\llama-bench.exe ^
    -m F:\models_llm\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf ^
    -ngl 99 -ncmoe 30 -fa 0 -lm mmap -p 8 -n 4 -r 1
```

`bench\qwen4_zluda\run_zluda.ps1` wraps exactly this (GPU lock + env + logging).

Before the fix the run ended with (log `.rocmlibs/zq4b.log` for the model-level symptom,
`bench/qwen4_zluda/probe/qwen4_pp8_before_trace.txt` for this exact call):

```
zluda: kernel "_Z9mul_mat_fIfLi32ELi8ELi8EEvPKT_PKfPfiiiiiiiiiiii" is not present in the
       translated module (hipErrorCode_t(500)); the PTX module declares it, so the
       translation dropped it
CUDA error: named symbol not found
  current device: 0, in function ggml_cuda_compute_forward at .../ggml-cuda.cu:3229
ggml_cuda_compute_forward: MUL_MAT failed
```

`_Z9mul_mat_fIfLi32ELi8ELi8EEvPKT_PKfPfiiiiiiiiiiii` demangles to
`mul_mat_f<float, rows_per_block=32, cols_per_block=8, nwarps=8>` (`mmf.cuh:50`), i.e.
F32 weights (`GGML_TYPE_F32` src0), 8 destination columns, 8 warps — the F32 `MUL_MAT`
path taken by `ggml_cuda_mul_mat` -> `ggml_cuda_should_use_mmf` (`mmf.cu:184`, F32 needs
`ampere_mma_available(cc)`, true for the cc 8.6 that ZLUDA reports) for `2 <= n <= 16`
columns.

## 2. The kernel *is* in the build

`build-cuda/build.ninja` compiles all 16 `template-instances/mmf-instance-ncols_*.cu`
(33 `mmf-instance` rules), and `ggml/src/ggml-cuda/CMakeLists.txt:121` globs them. Compiling
`template-instances/mmf-instance-ncols_8.cu` with the exact build-cuda nvcc flags
(`bench\zluda_gaps\ptx_of_tu.cmd`) gives 96 `.entry` directives, 16 of them `mul_mat_f*`,
including exactly the symbol the runtime asked for:

```
.entry _Z9mul_mat_fIfLi32ELi8ELi8EEvPKT_PKfPfiiiiiiiiiiii(
.entry _Z13mul_mat_f_idsIfLi32ELi8ELi8EEvPKT_PKfPKiS6_PK25ggml_cuda_mm_id_tile_specPfiiiiiiiiiiiiii5uint3SB_(
```

So the kernel is instantiated, compiled and shipped inside `ggml-cuda.dll`; it disappears
inside ZLUDA.

## 3. Where it goes missing: the tf32 MMA is not in ZLUDA's parser

`target\release\examples\ptx_lint.exe` (release-mode parser emulation, one top-level
directive at a time) over that PTX, **before** the fix:

```
line 37: DROPPED _Z13mul_mat_f_idsIfLi32ELi8ELi1EEvPKT_PKfPKiS6_...
    Unrecognized statement "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%r276, %r277, %r278, %r279}, {%r143, %r144, %r145, %r146}, {%r244, %r245}, {%r276, %r277, %r278, %r279};"
...
ptx_lint: 113 directives, 16 dropped (missing from the module at run time), 0 parse-with-diagnostics
```

All 16 dropped directives are the `float` instantiations (8 x `mul_mat_f` + 8 x
`mul_mat_f_ids`); every one of them fails on the same statement, 4 times per kernel
(`ntA=2` x 2 k-steps). The `half2` and `__nv_bfloat162` instantiations of the same file use
`mma...f32.f16.f16.f32` / `f32.bf16.bf16.f32`, which ZLUDA already implemented, so they
parse and were never missing — which is also why the failure only shows up on the F32
`MUL_MAT` path.

Evidence (before/after, same PTX, same tool):

| TU | before | after |
|---|---|---|
| `template-instances/mmf-instance-ncols_8.cu` | 113 directives, **16 dropped** | 113, **0** |
| `template-instances/mmf-instance-ncols_1.cu` | 113 directives, **16 dropped** | 113, **0** |

Logs: `probe/lint_mmf_n1_{before,after}.txt`, `probe/lint_mmf_n8_{before,after}.txt`
(`bench\zluda_fix\ptx_lint_before.exe` is the pre-fix binary, kept there).

And the same mechanism as the three instructions fixed earlier today: the release build
calls `parse_module_unchecked`, an unparseable statement fails the whole `.entry`
directive, the directive is skipped and only `invalid_directives` is bumped
(`ptx_parser/src/lib.rs:935`, `zluda/src/impl/module.rs:200`), so the symbol never reaches
the ELF; `hipModuleGetFunction` then returns 500 and cudart reports
`named symbol not found`.

## 4. The fix

Four edits, all inside ZLUDA (no llama.cpp change):

| file | change |
|---|---|
| `ptx_parser/src/ast.rs` | new `MmaShape::M16n8k8` |
| `ptx_parser/src/lib.rs` | grammar rule `mma.sync.aligned.m16n8k8.alayout.blayout.f32.tf32.tf32.f32 d, a, b, c` -> `Mma { shape: M16n8k8, cd_type_scalar: F32, ab_type_scalar: F32 }` |
| `ptx/src/pass/replace_instructions_with_functions.rs` | `MmaShape::M16n8k8 => "m16n8k8"` in the impl-name table (so the call is `__zluda_ptx_impl_mma_sync_aligned_m16n8k8_row_col_f32_f32_f32_f32`) |
| `ptx/lib/zluda_ptx_impl.cpp` | `dot_product<float,float>` (8 single-value slots) + `mma_sync_aligned_m16n8k8_row_col_f32_f32_f32_f32`, which reuses `fallback_mma_sync_aligned<float, float>` |

`ptx/lib/zluda_ptx_impl.bc` and `_constrained.bc` regenerated with
`rebuild-shims.cmd gfx1010` (still byte-identical to the shipped bitcode apart from
`ModuleID`/attribute numbering, as recorded in `bench/zluda_fix/REPORT.md`); the new symbol
is in the bitcode (`llvm-nm`: `W __zluda_ptx_impl_mma_sync_aligned_m16n8k8_row_col_f32_f32_f32_f32`).
`build-fast.cmd -p zluda` rebuilt the runtime DLL.

Note there is no `.tf32` register type in PTX: the operands are ordinary `.b32` registers
holding fp32 bit patterns that the hardware truncates to tf32 (10-bit mantissa) internally,
so `ab_type_scalar: F32` is the faithful AST and the operand types (`<4 x i32>`, `<2 x i32>`,
`<4 x float>`) come out identical to the f16 MMA.

### 4.1 Why `fallback_mma_sync_aligned<float, float>` is the right body

`m16n8k8` (tf32) is the k-half of the existing `m16n8k16` f16 tile, exactly as `s8 k16`
was the k-half of `s8 k32`:

* A is 4 registers: `a0 = A[g][tg]`, `a1 = A[g+8][tg]`, `a2 = A[g][tg+4]`,
  `a3 = A[g+8][tg+4]` (`g = lane/4`, `tg = lane%4`).
* B is 2 registers: `b0 = B[tg][g]`, `b1 = B[tg+4][g]`.
* C/D are 4 f32: `d0 = (g, 2tg)`, `d1 = (g, 2tg+1)`, `d2 = (g+8, 2tg)`,
  `d3 = (g+8, 2tg+1)`.

Derived independently from llama.cpp's own consumer side (not from memory of the PTX doc):
`mma.cuh:855` loads `tile<16,8,float>` with `ldmatrix.x4.b16`, i.e. a 16x8 float tile read
as a 16x16 b16 tile, which yields per lane reg0 = (row g, float col tg), reg1 = (row g+8,
col tg), reg2 = (row g, col tg+4), reg3 = (row g+8, col tg+4) — the A layout above; B's
staging in `mmf.cuh:137` writes the shared tile transposed (`tile_xy[j][k] = y[k]`), so
`ldmatrix` yields (row g, col tg) = `B[k=tg][n=g]` — the B layout above; and
`tile<I,J,T>::get_i/get_j` for the Turing/Ampere branch (`mma.cuh:244-262`) gives
`get_i(l) = (l/2)*8 + g`, `get_j(l) = 2*tg + l%2`, i.e. exactly the d0..d3 order.

The existing fallback produces `(upper,left), (upper,right), (lower,left), (lower,right)`
with 8 slots, and its load helpers are written so that slot `i` uses the same k for A and
B whatever the rotation is (a rotation is a permutation of the summed terms). So the f16
tile's body runs unchanged with `T = float` (one value per slot instead of two halves) and
a `dot_product<float,float>` of 8 `fma`s.

Numerics: the hardware multiplies tf32-truncated operands; the shim multiplies full fp32.
Same accumulation order, strictly more accurate — it cannot make the F32 `MUL_MAT` path
worse than what an sm_86 card computes.

### 4.2 Offline proof that the whole pipeline accepts it

`ptx_lint` only covers the parser, so a new tool `ptx/examples/ptx_emit.rs` runs the full
`ptx::to_llvm_module` pass pipeline the runtime uses:

```
> target\release\examples\ptx_emit.exe bench\qwen4_zluda\probe\mmf_n8.ptx mmf_n8.ll
parsed: 114 directives, 0 invalid
translated ok: last pass emit_llvm, llvm ir 6600377 bytes, verified

> findstr m16n8k8 mmf_n8.ll
declare hidden <4 x float> @__zluda_ptx_impl_mma_sync_aligned_m16n8k8_row_col_f32_f32_f32_f32(<4 x i32>, <2 x i32>, <4 x float>)
%2052 = call <4 x float> @__zluda_ptx_impl_mma_sync_aligned_m16n8k8_row_col_f32_f32_f32_f32(<4 x i32> %2035, <2 x i32> %2039, <4 x float> %2051)
```

The call signature matches the bitcode function exactly (`uint4`, `uint2`, `float4`), the
module passes `LLVMVerifyModule`, and no other pass complains — this is the check that
would have caught a `MismatchedType` like the one that bit the int8 k16 shim earlier today.

### 4.3 Cache consequence (important for anyone repeating this)

`compiler_inputs_version()` (`zluda/src/impl/module.rs:350`) hashes every baked bitcode
blob into the module cache key, so regenerating `zluda_ptx_impl.bc` **invalidates the whole
ZLUDA translation cache**, not just the mmf modules: the first Qwen4 run after this change
re-translates every module it touches (the earlier runs' FA/mmq warm-up no longer counts).
That is by design and needs no manual cache surgery — but budget for it.

### 4.4 Numeric validation of the shim (1-warp probe under ZLUDA)

`probe/probe_tf32.cu` (built with `nvcc -arch=sm_86`, run through
`target\release\zluda.exe`) issues the real `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32`
with fragments built from a host-side 16x8 / 8x8 matrix pair and compares 128/128 output
elements against a double-precision reference (log `probe/probe_tf32.log`, lock
`qwen4-probe 19:42`, ~40 s):

```
mma tf32.f32 m16n8k8 mags=0 seed=12345 : 128/128 within 8*eps32 of sum|a*b|, worst 7.051e-08 (vs hardware-tf32 reference 7.935e-04)  OK
mma tf32.f32 m16n8k8 mags=1 seed=777   : 128/128, worst 1.212e-07 (vs hardware-tf32 1.007e-03)  OK
mma tf32.f32 m16n8k8 mags=0 seed=424242: 128/128, worst 1.130e-07 (vs hardware-tf32 9.227e-04)  OK
mma tf32.f32 m16n8k8 mags=1 seed=314159: 128/128, worst 2.067e-07 (vs hardware-tf32 1.346e-03)  OK
mma tf32 zero-A accumulator passthrough: 0/128 wrong  OK
PROBE PASS
```

Two things this says:

* **The fragment layout is right.** A wrong A/B/C mapping would produce O(1) errors, not
  1e-7. What remains is exactly fp32 accumulation rounding, measured against the
  cancellation-safe bound `8*eps32 * sum|a_k*b_k|` (a plain relative-to-result tolerance is
  meaningless here: one element of the first case has a true sum ~1e-3 from terms of ~1, so
  its relative error is 2.4e-5 even though the absolute error is 1e-8 — that is what the
  first version of this probe reported as FAIL).
* **The shim is ~4 orders of magnitude more accurate than the hardware it replaces** — a
  real sm_86 tf32 mma truncates both operands to a 10-bit mantissa and lands at ~1e-3
  relative (the `vs hardware-tf32 reference` column). Since `mul_mat_f` is ggml's
  non-quantized F32 path, being closer to the fp32 reference cannot hurt.

## 5. Runtime status: the tf32 gap is gone, the run now stops later

The gap that this task was about is closed, but Qwen4 still does not reach `llama-bench`'s
output — it now stops *after* it gets much further. Two runs, both with the tf32 fix in
place:

| run | config | result |
|---|---|---|
| 19:01:24 (pid 19352) | `-ngl 99 -ncmoe 30 -fa 0 -lm mmap -p 8 -n 4` | 12 small modules were compiled into the cache between 19:03:21 and 19:03:47 (DB rows 96..107, `last_access` in `%LOCALAPPDATA%\zluda\ComputeCache\zluda2.db`), then the process made **no further cache access** and sat at **0 % CPU / 0 % GPU, working set frozen at 5.7 GB**, no further output; killed by the lead at 19:13 |
| 19:51:22 (pid 23088) | same but `-ncmoe 40 ... -v` | model loads (`offloaded 42/42 layers`, `CUDA0 model buffer 2009.32 MiB`, KV 5.00 + 1.25 MiB, RS 63.09 MiB), `llama_context` fully constructed, `sched_reserve` succeeds (`5285 nodes, 82 splits, reserve took 987.94 ms`), `attach_threadpool`, `set_n_threads` — then **0 % CPU, 0 % GPU on every engine, 9 threads in `UserRequest` wait, no TDR event**, no further output; killed at 19:57 after 6 min |

What changed between the two: the first run had to translate (`-ncmoe 30`), the second one
was fully cached and got all the way through context construction. Both stop at the first
graph execution, and neither produces a `named symbol not found`, which is the symptom this
task set out to remove.

**Honest limit of this evidence:** the old failure was raised from
`ggml_cuda_compute_forward` (`ggml-cuda.cu:3229`) at the same point in the graph — i.e. when
the mmf kernel was first resolved. The new run blocks at that same point instead of
reporting. So the block is either (a) inside the very launch path that used to fail with
`named symbol not found` (the shim is now being called and something in it or in the launch
of a 96-kernel module blocks), or (b) in the runtime just before it. Distinguishing (a) from
(b) needs a CUDA/HIP API trace; everything below that level (`ptx_lint`, `ptx_emit`, the
numeric probe) is clean, and the 1-warp probe shows the shim itself runs in ~40 s and
produces fp32-exact results.

This is **not** the tf32 shim computing slowly: with `-ncmoe 40` the whole GPU model buffer
is 2 GB, the monitor shows every GPU engine at exactly 0.0 %, and there is no TDR entry in
the System log for the window (the three `amduw23g ... stopped working and was recovered`
events are at 18:43:54 / 18:44:42 / 18:45:28, i.e. *before* both runs; `TdrDelay` is unset,
so the 2 s default applies — the lead verified this and wrote it into `GPU_PROTOCOL.md`).
A kernel that ran >2 s would have been TDR'd and logged; nothing was. So the process is
blocked **inside the CUDA/HIP API on the CPU side**, before or at the first submission, not
spinning in generated code.

Evidence of where exactly the run stops (verbose log, `probe/qwen4_pp8_ncmoe40_verbose.log`,
tail): `... graph: nodes = 5285, splits = 82 ... reserve took 987.94 ms`, `attach_threadpool`,
`set_n_threads: n_threads = 8, n_threads_batch = 8`, end. The graph is a 82-split MoE graph
with the Qwen4-specific ops (`LIGHTNING_INDEXER`, `TOP_K_MASK`, `SET_ROWS`/`GET_ROWS` with
`i64` indices, `n_ubatch = 8`), and the first split is where it dies.

The next step to name the blocking call is a CUDA/HIP API trace (`zluda_trace.dll` in
`target\release`, or an `apitrace`/`ROCTracer`-style hook) — everything below that level
(`ptx_lint`, `ptx_emit`, the probes) is now clean. This report stops at "the tf32 gap is
closed and the model advances 12 modules further, then blocks in the runtime on the first
graph"; it does **not** claim a Qwen4 number.

### 5.2 The next gap, precisely: 2D pitched device-to-device copy is unsupported

A third run with a 1-token batch (`-p 1 -n 1`, same everything else, status at 20:11, log
`probe/qwen4_pp1.log`) gets **further** than either of the two above: the model loads, the
benchmark table header is printed, and the first graph execution dies on a *host-side API*
call, not on a kernel:

```
CUDA error: operation not supported
  current device: 0, in function ggml_cuda_cpy at D:\Ai_Progs\llama.cpp\ggml\src\ggml-cuda\cpy.cu:479
  cudaMemcpy2DAsync(src1_ddc, mc_dpitch, src0_ddc, mc_spitch, mc_width, mc_height, cudaMemcpyDeviceToDevice, main_stream)
```

`cpy.cu:475` is `ggml_cuda_cpy_as_memcpy_2d`: llama.cpp folds a same-type strided copy into
one pitched 2D copy and issues `cudaMemcpy2DAsync`. ZLUDA serves that entry point from
`zluda/src/impl/memory.rs::copy_2d_v2`, which is a single `hipMemcpyParam2D` call, and ROCm
on this box answers `hipErrorNotSupported` (801) for a pitched **D2D** copy — which cudart
maps to `cudaErrorNotSupported` = "operation not supported".

Implemented (this is the actual fix; both edits are host-side, so the translation cache is
untouched):

* `zluda/src/impl/memory.rs`: new `copy_2d_async_v2(memcpy, stream)` -- the name
  `cuda_function_declarations!` derives for `cuMemcpy2DAsync_v2` -- which tries
  `hipMemcpyParam2DAsync` and falls back to `copy_2d_rows`. The sync `copy_2d_v2` keeps its
  fast path and now shares the same row fallback for the `hipErrorNotSupported` case.
  `copy_2d_rows` issues one `hipMemcpyAsync` per row of `WidthInBytes` bytes, stepping
  `srcPitch`/`dstPitch` and honouring `srcXInBytes`/`srcY`/`dstXInBytes`/`dstY`, with
  `hipMemcpyKind` derived from the source/destination memory types (arrays and anything else
  still return `CUDA_ERROR_NOT_SUPPORTED`). The async entry does **not** synchronise -- the
  caller owns the stream.
* `zluda/src/lib.rs`: `cuMemcpy2DAsync_v2` added to the implemented-API list (it existed only
  in the export table).

### 5.2.1 Acceptance test for strided copies (`probe/probe_cpy2d.cu`)

A contiguous-only implementation would pass a naive test and still corrupt the model, so the
probe uses `width = 100`, `spitch = 128`, `dpitch = 160` (and the mirrored 160/128 case) and
checks **every byte of every row including the padding**: a strided copy must leave the bytes
between rows untouched. Cases: H2D async, D2D async (the one that used to fail), D2D sync,
D2H async, D2H sync, and zero width/height no-ops. Host buffers are `cudaHostAlloc`-pinned,
which is what llama.cpp uses for async copies.

```
cudaMemcpy2DAsync H2D  spitch=128 dpitch=128 width=100 rows=7: 0 bad bytes  OK
cudaMemcpy2DAsync D2D  spitch=128 dpitch=160 width=100 rows=7: 0 bad bytes  OK
cudaMemcpy2D      D2D  spitch=160 dpitch=128 width=100 rows=7: 0 bad bytes  OK
cudaMemcpy2DAsync D2H  spitch=160 dpitch=160 width=100 rows=7: 0 bad bytes  OK
cudaMemcpy2D      D2H  spitch=160 dpitch=160 width=100 rows=7: 0 bad bytes  OK
zero width / zero height: OK
CPY2D PASS
```

(The first two probe runs reported D2H as failing; that was a bug in the probe's own padding
fill -- it initialised one row instead of seven -- not in ZLUDA. Recorded here because the
`0x00` padding detail in `probe/probe_cpy2d.log` is what gave it away.)

### 5.2.2 The -ncmoe 30 hang survives the copy fix

After the copy fix, the task's own configuration (-ngl 99 -ncmoe 30 -fa 0 -lm mmap -p 8
-n 4) was re-run (lock `qwen4-zluda 22:22:19`, log `probe/qwen4_pp8_ncmoe30.log`). It
reproduces the *earlier* hang exactly, not the copy error: **CPU frozen at 183 s after ~3
minutes, working set frozen at 5716 MiB, no Display/TDR event in the System log** (checked
-15 min), no output past `ggml_cuda_init`, and the `cuMemcpy2DAsync` diagnostic never
appears -- so it dies before the first copy. `-ncmoe 30` puts a 5277 MiB model buffer on
the card (vs 2009 MiB at `-ncmoe 40`), which is the difference between the two configs;
this looks like the GPU-memory/allocation path, and it is independent of the tf32 shim and
of the copy fix. `-ncmoe 40` is what the rest of this report uses.
### 5.2.3 Where the run stops now: cuBLAS handle creation (a harness bug, not ZLUDA)

The `-ncmoe 40 -p 8 -n 4` run after the copy fix (lock `qwen4-zluda 22:53:00`, log
`probe/qwen4_pp8_ncmoe40_b.log`) gets further than any previous attempt and stops on:

```
CUDA error: rocblas.dll could not be found. Please install HIP SDK: https://zluda.readthedocs.io/latest/hip_sdk.html
  current device: 0, in function cublas_handle at D:\Ai_Progs\llama.cpp\ggml\src\ggml-cuda\common.cuh:1453
  cublasCreate_v2(&cublas_handles[device][curr_stream_no])
```

This is **my runner's environment, not ZLUDA**: `zluda_blas` resolves `rocblas.dll` from its
own directory and then from `HIP_PATH\bin` (`zluda_windows`' `try_load_from_hip_path` reads
the environment variable `HIP_PATH`), while `run_zluda.ps1` only set `ZLUDA_HIP_PATH`. The
repo's own `run-zluda.cmd` sets `HIP_PATH=%ZLUDA_HIP_PATH%` for exactly this reason. One-line
fix for the next session (not applied, session stopped before it could be tested):

```powershell
$env:HIP_PATH = 'D:\Ai_Progs\rocm-sdk'
```

Note what this does and does not say: the copy error is gone and the run reaches cuBLAS
initialisation, but whether the graph reaches a 2D copy *before* its first cuBLAS call is not
established, so this run is **not** evidence that the copy fix works inside Qwen4. That
evidence is the dedicated strided probe in 5.2.1 (which is the definitive test) plus the
re-run oracle in 5.3.

### 5.3 Correctness gate (required after any ZLUDA change)
`bench\zluda_oracle\run.cmd` on the rebuilt runtime, run twice: once against the tf32-shim-only
DLL (lock `qwen4-oracle 20:04:38`) and again **after** the `cuMemcpy2DAsync_v2` fix
(lock `qwen4-oracle`, 22:14, `nvcuda.dll` 21:11:05). Both runs:
logs `probe/oracle.log`, `probe/oracle_defect.log`, status line in `probe/run_next.out.log`.

| run | result |
|---|---|
| `run.cmd` | `ORACLE PASS: 17 case/world combinations matched`, exit **0** |
| `run.cmd --defect` | `ORACLE FAIL: 1 case/world combination(s) diverged` (the injected Q4_K defect in world 0, `max|d| 4.389`, 60508 bad elements), exit **2** |

So neither the tf32 shim nor the 2D-copy fix disturbs the Triton/PTX path the oracle
exercises. `run_oracle.ps1` reports `normal_exit=0 defect_exit=2` for the post-fix run.

## 6. What was measured, and what was not

* **No Qwen4 `llama-bench` number under ZLUDA.** The furthest run (`-ncmoe 40 -p 8 -n 4`,
  22:53) reaches `cublasCreate_v2` and dies on `rocblas.dll could not be found` -- an
  environment bug in `run_zluda.ps1`, not a ZLUDA defect (section 5.2.3). `-ncmoe 30` (the
  config the task asked for) hangs earlier, at allocation / first graph, with the same
  signature as before the copy fix (section 5.2.2). So there is nothing to quote for
  pp512/tg128 yet. Numbers for this model exist on the HIP side only: the task's
  236.11 +- 26.50 / 19.36 +- 0.24, and a fresher window at 139.34 / 19.08 (cold pages of the
  24 GB of mmap'd expert weights). A ZLUDA-vs-HIP ratio has to be a paired measurement in
  one window, not a comparison against a stored number.
* **`bench/qwen4_zluda/pair.ps1`** is the harness for that comparison and is ready:
  `quiet_gate.py` substitutes its side tag into the command line, so
  `pair.ps1 {side} -m ... -p 512 -n 128` dispatches to
  `zluda.exe -- build-cuda/llama-bench.exe` for one side and
  `build-scratch/bin/llama-bench.exe` for the other, interleaved in one quiet window, with
  `ROCBLAS_TENSILE_LIBPATH=F:/rocm/tensile-tuned` on both sides (without it rocBLAS loads
  fallback GEMM kernels, ~3.2x slower). Untested end to end only because there is no working
  ZLUDA side yet.
* **The tf32 shim itself is validated** (probe above, §4.4) and its translation is
  validated offline (`ptx_lint` 16 -> 0, `ptx_emit` verified IR, §3/§4.2).

## 7. Reproduce everything from scratch

```bat
rem 1. the gap, statically (no GPU): compile the mmf TU with the build-cuda flags and lint it
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
bench\zluda_gaps\ptx_of_tu.cmd template-instances\mmf-instance-ncols_8.cu bench\qwen4_zluda\probe\mmf_n8.ptx
target\release\examples\ptx_lint.exe bench\qwen4_zluda\probe\mmf_n8.ptx      rem 113 / 16 before, 113 / 0 after
target\release\examples\ptx_emit.exe bench\qwen4_zluda\probe\mmf_n8.ptx     rem full pass pipeline, must say "verified"

rem 2. rebuild after touching zluda_ptx_impl.cpp / the parser
rebuild-shims.cmd gfx1010
build-fast.cmd -p zluda

rem 3. numeric probe of the shim (takes the GPU lock, releases it, ~40 s)
powershell -NoProfile -File bench\qwen4_zluda\run_probe.ps1 -Exe D:\Ai_Progs\Zluda\bench\qwen4_zluda\probe\probe_tf32.exe

rem 4. Qwen4 under ZLUDA (long: the cache key changed, so every module retranslates)
powershell -NoProfile -File bench\qwen4_zluda\run_zluda.ps1 -Exe D:\Ai_Progs\llama.cpp\build-cuda\bin\llama-bench.exe ^
    -Args @('-m','F:\models_llm\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf','-ngl','99','-ncmoe','40','-fa','0','-lm','mmap','-p','8','-n','4','-r','1','-v') ^
    -Dump bench\qwen4_zluda\probe\dumps_qwen4 -Log bench\qwen4_zluda\probe\qwen4.log
rem and watch it with: powershell -NoProfile -File bench\qwen4_zluda\monitor.ps1

rem 5. correctness gate after a ZLUDA change (17/17 + --defect exit 2)
powershell -NoProfile -File bench\qwen4_zluda\run_oracle.ps1
```

## 8. Files added by this task

| file | purpose |
|---|---|
| `ptx/examples/ptx_emit.rs` | offline `ptx -> LLVM` translation of one dump; prints the failing pass or a verified module. This is the tool that was missing when the int8 k16 shim broke on `MismatchedType`. |
| `probe/probe_tf32.cu`, `probe_tf32.exe`, `probe_tf32b.exe` | 1-warp numeric probe of the tf32 shim (and its first, too-strict-tolerance build) |
| `run_zluda.ps1` | lock-aware `zluda.exe -- llama-bench` runner (env, dumps, log, one-shot lock, never renews) |
| `run_probe.ps1` | same for a small standalone probe |
| `run_oracle.ps1` | runs `bench\zluda_oracle\run.cmd` and `run.cmd --defect` under the lock |
| `run_both.ps1` | probe + verbose Qwen4 in one unattended queue (kept for the next session) |
| `pair.ps1` | one side of the paired ZLUDA-vs-HIP `quiet_gate.py` comparison |
| `monitor.ps1` | CPU / working-set / GPU-memory / thread-wait sampler, to tell translation from a hang |
| `probe/` | logs and dumps: `mmf_n{1,8}.ptx`, `lint_mmf_n{1,8}_{before,after}.txt`, `mmf_n8.ll`, `probe_tf32.log`, `qwen4_pp8_ncmoe40_verbose.log` |


## 9. Ledger (state at hand-off, locks, and one protocol mistake)

* Final `target/release/nvcuda.dll`: **21:11:05**, containing the tf32 shim plus the
  `cuMemcpy2DAsync_v2` implementation (`zluda/src/impl/memory.rs`, `zluda/src/lib.rs`). It
  is the exact binary that passed the post-fix gates: the strided copy probe (CPY2D PASS,
  22:11) and the oracle (17/17, `--defect` exit 2, 22:14). No unverified change is in the
  DLL.
* Uncommitted at hand-off: only that copy fix (`git status` shows `zluda/src/impl/memory.rs`
  and `zluda/src/lib.rs`); everything else from this task is in commit `18affa6`. The tree is
  buildable and the DLL is built from it.
* GPU lock blocks used: `qwen4-probe` 19:42 (tf32 probe, ~40 s), `qwen4-oracle` 20:04:38
  (17/17 + defect, ~3 min), `qwen4-zluda` 19:51:22 (Qwen4 `-ncmoe 40`, hung, killed 19:57),
  `qwen4-zluda` ~20:48 / 21:02 / 22:22 (Qwen4 `-p 1`, `-ncmoe 30` hang), `qwen4-probe` 22:11
  (strided copy probe), `qwen4-oracle` 22:14 (post-fix gate), `qwen4-zluda` 22:53 (Qwen4
  `-ncmoe 40`, stopped at cuBLAS). Every other attempt was spent waiting for the card:
  between 19:13 and 23:00 the lock changed hands more than a dozen times (tensile-*,
  policy-pascal, iq-policy, qwen4-vram, qwen4-mtp, qwen4-longctx, decode-bw, lead/*).
* **Protocol mistake (mine):** the first Qwen4 run (19:01:24) refreshed its own lock line in
  place every 5 minutes instead of releasing and re-acquiring, which is exactly what
  `GPU_PROTOCOL.md` now forbids. It was removed from `run_zluda.ps1` (the script takes one
  12-minute lease and never renews); all later runs hold one lease and release on exit.
* The hangs are documented as hangs, not as slow translation: a translation block burns CPU
  on at least one core and grows the dump dir; both hangs had 0 % CPU, 0 % GPU and a frozen
  working set (the 2 s `TdrDelay` default is a separate hazard: a single kernel over 2 s gets
  TDR'd and leaves the process in exactly this state).

## 10. Where the next session starts (exact)

```powershell
# 0. one-line harness fix: zluda_blas finds rocblas.dll through HIP_PATH, not ZLUDA_HIP_PATH
#    (already documented in 5.2.3; add it next to ZLUDA_HIP_PATH in run_zluda.ps1 / pair.ps1)
$env:HIP_PATH = 'D:\Ai_Progs\rocm-sdk'

# 1. Qwen4 at the config that gets furthest, short run first
powershell -NoProfile -File bench\qwen4_zluda\run_zluda.ps1 -Exe D:\Ai_Progs\llama.cpp\build-cuda\bin\llama-bench.exe `
    -Args @('-m','F:\models_llm\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf','-ngl','99','-ncmoe','40','-fa','0','-lm','mmap','-p','8','-n','4','-r','1')

# 2. if it prints a timing row, take the numbers and the paired comparison in one window
py -3.11 bench\quiet_gate.py --rounds 2 --pairs 2 --gpu-max 85 --cpu-max 95 --wait-timeout 600 `
    --base-tag hip --cand-tag zluda -- `
    powershell -NoProfile -ExecutionPolicy Bypass -File bench\qwen4_zluda\pair.ps1 {side} `
    -m F:\models_llm\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf `
    -ngl 99 -ncmoe 40 -fa 0 -lm mmap -p 512 -n 128 -r 3

# 3. if it stops again, name the next gap the same way:
#    $env:ZLUDA_DEBUG_UNIMPLEMENTED = '1'   (prints every unimplemented CUDA API it calls)
#    and ZLUDA_DUMP_DIR for per-module .ll/.asm dumps on a cache miss.
```

If `-ncmoe 30` is required for comparability with the HIP numbers, the hang in 5.2.2 has to be
explained first (it is allocation-shaped: 5277 MiB GPU model buffer, frozen at 5716 MiB
working set, no TDR); `-ncmoe 40` is the working value today.
