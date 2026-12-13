?# origin/main vs RDNA1_Doman: what to take, what to drop

Date: 2026-12-13. GPU: RX 5700 XT (gfx1010, RDNA1, wave32, 8 GiB).
`RDNA1_Doman` @ `29d6bb44` (203 commits ahead of the merge base) vs `origin/main` @ `3ea24ba5`
(12 "RDNA1 snapshot" commits, same author, 07.12–13.12, 128 files, +75875/−25127).
Merge base `9c8f194`. **19 files are touched by both sides.**

Trees: `D:\Ai_Progs\Zluda` (ours, no tracked file was touched), `D:\Ai_Progs\zluda-main`
(worktree of `origin/main`), scripts and logs in `bench\zluda_main_diff\`.

## 0. TL;DR

1. **Both builds run Qwen 0.5B Q4_K_M on ZLUDA and complete the benchmark.** No API or
   instruction gap stops either side.
2. **Numbers are equal within noise.** pp128 ≈ 4.42–4.47 k t/s with graphs, 4.88–4.89 k
   without; tg ≈ 293–304 t/s. No 0.5B workload distinguishes the two trees.
3. **Their graph path is the better engineering and the only one that can replay a graph
   containing library kernels — but on this model it is worth 0 %**, because graphs are
   *on by default* in llama.cpp and our vendor `hipGraphLaunch` path is just as fast here.
4. **The tf32 MMA implementations are mutually exclusive** (different AST representation →
   different shim symbol). Ours reuses the tested generic fallback in 12 lines and is 4
   orders of magnitude more accurate; theirs adds `ScalarType::Tf32` plus 60 lines of
   `ds_bpermute` gather that truncates the mantissa. **Keep ours; drop theirs.**
5. **Worth cherry-picking:** `e01a057f` (cc 8.6, 2 files), `3ea24ba5` (compressed fatbin
   recovery), and the graph chain `c86045ce` + `07305092` + `b9551e13`.
6. **Their snapshot does not build as-is**: the `compiler` crate fails
   (`missing field isa_version`) and `zluda_blas` has a dangling `mod stubs;`. Two
   one-line/one-file repairs were needed to get a runnable build (section 1.3).

## 1. Environment and exact commands

### 1.1 Worktree and LFS

```powershell
cd D:\Ai_Progs\Zluda
$env:GIT_LFS_SKIP_SMUDGE = '1'
git worktree add D:\Ai_Progs\zluda-main origin/main          # detached at 3ea24ba5
cd D:\Ai_Progs\zluda-main
git lfs pull                                                 # 4 files incl. ptx/lib/*.bc
```

`git lfs pull` **worked** (not slow): `zluda_ptx_impl.bc` 88620 B, `_constrained.bc`
87820 B, `ockl.bc` 266372 B, `nvcudart_hybrid64.dll` 1066704 B — byte sizes match the
pointer sizes, so the blobs are real, not stubs. `git fetch upstream` and the
`ext/llvm-project` submodule fetch still fail (known, ignored).

### 1.2 Submodules (the one real build obstacle)

Both branches pin the **same** submodule commits (`ext/llvm-project ca1f2d04…`,
`ext/HiGHS 364c83a5…`), and our tree already has them populated. cmake only *reads* them,
so the worktree was pointed at our copies with junctions:

```powershell
New-Item -ItemType Junction -Path D:\Ai_Progs\zluda-main\ext\llvm-project -Target D:\Ai_Progs\Zluda\ext\llvm-project
New-Item -ItemType Junction -Path D:\Ai_Progs\zluda-main\ext\HiGHS         -Target D:\Ai_Progs\Zluda\ext\HiGHS
```

Without them the build dies in `llvm_zluda`'s build script
(`source directory .../ext/llvm-project/llvm does not exist`) and in `highs-sys`.

### 1.3 Build (and the two repairs main needs)

```powershell
cd D:\Ai_Progs\zluda-main
cmd /c "build-env.cmd cargo build --release"                 # FAILS, see below
```

Two failures that are **defects of their own snapshot**, not of the environment:

| failure | cause | repair used |
|---|---|---|
| `error[E0063]: missing field isa_version in initializer of Attributes` in crate `compiler` (bin `zoc`) | their `compiler` crate is stale relative to `cuda_types` | built the 12 runtime packages instead (the same set as our `build-fast.cmd`) |
| `error[E0583]: file not found for module stubs` in `zluda_blas` | `mod stubs;` refers to `zluda_blas/src/stubs.rs`, which exists in **neither** tree (our branch deleted that line, theirs did not) | deleted the `mod stubs;` line |

```powershell
cmd /c "build-env.cmd cargo build --release -p zluda -p ptxas -p zluda_blas -p zluda_blaslt `
  -p zluda_dnn -p zluda_dnn8 -p zluda_dnn9 -p zluda_fft -p zluda_sparse -p zluda_redirect `
  -p zluda_inject -p cuda_check"                             # exit 0, 1m01s incremental
```

The LLVM part (AMDGPU-only, Release, Ninja, 16 threads) took ~25 min from scratch;
`llvm_zluda` alone is ~2500 objects. `cargo build --release` without `-p` is **not**
reproducible on their tree until the `compiler`/`zoc` breakage is fixed.

### 1.4 Runtime staging (identical treatment for both sides)

Both builds' `target\release` were copied to `runtimes\ours` / `runtime\main`, and each
stage got its own versioned aliases from their `tools\deploy_shims.ps1`:

```powershell
powershell -ExecutionPolicy Bypass -File D:\Ai_Progs\zluda-main\tools\deploy_shims.ps1 -ReleaseDir <stage>
```

This matters: our own `target\release\cublas64_13.dll` was **content-stale** versus the
`cublas.dll` next to it (SHA-256 of the two files differs), so measuring straight out of
our tree would have run an older cuBLAS shim than the one we build.

A stage must also contain the auxiliary shims `zluda_trace*.dll`, `nvapi64.dll` and the
prebuilt `nvcudart_hybrid64.dll` (from `zluda/bin`): without the trace/nvapi set `zluda.exe`
dies with `0xC0000135` (STATUS_DLL_NOT_FOUND) before loading the model. Main's first stage
was missing them because my `-p` set omitted those packages; adding them fixed startup and
changed nothing else (tracing is off).

### 1.5 Benchmark command

Same binary, same model, same env for both builds (`GGML_CUDA_DISABLE_GRAPHS=1` only for
the "off" rows):

```powershell
$env:ZLUDA_HIP_PATH = 'D:\Ai_Progs\rocm-sdk'
$env:HIP_PATH       = 'D:\Ai_Progs\rocm-sdk'
$env:ZLUDA_CC       = '8.6'
$env:HIP_VISIBLE_DEVICES = '0'
$env:ROCBLAS_TENSILE_LIBPATH = 'F:\rocm\tensile-tuned'
$env:PATH = "<stage>;D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\llama.cpp\build-cuda\bin;$env:PATH"

& <stage>\zluda.exe -- D:\Ai_Progs\llama.cpp\build-cuda\bin\llama-bench.exe `
    -m F:\llm_model\qwen25_05b_instruct_q4km\qwen2.5-0.5b-instruct-q4_k_m.gguf `
    -ngl 99 -fa 0 -p 128 -n 64 -r 3 -o json
```

Model: `qwen2.5-0.5b-instruct-q4_k_m.gguf`, 491 400 032 B, `qwen2 1B Q4_K - Medium`,
630.17 M params, 462.96 MiB buffers. The `qwen25_05b_q4km`, `q4_0`, `q8`, `iq*`
directories on `F:` are **layered shards** (`shard/manifest.json` + 24 per-layer GGUFs),
not single files, and `llama-bench` cannot load them; the file above is the only
loadable Qwen 0.5B GGUF on the machine.

Harness: `bench\zluda_main_diff\run_bench.ps1` — atomic `CreateNew` lock, 12-minute lease,
exit code from `System.Diagnostics.Process.ExitCode`, lock released in `finally`.

## 2. Results: 2×2 graph matrix

All values are `-r 3` (mean of 3 repetitions), single run each; run-to-run spread measured
on repeats is ±1.5 % for pp and ±3.5 % for tg.

| build | graphs | pp128 t/s | tg64 t/s | pp512 t/s | tg512 t/s |
|---|---|---:|---:|---:|---:|
| ours (`RDNA1_Doman`) | on  | **4466.3** | **296.2** | **7360.7** | **302.7** |
| ours (`RDNA1_Doman`) | off | **4887.8** | **293.1** | **7652.2** | **288.5** |
| main (`origin/main`) | on  | **4423.6** | **304.2** | **7244.2** | **303.0** |
| main (`origin/main`) | off | **4878.5** | **298.7** | **7629.3** | **290.2** |

Both loaded the model (`AMD Radeon RX 5700 XT [ZLUDA]`, compute capability 8.6,
`VMM: no` on **both** sides), both exited 0 on every run.

What the matrix says:

* **Graphs on vs off is the same effect on both builds.** At p512, graphs are worth
  **+4.5 % tg** (302.7/303.0 vs 288.5/290.2) and cost **−4 % pp** (7361/7244 vs 7652/7629)
  on *both*. At p128 the tg delta is inside the noise and pp loses ~9 % on both.
* **The two builds are indistinguishable.** With graphs on: 4466 vs 4424 pp (1 %), 296.2
  vs 304.2 tg (2.7 %, inside the ±3.5 % spread). With graphs off: 4888 vs 4879 pp,
  293.1 vs 298.7 tg. **There is no 0.5B measurement in which one build wins by more than
  the noise.**
* Our build's graph path is not broken — it is llama.cpp's default, it engages, and it
  delivers the same +4.5 % tg at p512 that theirs does.

## 3. Graphs: whose path, and what it is actually worth

### 3.1 What they built

Three commits, one design:

* **`c86045ce`** — *capture fix + fast replay*. `zluda/src/impl/graph.rs` grows by 847
  lines. They record every launch/memcpy/memset at the CUDA API level (kernel args are
  copied out at capture time, in both the `kernelParams` array and the packed
  `CU_LAUNCH_PARAM_BUFFER_POINTER` conventions) and **replay by re-issuing ordinary HIP
  launches**, because on this runtime `hipGraphLaunch` costs "tens of microseconds per
  node" and `hipGraphKernelNodeGetParams` is beta and crashes with `0xC0000005` when its
  `kernelParams` are re-launched. Capture-time bookkeeping in `stream.rs`
  (`ACTIVE_CAPTURES`, capture-event set) stops `cuMemAlloc`'s zero-fill and stray event
  waits from corrupting a HIP capture.
* **`07305092`** — *library-kernel slack + cached replay entry points*. The node-count
  guard becomes: vendor `kernels >= recorded kernels` (library calls may add split-K /
  epilogue nodes ZLUDA cannot see), while memcpy/memset counts must match exactly;
  otherwise fall back to `hipGraphLaunch`. `GetProcAddress` for the replay export is
  cached per shim.
* **`b9551e13`** — *rocBLAS graph hooks*: `zluda_blas/src/graph_hook.rs` (766 lines) and
  `zluda_blaslt/src/graph_hook.rs` (188 lines) record the scalar arguments of
  `gemm_ex`, `gemm_batched_ex`, `gemm_strided_batched_ex`, `hgemm`, `sgemm`,
  `sgemm_strided_batched`, `gemv_m1` as opaque payloads through
  `nvcuda.dll!zluda_graph_record_library`, and replay them by calling back into the shim
  (`zluda_blas_graph_replay`). Coverage is what makes the node counts line up: a missing
  entry point means "vendor graph has more kernels than the plan" and the whole graph
  drops to `hipGraphLaunch`.

### 3.2 What we have

`zluda/src/impl/graph.rs` is **unchanged from the merge base** — `cuGraphLaunch` is
`hipGraphLaunch`, capture is plain `hipStreamBeginCapture`/`EndCapture`. Our side's
capture work is in `stream.rs`: we fixed the inverted v1 entry-point mapping
(`cuStreamGetCaptureInfo_v2` must be `hipStreamGetCaptureInfo`, not `hipStreamIsCapturing`)
and added `cuStreamUpdateCaptureDependencies`, plus `memory.rs` skipping the `cuMemAlloc`
zero-fill while capturing. That is a correctness fix, not a replay engine.

### 3.3 Evidence that their path engages — and costs nothing here

`ZLUDA_GRAPH_STATS=1 ZLUDA_GRAPH_DEBUG=1` on main, one p128+n8 run:

```
[graph] captured 642 commands (kernel 524, library 118, memcpy 0, memset 0)
[graph] launch replay commands=642
[graph] captured 529 commands (kernel 434, library 95, ...)
[graph] captured 276 commands (kernel 263, library 0, memcpy 13, memset 0)
```

18 graphs captured, **18 replayed by their executor, 0 `vendor hipGraphLaunch`, 0
fallbacks**. So yes: **their hooks do cover rocBLAS (hipBLAS) calls inside the graph** —
118 library payloads in the prefill graph alone, replayed through `zluda_blas_graph_replay`.

But the wall-clock result (section 2) is that the replay buys **nothing measurable** on
Qwen 0.5B: with graphs on, main is +2.7 % tg at p128 and −0.1 % at p512 versus ours, i.e.
inside noise. The reason is visible in the design: their replay re-issues the *same* HIP
launches eager mode would issue, so it can only win back the CUDA-API/`hipGraphLaunch`
overhead — and on a 24-layer 0.5B model at batch 128–512 that overhead is a few percent,
which is exactly the graph on/off delta both builds show.

### 3.4 Verdict on graphs

**Theirs is better, take it** — not for speed on this workload, but because it is the only
implementation that (a) can replay a captured graph instead of falling back, (b) knows how
to replay library kernels, and (c) survives captures that contain allocations, event waits
and mixed API traffic. Ours is not a competing implementation; it is the absence of one.
Expect no benchmark win on Qwen 0.5B, and re-measure on a graph-heavy workload
(torch training step / many-node decode) where their own notes claim multi-×.

Caveat to carry into the merge: the replay engine is 850 + 766 + 188 lines of new unsafe
code keyed on a vendor API's quirks. It has an escape hatch (`ZLUDA_GRAPH_HIP_REPLAY=1`)
and a strict mode (`ZLUDA_GRAPH_STRICT=1`) — keep both, and keep the node-count guard
enabled, since a wrong plan silently skips kernels.

## 4. The rest of the overlap

**tf32 MMA (`286787f5` vs our `18affa67`).** Same instruction
(`mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32`), two representations:

| | ours | theirs |
|---|---|---|
| AST | new `MmaShape::M16n8k8` variant; operands stay `ScalarType::F32` | new `ScalarType::Tf32`; no shape variant |
| symbol | `mma_sync_aligned_m16n8k8_row_col_f32_f32_f32_f32` | `mma_sync_aligned_m16n8k8_row_col_f32_tf32_tf32_f32` |
| shim | 12 lines: `fallback_mma_sync_aligned<float, float>` + `dot_product<float,float>` | 60 lines: per-quad `ds_bpermute` gather, fma accumulate |
| rounding | full fp32 fma, no truncation | masks the mantissa (`& 0xFFFFE000`) before multiplying |
| validation | warp probe 128/128 within `8·eps32·Σ|a·b|`, worst 7e-8…2e-7 vs ~1e-3 for hardware tf32 | `bench\tf32_mma_test.py`, no numeric accuracy figure recorded |

They are **incompatible**: the emitted function name differs (`f32` vs `tf32`), so a parser
that accepts both rules produces a symbol the other shim does not define. Pick one.
I would keep ours: it reuses the shim path that every f16/bf16 mma already exercises,
is a quarter of the code, and its only "deviation" is being *more* accurate than hardware
tf32 (ggml converts operands with `cvt.rna.tf32.f32` before the mma anyway, so the two
agree on real input). If the project decides hardware bit-parity matters more, take
theirs instead — but then delete `MmaShape::M16n8k8` and the `f32_f32` shim entry.

**Compressed fatbin (`3ea24ba5`).** Their `dark_api/src/fatbin.rs` adds LZ4 payload
recovery *for the mapped-module case*: when the fatbin is a mapped image, the "compressed"
stream there is no longer the on-disk one, so the old `get_or_decompress_content` path
yields garbage; they reload the payload from the image and re-decompress. Our tree has
the base version only. Nothing on our side touches `dark_api`, so this is a free
cherry-pick (it is not in the 19).

**`memory.rs`.** Ours: `cuMemcpy2D`/`cuMemcpy2DAsync` row-by-row fallback for the pitched
D2D case ROCm rejects with `hipErrorNotSupported` — the fix without which llama.cpp's
`ggml_cuda_cpy` fast path hits `CUDA_CHECK` and aborts. Theirs: VMM
(`cuMemCreate`/`cuMemAddressReserve`/`cuMemMap`/`cuMemSetAccess`/`cuMemUnmap`,
`cuMemGetAllocationPropertiesFromHandle`) plus graph hooks (`record_memset`,
`record_memcpy`, zero-fill skipped while capturing). **Both are needed and they do not
overlap textually** — merge both.

**`module.rs`.** Both sides independently added the same cache-key fix
(`compiler_inputs` hash over shim blobs + `wave64` flag) and the same `errlog()` helper —
duplicate work, take either. Theirs additionally carries per-kernel `arg_info` recovered
from the PTX AST and a `Function::name`, which the graph recorder needs to snapshot
launch arguments. Ours additionally prints the missing kernel's name when
`hipModuleGetFunction` fails. Merge: take theirs, keep our `eprintln!`.

**`stream.rs`.** Both fixed the inverted capture-info mapping; theirs adds the capture
tracking and graph hooks; ours has `cuStreamUpdateCaptureDependencies`, which theirs
lacks. Merge: take theirs, re-add our 8-line function.

**`zluda/src/lib.rs`.** Ours exports `cuMemcpy2DAsync_v2`; theirs exports the VMM family.
`errlog()` is duplicated. Union.

**GEMV M=1.** `gemv_m1.hip` and the prebuilt `gemv_m1_gfx1010.hsaco` are **byte-identical
on both sides** — the same work committed twice. `gemv.rs` differs by 16 lines: theirs
parses `ZLUDA_GEMV_TRACE` so that `"0"`/`"false"` mean off, ours treats any value as on.
Theirs is the better of the two. `impl.rs` differs in substance: ours adds the
`try_gemv_m1` intercept (both `mv` and `addmm` layouts), theirs adds the seven
graph-hook call sites. Both must stay: the intercept must also call
`graph_hook::record_gemv_m1` once merged.

## 5. Per-file verdict — all 19 shared files

| # | file | verdict | why |
|---:|---|---|---|
| 1 | `.gitignore` | **ours** | ours has 151 generated-artifact rules, theirs 7; ours is the superset |
| 2 | `llvm_zluda/src/compile.rs` | **ours** | ours adds `ldmatrix.m8n8.x1` / `.x1.trans` IR shims (+39); theirs only re-adds `baked_inputs()`, which our A1 commit already has |
| 3 | `ptx/lib/zluda_ptx_impl.bc` | **regenerate** | binary; must be rebuilt from the merged `.cpp` (see §5.1) |
| 4 | `ptx/lib/zluda_ptx_impl.cpp` | **ours** | ours is a superset: tf32 + `m16n8k16` f16-accumulator + `m16n8k16 s8` + `movmatrix`; theirs only tf32 |
| 5 | `ptx/lib/zluda_ptx_impl_constrained.bc` | **regenerate** | same as #3 |
| 6 | `ptx/src/pass/llvm/emit.rs` | **theirs** | theirs adds packed `setp` (f16x2/bf16x2/…) and runtime-size `cp.async` with zero-fill (+175); ours changes one line (`Tf32`→`i32`) that only exists because of our tf32 path |
| 7 | `ptx/src/pass/replace_instructions_with_functions.rs` | **incompatible — decide** | ours maps the shape through `MmaShape::M16n8k8`; theirs branches on `ab_type_scalar == Tf32`. Coupled to #8/#9 |
| 8 | `ptx_parser/src/ast.rs` | **incompatible — decide** | ours: `MmaShape::M16n8k8`; theirs: `ScalarType::Tf32`. Coupled to #7/#9 |
| 9 | `ptx_parser/src/lib.rs` | **incompatible — decide** | two grammar rules for the same instruction; only one may survive (recommendation: ours, see §4) |
| 10 | `zluda/src/impl/driver.rs` | **either** | both add the same `ZLUDA_ERRLOG` graph/capture resolution trace (`cuGetProcAddress` → not found/ok) |
| 11 | `zluda/src/impl/memory.rs` | **both — merge** | ours: 2D-copy row fallback (required by llama.cpp); theirs: VMM + `record_memset`/`record_memcpy` + capture-safe zero-fill. Disjoint hunks |
| 12 | `zluda/src/impl/module.rs` | **theirs + our diagnostic** | theirs has `arg_info`/`Function::name` (graph recorder needs them) and the same cache-key change; ours has the missing-kernel `eprintln!` |
| 13 | `zluda/src/impl/stream.rs` | **theirs + our `update_capture_dependencies`** | theirs has capture tracking + graph hooks; ours has the v1 mapping fix (theirs fixed it too) and `cuStreamUpdateCaptureDependencies` (theirs lacks it) |
| 14 | `zluda/src/lib.rs` | **both — merge** | union of exports: our `cuMemcpy2DAsync_v2` + their VMM family; `errlog()` duplicated |
| 15 | `zluda_blas/hsaco/gemv_m1.hip` | **identical** | same blob on both sides |
| 16 | `zluda_blas/hsaco/gemv_m1_gfx1010.hsaco` | **identical** | same blob on both sides |
| 17 | `zluda_blas/src/gemv.rs` | **theirs** | 16-line delta: `ZLUDA_GEMV_TRACE=0`/`false` must mean off |
| 18 | `zluda_blas/src/impl.rs` | **both — merge** | ours: `try_gemv_m1`; theirs: 7 `graph_hook::record_*` call sites. The intercept must gain `record_gemv_m1` |
| 19 | `zluda_blas/src/lib.rs` | **both — merge** | ours: `mod gemv;` + `rocblas_get_pointer_mode`/`get_stream`; theirs: `mod graph_hook;` + `zluda_blas_graph_replay` |

### 5.1 The two `.bc` files

`zluda_ptx_impl.bc` / `_constrained.bc` are LFS blobs built from `zluda_ptx_impl.cpp` by
`rebuild-shims.cmd`. They are in the shared list only because both sides changed the
`.cpp`. **Never merge them**; after the `.cpp` decision, rebuild in the merged tree:

```powershell
cd D:\Ai_Progs\Zluda
rebuild-shims.cmd gfx1010        # our branch's arch; upstream default is gfx1030
```

Then confirm the `BC` magic and that `ptx/build.rs`'s LFS-stub assertion passes.

## 6. Merge plan

Order matters only for the graph chain; the rest are independent.

1. **`e01a057f` — compute capability 8.6.** 2 files (`zluda_common/src/constants.rs`,
   `docs/COMPAT_MATRIX.md`) + the local patch. No overlap with our tree.
2. **`3ea24ba5` — compressed fatbin recovery.** `dark_api/src/fatbin.rs` only; we never
   touched it.
3. **Graph chain, in order: `c86045ce` → `07305092` → `b9551e13`.**
   Brings `graph.rs` (+847), `graph_hook.rs` ×2 (+954), and the call sites in
   `stream.rs`, `memory.rs`, `module.rs`, `blas/impl.rs`, `blaslt/impl.rs`.
   Then re-apply on top of it:
   * our `stream.rs::update_capture_dependencies` (8 lines),
   * our `module.rs` missing-kernel `eprintln!`,
   * our `impl.rs::try_gemv_m1`, with `graph_hook::record_gemv_m1` added at its entry.
4. **`2306cda5` (cp.async zero-fill + mamba shim)** comes along with their `emit.rs`,
   which we take wholesale in #6 below; no separate pick needed.
5. **Drop as duplicate:** their tf32 (`286787f5`'s `ast.rs`/`parser`/`.cpp` hunks),
   their GEMV (`gemv_m1.hip`, `.hsaco`, `gemv.rs` — ours are equal or one env-parse
   better), their `module.rs` cache-key hunk, their `driver.rs` errlog hunk,
   their `compile.rs` `baked_inputs()`.
6. **Take theirs wholesale where we have nothing:** `emit.rs`, `memory.rs` VMM hunks,
   `zluda_common/src/constants.rs`.
7. **Rebuild:** `rebuild-shims.cmd gfx1010` → `.bc`; `cargo build --release` (their
   `compiler` breakage must be fixed first, or keep using the `-p` set);
   `tools\deploy_shims.ps1` to refresh the versioned aliases.

Expected conflicts: `ptx_parser/src/{ast,lib}.rs` and
`replace_instructions_with_functions.rs` (tf32, add/add), `stream.rs`, `memory.rs`,
`module.rs`, `blas/src/impl.rs` (add/add in different regions — resolve by keeping both),
`.gitignore` (trivial).

## 7. Caveats and confounds

* **VRAM.** The harness' `Get-Counter` sampling returned 0 inside the script even though
  the counter works interactively (`\GPU Adapter Memory(*)\Dedicated Usage` = 1304 MB at
  idle, i.e. desktop only). Per lock rules the numbers would be: dedicated peak not
  captured, shared peak not captured. `llama.cpp` reports 8 176 MiB total VRAM and
  462.96 MiB of model buffers; the model is small enough that VRAM pressure is not a
  factor. This is a measurement gap, not a result.
* **CPU load** during the blocks was 8 % (one probe before the first block, 16 logical
  cores); no `clang`/`ninja`/`llama` process was running (the LLVM build had finished and
  was verified with `Get-Process`).
* **Lock**: every block used the atomic `CreateNew` protocol on
  `D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock`, 12-minute lease, released in `finally`;
  no lease was renewed in place and no long block was needed (longest wall time 6.1 s).
* **Main was built with two repairs** (section 1.3). Everything measured on main runs
  from its own `nvcuda.dll`, `zluda_blas`, `zluda_dnn`, `cublas*` and its own
  `deploy_shims` output; the aux trace/nvapi DLLs are inert (tracing off).
* Release build of our tree is current: the newest `.rs` under `zluda/src` is older than
  `target\release\nvcuda.dll` (12/05 21:11 vs 21:09), tree clean at `29d6bb44`.
* The 0.5B model **does not exercise tf32 MMA** (Q4_K weights go through the mmq/mmvq
  path; the tf32 tile appears with F32 source weights). The tf32 verdict above is
  therefore code-based, not measurement-based, and the two implementations are
  indistinguishable in these numbers by construction.

## 8. Files

| path | what |
|---|---|
| `run_bench.ps1` | lock + env + one llama-bench block, JSON out |
| `runs\*.json` | one file per block (pp/tg/exit/wall/lock) |
| `runs\*.log` | llama-bench stdout (JSON) + stderr for that block |
| `graphstats.txt` | `ZLUDA_GRAPH_STATS/DEBUG` trace from main (18 graphs, 0 vendor fallbacks) |
| `runtime\ours`, `runtime\main` | staged DLL sets actually measured |



