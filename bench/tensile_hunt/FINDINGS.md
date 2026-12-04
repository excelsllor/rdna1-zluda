# [CLOSED — wrong path] Why rocBLAS/Tensile picks a slow kernel for
# GEMM M=512 N=512 K=256 batch=8 (A broadcast), fp16, on gfx1010
# and the override that would replace it

> **STATUS: closed, not the bottleneck.** Measured later by instrumenting
> `ggml_cuda_mul_mat_cublas_impl`: that call is `pre` (stream drain) = 105 856 µs,
> src0 conversion = 119 µs, **the GEMM itself = 382 µs = 2.81 TFLOPS** — healthy.
> The real prefill bottleneck is the quantized matmul path, analysed separately in
> `MMQ_FINDINGS.md`. Everything below is kept as the record of the Tensile /
> rocBLAS-override investigation (it is still correct as an analysis of the
> Tensile selection mechanism and of the shipped `tensile_overrides` file).

Static analysis only, no GPU touched. All numbers below come from files on disk.

Sources of truth used (both read-only):

| what | where |
|---|---|
| Tensile library selection + override parser | `D:\Ai_Progs\TensileLab\Tensile\Tensile\Source\lib\{include,source}\...` |
| rocBLAS ⇄ Tensile glue (`ConstructTensileProblem`, override env var, index mapping) | `D:\Ai_Progs\TensileLab\rocBLAS\library\src\tensile_host.cpp` |
| Tensile libraries actually loaded at run time | `D:\Ai_Progs\rocm-sdk\bin\rocblas\library\TensileLibrary_*_gfx1010*.dat` |

Tooling written here (all re-runnable):

* `tensile_common.py` — msgpack reader + re-implementation of Tensile's
  `getIndexNames()` / `MatchingTable::findBestMatch()`.
* `analyze_all.py` — what each of the 8 HH/HH_HPA families selects for the target shape.
* `gen_override.py` — generates **and** statically validates the override CSV.
* `gfx1010_512x512x256_b8.csv` — the ready-to-use override.
* `gpu_check.ps1` — the on-card verification (to be run when the GPU is free).

---

## 1. How the override works and what it controls

`ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH=<file.csv>` is read once, when rocBLAS
loads the Tensile library (`tensile_host.cpp:989` →
`MasterSolutionLibrary::setOverridesFromFile()`,
`Tensile/Source/lib/include/Tensile/MasterSolutionLibrary.hpp:186`).

Mechanics:

1. Every CSV line becomes a `ProblemOverride<ContractionProblem>` plus a
   solution index (`UserDrivenTuningParser.cpp:83` `problemFromEntries`).
2. The index is decremented: `int sol_idx = ps.second - 1;`
   (`MasterSolutionLibrary.hpp:210`) and looked up through
   `getSolutionByIndex()` in the *loaded* `.dat`.
   ⇒ **the number written in the CSV must be `dat_index + 1`.**
3. It is inserted into `CachingLibrary::m_override`, keyed by the
   `ProblemOverride` (`CachingLibrary.hpp:296`).
4. On every GEMM, `CachingLibrary::findBestSolution` builds the override key
   from the live problem and does an **exact** lookup; on a hit it returns the
   pinned solution and **skips the whole distance-based selection**
   (`CachingLibrary.hpp:224-267`). If the pinned solution fails
   `canSolve()` you get a warning and the normal path is used – i.e. a wrong
   entry is inert, not fatal.

Two field layouts are accepted (`UserDrivenTuningParser.cpp:88,132-153`):

```
15 fields: transA,transB,M,N,batch,K,alpha,beta,lda,ldb,ldc,input,output,compute,solution_index
18 fields: transA,transB,M,N,batch,K,alpha,beta,lda,ldb,ldc,stride_a,stride_b,stride_c,input,output,compute,solution_index
```

Anything else is dropped silently (`entries_n != 15 && != 18`).
`alpha` is parsed nowhere; `beta` is (`entries[7]`).
`HPA` is derived, not written: `HPA = sizeof(compute) > sizeof(input)`
(`UserDrivenTuningParser.cpp:170`) — so `f16_r,f16_r,f32_r` selects the
`HH_HPA` libraries and `f16_r,f16_r,f16_r` the `HH` ones.

Matching is exact over **all** fields (`Comparison<ProblemOverride>` at
`UserDrivenTuningParser.hpp:149`): transA, transB, input type, output type,
HPA, M, N, K, batch, **beta**, lda, stride_a, ldb, stride_b, ldc, stride_c.
The `ld*` values are the BLAS leading dimensions — rocBLAS always builds the
Tensile descriptor with `strides = {1, ld, batch_stride}`
(`tensile_host.hpp:170`, `ConstructTensileProblem` at `tensile_host.cpp:357`).

### What is wrong with the existing `tensile_overrides/gfx1010_hh.csv`

* It is the **15-field** form, so `stride_a/b/c` default to `1` for
  `batch_count == 1` (`UserDrivenTuningParser.cpp:121-130`). The live problem
  of a non-batched `gemm_ex` has batch stride **0** ⇒ the line can never match.
  (This is exactly what the vault note §18.1 already suspected.)
* The index column is **not** `dat_index + 1`. `1077937125` is a valid
  *dat index* (`HH_..._l_Ailk_Bljk`, `MT128x128x16`), so the parser looks up
  `1077937124`, which is a **different kernel** (`MT128x64x16`). Off by one.
* Consequence: the README's "12.9 / 17.9 / 16.7 TF via override" numbers are
  at best the off-by-one kernel, at worst thermal noise.

`smoke_hpa1024.csv` / `smoke_ss1024.csv` (18 fields, `stride 0,0,0`) are
formally correct — those are the ones the parser accepts.

---

## 2. Which kernel is selected now, and why it is bad

### 2a. The shape → library mapping is fully determined

`ContractionProblem::getIndexNames()` (`ContractionProblem.cpp:1134`) names the
Tensile indices

```
D = "ij" + 'k'(batch),  bound/sum index = 'l',  free i -> 'i', free j -> 'j'
```

so with `ConstructTensileProblem()`:

| BLAS | A names | library file |
|---|---|---|
| transA = T (A is K×M, K contiguous, lda = K) | `A`+`lik` | `..._l_Alik_...` |
| transA = N | `A`+`ilk` | `..._l_Ailk_...` |
| transB = N | `B`+`ljk` | `..._Bljk_...` |
| transB = T | `B`+`jlk` | `..._Bjlk_...` |

For this call (`transA=T`, A = weight `[M][K]` with K contiguous ⇒ col-major
K×M, `lda = K = 256`, `ldb = K = 256`, `ldc = M = 512`,
`stride_a = 0` (broadcast), `stride_b = K·N = 131072`,
`stride_c = M·N = 262144`) the candidate libraries are

```
f16 accumulate : TensileLibrary_Type_HH_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1010.dat      (207 solutions, 807 distinct keys)
f32 accumulate : TensileLibrary_Type_HH_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1010.dat  (464 solutions, 2696 keys)
```

### 2b. There is no benchmark point for this shape — selection is a nearest neighbour

Every tuned `.dat` in this runtime is a `ProblemMatchingLibrary`
("Matching" + `"distance": "Euclidean"`), i.e. **exactly the benchmark points
the tuner measured**, keyed by `(FreeSizeA, FreeSizeB, BoundSize) = (M, N, K)`
and *nothing else*. `MatchingLibrary.hpp:36-43`:

> "Uses a distance function to select solutions based on benchmarks. …
> At runtime, we find the benchmarked size that is closest to the size asked for."

The distance is `Distance.hpp:197` — plain, **unnormalised** sum of squared
raw size deltas: `(M-m)² + (N-n)² + (K-k)²`, ties broken by the higher
recorded speed.

Now the punchline:

* `[512, 512, 256]` exists in **none** of the 8 gfx1010 HH/HH_HPA files.
* The HH (f16 accumulate) `Alik_Bljk` table has **no key at all** with M=512 or
  N=512 — the lattice jumps `448 → 704 → 1024`
  (M,N ∈ {64,128,256,448,704,1024,…}, K ∈ {196,256,512,…}).
* Therefore the winner for `(512,512,256)` is the benchmark point for
  **`(448,448,256)`**, d² = 64²+64²+0 = 8192:

```
HH  : idx 1077939092  Cijk_Alik_Bljk_HB_MT32x32x8_..._GLVWA2_GLVWB2_..._TT4_4_..._WG8_8_1_WGM4
      macroTile 32x32, depthU 8, threadTile 4x4, workgroup 8x8 (64 threads), 32-bit loads
      recorded speed at that point: 16.3   (same units in which the 1024³ winner = 59.0)
HPA : idx 1077939258  Cijk_Alik_Bljk_HHS_BH_MT128x128x16_..._GLVWA8_GLVWB8_..._TT8_16_..._WGM8
      (this one is a *good* kernel: the HPA table happens to have keys at
       510x512x288 / 512x512x512, d² = 1028)
```

### 2c. Why that kernel is catastrophic

Three independent, static reasons:

1. **Micro-tile for a 512² problem.** 32×32 tiles ⇒ 16×16 = 256 workgroups of
   64 threads = 16 384 threads, threadTile 4×4 ⇒ 16 MACs per thread per
   K-iteration backed by 8 LDS reads. Arithmetic intensity per LDS access is
   2 FMA. At 512×512×256 one batch is only 0.134 GFLOP, so the kernel is
   dominated by the K-loop overhead per tile; the *recorded* tuned speed of the
   exact kernel it lands on is 16 GFLOP/s — **the same order as the 10 GFLOP/s
   measured** (1.07 GFLOP / 104 ms).
2. **The table is batch-blind.** The key is `(M,N,K)`; `batch` is not part of
   the selection. The micro-tile was the *right* choice for the tuner's
   non-batched 448² point (a 128×128 tile would give only 4×4 = 16 workgroups
   on a 40-CU card), but with `batch = 8` the grid is 8× larger and the same
   tile is now simply 16× less efficient per workgroup than a 128×128 tile.
   The selector cannot know: it has never seen the batch dimension.
3. **Loads are 32-bit.** `GLVWA2/GLVWB2/VW2/GRVW2` = `buffer_load_dword`
   (2 halves), while the tuned winners on this GPU all use `GLVW8` =
   `buffer_load_dwordx4`. On an RDNA1 card without matrix cores the GEMM is
   LDS/global-bandwidth bound, so this alone is a large factor.

⇒ The chain is: **untuned hole in the table + Euclidean distance over raw
sizes (K dominates: 64² for the small shape) + batch never enters the key +
a micro-tile with 32-bit loads.** Nothing about broadcast/stride-0 is involved.

### Honest caveats (what cannot be proven statically)

* Which of the two families (HH vs HH_HPA) the live call uses. Your
  `ZGML_CUDA_CUBLAS_COMPUTE_TYPE` test changed nothing, which is suspicious:
  for `HH` the static prediction is a micro-tile (bad), for `HH_HPA` it is a
  128×128×16 kernel (good). If both really take 104 ms, then either the knob
  never reaches `compute_type`, or the cost is not in the kernel at all.
* `transB` (N or T) — one trace line settles it.
* The 165× contrast with `M=256,N=512,K=512` is **not** explained by the table:
  that shape is also absent and also lands on a micro-tile
  (`[256,448,256]`, d² = 69 632). So one of the two calls is travelling a
  different code path — see §5, step 1: the trace tells you immediately
  (`rocblas_gemm_tensile_backend` vs `rocblas_gemm_source_backend`, and the
  kernel name).
* In this tuned pack the `speed` column of the `*_Bljk_*` (transB=N) tables is
  ~500× lower than the `*_Bjlk_*` tables for identical keys and nearly
  identical kernels (e.g. `[448,448,256]`: 9550 vs 16.3). That is a unit/scale
  artefact of the pack, so **do not rank kernels by that column** — rank by
  the config (`MT`, `DU`, `TT`, `GLVW`, `GSU`, buffer). It does not affect
  *which* kernel is selected (distance only).

---

## 3. Candidates

All are `Alik_Bljk` (the family the T,N call loads), `GSU=1`, `StrideK=0`,
VALU/Assembly (no MFMA on gfx1010), `StrideA/B/C/D` element stride 1,
`stridedBatched = true` — i.e. all of them accept a batched broadcast call.

| # | family | dat index | CSV value | macro tile | DU | thread tile | WG | loads | GSU | WGM | why |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 (now) | HH | 1077939092 | – | 32×32×8 | 8 | 4×4 | 8×8 | 32-bit | 1 | 4 | current pick at `[448,448,256]` |
| **1** | HH | **1077939066** | **1077939067** | 128×128×16 | 16 | 8×8 | 16×16 | 128-bit | 1 | 4 | winner at `[1024,1024,1024]` (59.0) **and** `[1024,1024,256]` (46.8) |
| 2 | HH | 1077937136 | 1077937137 | 128×128×16 | 16 | 8×8 | 16×16 | 128-bit | 1 | 4 | same config, `Ailk_Bljk` twin (fallback if the live problem is N,N) |
| 0 (now) | HPA | 1077939258 | – | 128×128×16 | 16 | 8×16 | 16×8 | 128-bit | 1 | 8 | current pick; already good |
| **3** | HPA | **1077939293** | **1077939294** | 128×128×16 | 16 | 8×8 | 16×16 | 128-bit | 1 | 4 | winner at `[1024,1024,256]` (47.2) |
| 4 | HPA | 1077939297 | 1077939298 | 128×128×16 | 16 | 8×8 | 16×16 | 128-bit | 1 | 4 | winner at `[1024,1024,1024]` (53.4), A/B candidate |
| 5 | HH (`Alik_Bjlk`) | 1077938556 | 1077938557 | 128×128×16 | 16 | 8×8 | 16×16 | 128-bit | 1 | 8 | in case `transB=T` |
| 6 | HPA (`Alik_Bjlk`) | 1077938673 | 1077938674 | 128×128×16 | 16 | 8×8 | 16×16 | 128-bit | 1 | 4 | in case `transB=T` |

Full kernel names are printed by `python gen_override.py`
(e.g. #1 = `Cijk_Alik_Bljk_HB_MT128x128x16_SN_AMAS3_BL1_BS1_EPS1_GLVWA8_GLVWB8_GRVW8_GSU1_GSUASB_ISA1010_IU1_K1_KLA_LDL1_LRVW8_MMFGLC_NLCA1_NLCB1_PGR1_PLR1_SIA1_SU32_SUM3_SUS128_SVW4_TT8_8_USFGROn1_VAW2_VSn1_VW8_VWB8_WS32_WG16_16_1_WGM4`).

Sanity of the choice: `canSolve(512,512,256)` holds for all of them
(MT 128 ≤ 512, DU 16 ≤ 256, 512 % 128 == 0, 512 % 16 == 0), no workspace
(`GSU=1`), and they are the same kernels the tuner itself chose for
1024-square/K=256 points on this exact card.

Not chosen on purpose: `MT128x256x16` (#4's 2048² sibling) — for N=512 it gives
only 2 tiles in N, and N=512 is exactly 2×256 so there is no tail, but 16
workgroups total is too few; `GSU>1` / `StreamK` variants — they need a
workspace and add atomics, useless here.

---

## 4. The override CSV + validation

File: `bench/tensile_hunt/gfx1010_512x512x256_b8.csv` (16 lines, 18 fields).

```
transA,transB,M,N,batch,K,alpha,beta,lda,ldb,ldc,stride_a,stride_b,stride_c,a_type,b_type,compute_type,solution_index
T,N,512,512,8,256,1,0,256,256,512,0,131072,262144,f16_r,f16_r,f16_r,1077939067
T,N,512,512,8,256,1,0,256,256,512,131072,131072,262144,f16_r,f16_r,f16_r,1077939067
T,N,512,512,8,256,1,1,256,256,512,0,131072,262144,f16_r,f16_r,f16_r,1077939067
T,N,512,512,8,256,1,1,256,256,512,131072,131072,262144,f16_r,f16_r,f16_r,1077939067
T,N,512,512,8,256,1,0,256,256,512,0,131072,262144,f16_r,f16_r,f32_r,1077939294
T,N,512,512,8,256,1,0,256,256,512,131072,131072,262144,f16_r,f16_r,f32_r,1077939294
T,N,512,512,8,256,1,1,256,256,512,0,131072,262144,f16_r,f16_r,f32_r,1077939294
T,N,512,512,8,256,1,1,256,256,512,131072,131072,262144,f16_r,f16_r,f32_r,1077939294
T,T,512,512,8,256,1,0,256,512,512,0,131072,262144,f16_r,f16_r,f16_r,1077938557
...
```

* one line per (transB ∈ {N,T}) × (compute ∈ {f16,f32}) × (beta ∈ {0,1}) ×
  (stride_a ∈ {0 broadcast, 131072 materialised}); only the one that exactly
  matches the live call does anything, the rest are inert.
* `lda`/`ldb` are `K=256` for `transA=T` / `transB=N` and `512` for the
  transposed variants; `ldc = M = 512`.

Static validation (`python gen_override.py` → `validate()`), re-implementing
the parser and the loader checks:

* field count 15/18 ✔ (18 used, so the strides are explicit),
* all datatype strings are in `convertToDataType()`'s table ✔,
* `HPA` derived from `f32_r` compute → the line is routed to the `HH_HPA`
  family ✔,
* `solution_index - 1` resolves to an existing solution **in that family** ✔,
* the solution's `operationIdentifier` equals the one that trans combo produces
  (`Contraction_l_Alik_Bljk_Cijk_Dijk`) ✔,
* `highPrecisionAccumulate` in the `.dat` equals the derived HPA ✔,
* `stridedBatched == true`, `aType/cType == Half` ✔,
* `canSolve(512,512,256)`: MT ≤ M,N; DU ≤ K ✔,
* `BufferLoadOffsetLimitCheck` / `BufferStoreOffsetLimitCheck` values
  (128) divide M=N=512 ✔.

Result: **16 usable lines, 0 problems.**

---

## 5. Plan for the card (exact commands)

Everything below uses the native HIP build
`D:\Ai_Progs\llama.cpp-hip\build\bin\llama-bench.exe`.
Set a model of the shape class that triggers the call (any 4-bit/8-bit model
with `n_embd=512`, `n_ff` producing K=256, e.g. the qwen2.5-0.5b used in
`docs/LLAMACPP_VULKAN_VS_ZLUDA.md`).

### Step 0 — baseline, no override

```powershell
$env:ROCBLAS_USE_HIPBLASLT = "0"      # force the Tensile backend
Remove-Item Env:ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH -ErrorAction SilentlyContinue
$env:ROCBLAS_LAYER = "9"              # 1 = trace (args) | 8 = internal (backend)
$env:ROCBLAS_LOG_TRACE_PATH = "D:\Ai_Progs\Zluda\bench\tensile_hunt\trace_base.log"
$env:TENSILE_DB  = "0xC4004"          # 0x40000 override logs | 0x8000 winning kernel
                                      # | 0x4000 lookup efficiency | 0x4 selected kernel
D:\Ai_Progs\llama.cpp-hip\build\bin\llama-bench.exe -m <MODEL>.gguf -ngl 99 -p 32 -n 0 -r 1 2>&1 |
    Tee-Object -FilePath trace_base.stdout.txt
```

Hard timeout (so a full prefill does not flood the log):

```powershell
$p = Start-Process -NoNewWindow -PassThru -FilePath D:\Ai_Progs\llama.cpp-hip\build\bin\llama-bench.exe `
     -ArgumentList '-m','<MODEL>.gguf','-ngl','99','-p','32','-n','0','-r','1' `
     -RedirectStandardOutput trace_base.stdout.txt -RedirectStandardError trace_base.stderr.txt
if (-not $p.WaitForExit(180000)) { $p.Kill() }
```

Read out of `trace_base.log` / stdout:

| what to look for | meaning |
|---|---|
| `rocblas_gemm_strided_batched_ex` / `_ex` line with `m=512 n=512 k=256`, `transA=..., transB=...`, `lda= ldb= ldc=`, `stride_a= stride_b= stride_c=`, `a_type= f16_r ... compute_type=` | **the exact 16 fields the CSV has to match** |
| `rocblas_gemm_tensile_backend` | Tensile ran (expected) |
| `rocblas_gemm_source_backend` | **naive source GEMM ran** → the diagnosis changes, the override will not help |
| `Kernel name: ...` / `Selection solution with index: N and name: '...'` / `Tensile will use solution index: N` | the kernel that is running now |
| `[448,448,256]`-style `(keys:` / `Distance:` lines | which benchmark point won |
| `Override found for problem:` + `Using solution:` (after step 2) | the override matched |

If the trace shows `source_backend`, stop and report — that is a different bug
(Tensile returned `rocblas_status_not_implemented` and
`gemm_templates.cpp` fell through to `rocblas_gemm_source.hpp`).

### Step 1 — kernel-load check only, no kernels executed (optional, cheap)

```powershell
$env:TENSILE_DB2 = "0x1"     # Debug::skipKernelLaunch()
# same command as step 0; you get the selection without any GEMM running
```

### Step 2 — with the override

```powershell
$env:ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH = "D:\Ai_Progs\Zluda\bench\tensile_hunt\gfx1010_512x512x256_b8.csv"
# repeat step 0 over the SAME trace log name pattern (trace_ovr.log)
```

Expected in the log, in this order:
1. `WARNING: no valid entries found in override file` — **must not appear**
   (if it does: the file is not parsed — check the line endings/field count);
2. `WARNING: failed to find solution with index: 1077939066 . Possible library mismatch.`
   — must not appear (the index exists in that `.dat`);
3. `Override found for problem:` then `Using solution:` and the new
   `Kernel name: Cijk_Alik_Bljk_HB_MT128x128x16_...`;
4. `Solution index selected` / `Kernel name` no longer MT32x32x8.

### Step 3 — numbers

```powershell
# before / after, 3 reps, cold protocol (fixed clocks, ≥20 s pause between runs)
D:\Ai_Progs\llama.cpp-hip\build\bin\llama-bench.exe -m <MODEL>.gguf -ngl 99 -p 512 -n 128 -r 3
```

What to compare:

* per-call time of the 512×512×256×8 GEMM (from the trace timestamps or from
  `--verbose`): 104 000 µs → expect low hundreds of µs, i.e. **≥ 50×**;
* `pp512` (`llama-bench -p 512`): the whole point of the exercise;
* correctness: `llama-perplexity -c 512 -b 1` on the same model must stay
  within noise, plus one `-p 32 -n 32` generation must produce the same text
  as the baseline (a pinned kernel with the wrong trans combo would be caught
  by `canSolve()`, but check anyway).

### Step 4 — if the trace says something else

* `transB=T` → the two `T,T,...` lines in the CSV already cover it
  (index 1077938557 / 1077938674).
* `transA=N` → regenerate with the `N,*` champions:
  `CHAMPION[("N","N",False)] = 1077937136`, `CHAMPION[("N","T",False)] = 1077936166`,
  `CHAMPION[("N","N",True)] = 1077937429`, `CHAMPION[("N","T",True)] = 1077936332`.
* `lda/ldb/ldc` or `stride_*` differ from 256/256/512 and
  0/131072/262144 → edit `line()` in `gen_override.py` (one line) and re-run
  `python gen_override.py`; it re-validates.
* both families stay slow even when pinned to `MT128x128x16` → the problem is
  not the kernel choice; next suspects are the hipBLASLt path, the source-GEMM
  fallback, or the 8 identical A-matrix reads (broadcast) defeating the
  L2 policy. All three are visible in the step-0 trace.

---

## 6. Bottom line

* The override is a **hard pin**: one exact-match CSV line redirects a single
  GEMM shape to one solution index, keyed on (trans, types, M, N, K, batch,
  beta, lds, strides). Everything else about rocBLAS is untouched.
* The current selection for `512×512×256` is not a heuristic gone wrong — it is
  a **benchmark-table lookup in a hole**. The tuned table has no point at or
  near 512-square for K=256 in the f16-accumulate family (lattice: 448, 704,
  1024), so the Euclidean nearest neighbour picks the `448×448×256` winner:
  a 32×32 micro-tile with 32-bit loads (`MT32x32x8 / TT4_4 / WG8_8`,
  dat index 1077939092), whose own recorded speed is ~16 GFLOP/s — the same
  order as the measured 10 GFLOP/s. The batch dimension is not part of the key,
  so a broadcast batch-8 call inherits a kernel tuned for a 448² non-batched
  problem.
* The fix is 8 bytes of CSV: pin dat index 1077939066 (`MT128x128x16`,
  128-bit loads, the kernel the tuner chose at 1024² and at 1024×1024×256) for
  the f16-accumulate path and 1077939293 for the f32-accumulate path.
* What is still needed from the card is **one** trace line: `transB` and the
  real `ld*/stride*` (they must match exactly), plus the kernel name before
  and after. `bench/tensile_hunt/gpu_check.ps1` does exactly that in ~3 minutes.
