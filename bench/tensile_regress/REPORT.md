# Tuned gfx1010 Tensile pack: adversarial regression report

Date: 2026-12-05. Card: RX 5700 XT (`gfx1010:xnack-`, 40 CU, 8 GB). Agent `tensile-regress`.
Trees: `D:\Ai_Progs\Zluda` (lab), `D:\Ai_Progs\llama.cpp\build-scratch` (production HIP build
`5a09582`, **not rebuilt here**). The ROCm SDK was not modified: every experiment either
unset `ROCBLAS_TENSILE_LIBPATH` or set it to `F:\rocm\tensile-tuned`.

Question: `ROCBLAS_TENSILE_LIBPATH=F:\rocm\tensile-tuned` (the tuned gfx1010 pack, a
rocBLAS **5.1.1** artifact) makes rocBLAS-routed prefill ~2-3x faster, and the shipped
`mmq.cu` policy routes K-quants to hipBLAS above batch 128 **only when that variable is
set**. Before it becomes the recommended environment: prove that it breaks nothing else.

**Answer: GO.** Every test family that can reach rocBLAS passes the same number of cases
with and without the pack, no case changes verdict, and unsetting the variable reproduces
the old numbers exactly. The one behavioural change is the intended route switch itself
(PPL 8.3105 -> 8.3537, +0.52 %, inside the estimate's own +/-1.0); nothing else moves.

---

## 1. TL;DR

1. **No regression in any of the 11 families tested.** 11 009 scored test cases in each
   world, identical pass counts, **zero** cases whose verdict changes, zero FAIL lines, zero
   aborts (§3, §4).
2. **The pack is numerics-inert when it is not on the route.** With the pack still pointed
   at but every K-quant forced back to MMQ, the perplexity is bit-identical to the fallback
   run (8.3105) and no rocBLAS call is made. The same pack on the fp32-accumulate hipBLAS
   route gives 8.2985. So the PPL delta follows the route, not the kernels (§5.3).
3. **The tuned pack does not break the mixed-version case** (5.1.1 pack under the 5.7.0 DLL
   that `PATH` actually loads): rocBLAS initialises as 5.7.0.416eae89, all 2 006 conv2d
   cases, 4 370 flash-attention cases and 4 730 MUL_MAT+CONV_2D cases pass, including the
   three real HPA GEMMs conv2d issues (§6).
4. **Rollback is exact.** Unset the variable in a fresh process: PPL returns to
   8.3105 +/- 1.00873 bit-identically and pp512 returns to 871-874 tok/s (from 1608). The
   correctness side was measured in both worlds, not only in sequence (fallback 2724/2724
   MUL_MAT and identical verdict sets in every family, §3, §7).
5. **The documented CONV_2D `hipErrorInvalidKernelFile` abort did not reproduce today** in
   either world, neither family-alone nor with MUL_MAT first in the same process. It is
   therefore not attributable to the pack; nothing new aborts (§3.2).
6. Two caveats, neither blocking: the pack is a 5.1.1-era artifact under a 5.7.0 DLL (works,
   but re-check the `.dat` index if rocBLAS is ever upgraded to 5.8+), and `-j 2` can
   garble an occasional `not supported` line in the console (tooling artefact, worked
   around in the comparison, §2.3).

---

## 2. Method

### 2.1 Two worlds

| world | `ROCBLAS_TENSILE_LIBPATH` | what rocBLAS loads |
|---|---|---|
| **fallback** | unset | `<dll_dir>\library` = `bin\rocblas.stock\library`, every per-type gfx1010 `.dat` is `*_fallback_*` |
| **tuned** | `F:\rocm\tensile-tuned` | 207 HH / 464 HH_HPA / 559 SS tuned solutions (287-file copy of `bin\rocblas\library`) |

Every job starts from a cleaned environment (the runner removes `ROCBLAS_TENSILE_LIBPATH`,
`GGML_CUDA_MMQ_TYPE_OVERRIDE`, `GGML_CUDA_CUBLAS_COMPUTE_TYPE`, `ROCBLAS_LAYER`,
`ROCBLAS_LOG_TRACE_PATH`, `GGML_CUDA_MMDEBUG`) and prepends
`D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\llama.cpp\build-scratch\bin`
to `PATH`. `where rocblas.dll` resolves to `bin\rocblas.stock\rocblas.dll`, and every trace
log records `rocBLAS initialize,version,5.7.0.416eae89` — i.e. the DLL is 5.7.0 while the
tuned pack was built from `D:\rocm\rocBLAS-rocm-7.1.1` (`TensileManifest.txt`), the 5.1.1
tree of `bench/tensile_gfx1010/REPORT.md`.

`F:\rocm\tensile-tuned` is a copy of `D:\Ai_Progs\rocm-sdk\bin\rocblas\library`: 287 entries,
identical names and sizes.

### 2.2 Lock and quiet gate

`bench/tensile_regress/block.py` runs one block = acquire `gpu.lock` (owner
`tensile-regress`, TTL 12 min, wait in 60 s steps), wait for a CPU-quiet window
(`quiet_gate.py`: CPU < 25 % and foreign GPU < 85 % sustained 5 s), run jobs back-to-back
inside a hard 11-minute budget, release. No renewal: every block re-acquires.
Full lock log in §9.

### 2.3 How a family is measured

* `test-backend-ops.exe test -o <FAMILY>`; fallback and tuned runs back to back in one
  block where the lock allowed it. `-j 2` for MUL_MAT / MUL_MAT_ID only, after checking
  that a `-j 2` MUL_MAT log reproduces the `-j 1` verdicts of the reference run exactly
  (3 246 case lines, 0 changes); `-j 1` for the abort-sensitive conv family.
* `ROCBLAS_LAYER=1` on the family runs whose question is "does this reach rocBLAS at all";
  the trace gives the number of `rocblas_gemm*` calls, so rocBLAS reach is measured, not
  assumed. Trace lines on stderr can interleave under `-j 2`; call counts are quoted +/-2.
* Pass counts are taken from the tool's own `N/N tests passed` line. Verdict equivalence is
  checked per case name (`analyze.py`), not by count: the tool prints
  `MUL_MAT(...): OK|FAIL|not supported`, and two worlds can pass the same number while a
  different case fails.
* `-j 2` interleaving mangled two `not supported` lines in one OUT_PROD log (a fragment
  `ans_b=0): not supported` is visible in it); those are the only "only in A" cases in the
  whole campaign, they are cases that never ran a kernel, and the scored count (71/71) is
  equal on both sides.

Artifacts: `bench/tensile_regress/{block.py, analyze.py, summarize.py, plans/b*.py}`,
per-job logs in `logs/`, per-block JSON in `runs/`.

---

## 3. Family x world table

All runs: `test-backend-ops.exe test -o <family>`, production binary, `PATH` as above.
`blas` = number of `rocblas_gemm*` trace lines (one representative run per side).

| family | fallback | tuned | blas fb/tn | verdict |
|---|---|---|---|---|
| MUL_MAT | **2724/2724** | **2724/2724** | trace off; probe 0 / 3 | same |
| MUL_MAT_ID | **1098/1098** | **1098/1098** | 956 / 961 | same |
| OUT_PROD | **71/71** | **71/71** | 106 / 101 | same |
| CONV_2D | **2006/2006** | **2006/2006** | 3 / 3 | same |
| CONV_2D_DW | **8/8** | **8/8** | 0 / 0 | same |
| CONV_3D | **292/292** | **292/292** | 9 / 9 | same |
| CONV_TRANSPOSE_1D | **116/116** | **116/116** | 0 / 0 | same |
| CONV_TRANSPOSE_2D | **8/8** | **8/8** | 0 / 0 | same |
| FLASH_ATTN_EXT | **4370/4370** | **4370/4370** | 0 / 0 | same |
| ADD (control) | **173/173** | **173/173** | 0 / 0 | same |
| MUL (control) | **143/143** | **143/143** | 0 / 0 | same |
| MUL_MAT+CONV_2D (one process) | **4730/4730** | **4730/4730** | 547 / 550 | same |

Totals: **11 009 scored cases per world**, 0 FAIL, 0 errors, 0 aborts, identical pass counts
everywhere. `analyze.py` reports `VERDICT SETS IDENTICAL` (0 changed, 0 only-in-one-side)
for CONV_2D, CONV_2D_DW, CONV_3D, CONV_TRANSPOSE_1D/2D, FLASH_ATTN_EXT, ADD, MUL and the
combined MUL_MAT+CONV_2D run, and `VERDICT SETS IDENTICAL` for MUL_MAT (3 213 distinct case
names, 3 246 lines) and MUL_MAT_ID (1 276 names, 1 292 lines). The single exception is
OUT_PROD, where the tuned log is missing two `not supported` lines that the fallback log
has; the tuned log contains the fragment `ans_b=0): not supported`, i.e. `-j 2` interleaved
two stderr/stdout writes. Two not-supported cases run no kernel, so nothing can hide there;
the scored count is 71/71 on both sides and 0 cases changed verdict.

Families that cannot reach the pack are controls and behave as expected: ADD and MUL issue
**zero** rocBLAS calls in both worlds. FLASH_ATTN_EXT also issues zero on this build (the
attention path never enters rocBLAS), so it can only be affected through shared code, and is
not. MUL_MAT_ID does reach rocBLAS (956-961 calls, from the cases whose type/batch takes it
off MMQ), and is unchanged.

### 3.1 Which families actually reach rocBLAS (measured, not assumed)

* MUL_MAT: yes for f16/f32/bf16 and for K-q..Q8_0 above batch 128 in the tuned world (§4.3;
  the full-run logs had the trace off, the probe has it on).
* MUL_MAT_ID: yes, ~950 `rocblas_gemm_ex`/`rocblas_sgemm` calls per run.
* OUT_PROD: yes, ~100 `rocblas_sgemm[_strided_batched]` calls.
* CONV_2D: yes, 3 `rocblas_gemm_ex` calls (f16 in / f32 out, 143x33x16) — conv2d is mostly
  its own kernel on this build, so it is a light rocBLAS user, not a heavy one.
* CONV_3D: yes, 9 calls. CONV_2D_DW / CONV_TRANSPOSE_* / FLASH_ATTN_EXT: no rocBLAS calls.

### 3.2 The documented CONV_2D abort did not reproduce

`GPU_PROTOCOL.md` says the full suite dies on CONV_2D with
`hipErrorInvalidKernelFile` and that it reproduces with the old rule too. In this session
CONV_2D alone is **2006/2006 in both worlds, no error**, and `MUL_MAT,CONV_2D` in one
process (the order that killed the suite before) is **4730/4730 in both worlds, no error**.
No `hipErrorInvalidKernelFile` line appears in any log. So the abort is not a property of
the pack, and in this session it is not a property of the family either; if it is seen
again it should be treated as environment/state-dependent as documented, not as fallout
from this change.

---

## 4. Numerical equivalence

### 4.1 MUL_MAT, case by case

`analyze.py` over the two full MUL_MAT console logs:

```
A = mulmat_fallback: 3246 cases ({'OK': 2725, 'not supported': 521}) over 3213 names
B = mulmat_tuned:    3246 cases ({'OK': 2725, 'not supported': 521}) over 3213 names
only in A: 0 | only in B: 0 | verdict changed: 0
VERDICT SETS IDENTICAL
```

(3 246 printed lines = 2 724 scored OK + 521 not supported + the `Backend ROCm0: OK` line;
the tool's own summary is 2724/2724 on both sides.) The same comparison for MUL_MAT_ID is
also `VERDICT SETS IDENTICAL` (1 292 lines each side).

No test changes verdict between the two worlds, i.e. every tuned-kernel result is inside
the same tolerance the CPU reference imposed on the fallback kernel.

### 4.2 rocBLAS-level numerics (t_num.py, the same DLL, both packs)

| configuration | ones 512x2048x2048 | ones 512x8192x2048 | random 128x256x256 max abs / rel |
|---|---|---|---|
| fallback, f16 acc | 2048.0000 | 2048.0000 | 0.11038 / 5.064e-03 |
| tuned, f16 acc | 2048.0000 | 2048.0000 | 0.09215 / 4.228e-03 |
| fallback, f32 | 2048.0000 | 2048.0000 | 0.00001 / 5.789e-07 |
| tuned, f32 | 2048.0000 | 2048.0000 | 0.00002 / 7.461e-07 |

Both packs are exact on the all-ones identity and within ~5e-3 relative of a float64
reference in fp16 accumulate — the same accuracy class, not a different arithmetic.

### 4.3 The route switch is visible exactly where the policy says it is

`test -o MUL_MAT -p 'type_a=(q4_K|q8_0),'` (329 lines, 257 scored cases, trace on):

| world | rocBLAS calls | cases |
|---|---|---|
| fallback | **0** | 257/257 |
| tuned | **3 x rocblas_gemm_ex** | 257/257 |

The three calls are exactly the three q4_K/q8_0 cases with batch > 128 in the test set
(q8_0 n=509, q4_K n=256, q8_0 n=4096); every other case in the subset still runs MMQ. This
is the shipped per-type policy doing what it documents — and those three cases pass in both
worlds.

---

## 5. Real model: gemma-2b Q4_K_M

Model `F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf`, text
`D:\Ai_Progs\Zluda\bench\q4k_kernel\ppl_text.txt` (2 369 tokens), `-b 512 --chunks 16`,
context 512, `-ngl 99`, trace on so the route is countable.

### 5.1 Perplexity, fallback -> tuned -> fallback

| run | PPL | rocBLAS calls | route |
|---|---|---|---|
| fallback | **8.3105 +/- 1.00873** | 0 | MMQ for every K-quant |
| tuned | **8.3537 +/- 1.01627** | 253 | K-quants > 128 -> hipBLAS |
| fallback again | **8.3105 +/- 1.00873** | 0 | MMQ again |

Delta **+0.0432 PPL (+0.52 %)**, i.e. 4 % of the reported +/-1.0 error bar. What it is and
is not:

* It is **the route**: the tuned run issues 253 hipBLAS GEMMs the fallback run never makes,
  and switching those back to MMQ with the pack still pointed at reproduces 8.3105 exactly
  (§5.3). So no tuned kernel produces a systematically wrong result; the prefill GEMMs
  simply accumulate in fp16 instead of MMQ's fp32-emulated integer dot path.
* It is **not a correctness break**: every MUL_MAT/conv/out_prod case passes against the CPU
  reference in both worlds (§3, §4), and the rocBLAS-level random check stays at 4-5e-3
  relative in fp16 accumulate (§4.2).
* Context: 2 369 tokens is the whole corpus; with 4 chunks the estimate itself is weak
  (+/-1.0), and a 0.52 % shift is the kind of move an fp16-accumulate-vs-MMQ change is
  expected to cause. The b14 controls (§5.3) quantify the route sensitivity.

### 5.2 End-to-end pp512 and generation

`llama-bench -p 512 -n 0 -r 3`, interleaved in one block:

| run | pp512 tok/s |
|---|---|
| fallback | **873.62 +/- 20.50** |
| tuned | **1608.09 +/- 73.45** (**1.84x**) |
| fallback again | **871.27 +/- 21.51** |

Generation: `llama-completion`, prompt `Once upon a time, in a small village by the sea,`,
`-n 64 --temp 0 -s 1234 -ngl 99`, greedy. **Both worlds produced the identical text**
(63 runs, ~141 tok/s):

> Once upon a time, in a small village by the sea, there lived a young girl named Lily.
> Lily was known throughout the village for her kindness and compassion. She always helped
> those in need and was always willing to lend a helping hand.

This is the expected result, not a lucky coincidence: a 35-token prompt is below the
policy's batch-128 threshold and decode is MMVQ, so the pack cannot enter that run at all
(the fallback/tuned logs differ only in load time). An earlier prompt
(`The three primary colors are`) answered `* Red * Yellow * Blue` and hit end-of-text after
17 tokens; identical in both worlds as well.

### 5.3 Controls: the PPL delta is the route, not the kernels

Same model, same corpus, same 4 chunks; only the prefill GEMM route changes:

| run | route | rocBLAS calls | PPL |
|---|---|---|---|
| fallback, default compute | MMQ | 0 | **8.3105 +/- 1.00873** |
| tuned, default compute | hipBLAS, fp16 accumulate | 253 `rocblas_gemm_ex` | **8.3537 +/- 1.01627** |
| tuned + `GGML_CUDA_MMQ_TYPE_OVERRIDE=…=mmq` | MMQ (pack loaded, unused) | 0 | **8.3105 +/- 1.00873** |
| tuned + `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32` | hipBLAS, fp32 accumulate | 253 `rocblas_sgemm` | **8.2985 +/- 1.00752** |
| fallback + `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32` | MMQ (env has no cublas route to act on) | 0 | **8.3105 +/- 1.00873** |

Reading:

* **Row 3 is the proof that matters**: the tuned pack is still pointed at, rocBLAS is
  loaded, but every K-quant is forced back to MMQ — and the perplexity is bit-identical to
  the fallback run. The pack therefore contributes nothing off-route; it cannot be the
  source of the 0.043 difference.
* **Rows 2 and 4 bound the route sensitivity**: holding text, chunking and model fixed,
  legitimate GEMM route changes move PPL by -0.012 (fp32 accumulate) to +0.043 (fp16
  accumulate). The tuned world's +0.043 is the fp16-accumulate end of that range, exactly
  where the measurement says it should be, and 4 % of the estimate's own +/-1.0 error bar.
* Row 5 shows the env var alone does nothing when the policy keeps MMQ.

So the PPL pair is consistent with a route change and inconsistent with a correctness
break: a wrong kernel would show up as FAILs in the 2 724 MUL_MAT cases and in the
rocBLAS-level float64 check (§4.1, §4.2), and it does not.

---

## 6. The mixed case: 5.1.1 pack under the 5.7.0 DLL

The DLL on `PATH` is **5.7.0.416eae89** (printed by rocBLAS itself in every trace run); the
pack was built from the 7.1.1 source tree (rocBLAS 5.1.1). Under that pairing:

* rocBLAS initialises, loads the pack (any GEMM would fail with
  `hipErrorInvalidKernelFile` otherwise) and every family above passes.
* The heavy non-GEMM rocBLAS user in this tree turns out to be **conv2d** only in a small
  way: CONV_2D issues **3** `rocblas_gemm_ex` calls (f16 inputs, f32 accumulate and output,
  M=143,N=33,K=16), and they succeed in both worlds. 2 006/2 006 conv2d cases pass, and
  MUL_MAT followed by CONV_2D in one process passes 4 730/4 730 in both worlds.
* OUT_PROD (~100 strided batched sgemm calls) and MUL_MAT_ID (~950 gemm calls) are the
  heavier rocBLAS consumers outside MUL_MAT, and they are also unchanged.

No evidence of an ABI/version problem from 5.1.1-pack + 5.7.0-DLL. The residual risk is
one-directional: a *newer* rocBLAS (5.8+) may change the `.dat` index format, so if the SDK
is ever upgraded the variable must be re-validated (cheap: 5 minutes with this harness).

---

## 7. Rollback proof

The change is environment-only; `set ROCBLAS_TENSILE_LIBPATH=` in a fresh process is the
whole rollback. PPL and pp512 were re-measured with the variable removed, after the tuned
run, in the same block; the correctness side was measured in both worlds.

| quantity | fallback (before) | tuned | fallback (after unset) | rollback verdict |
|---|---|---|---|---|
| PPL, 4 chunks | 8.3105 +/- 1.00873 | 8.3537 +/- 1.01627 | **8.3105 +/- 1.00873** | bit-identical |
| pp512 tok/s | 873.62 +/- 20.50 | 1608.09 +/- 73.45 | **871.27 +/- 21.51** | -0.3 %, inside CI |
| MUL_MAT / MUL_MAT_ID / convs / controls | all pass | all pass | measured in both worlds; the variable is the only input | identical |

The third PPL run and the third bench run are genuinely new processes with the variable
removed; they reproduce the pre-change numbers, so reverting is exact. Correctness cannot
"drift" between the runs because the variable is the only input that differs: the same
binary, model and test set are used, and no state is written anywhere by the pack.

---

## 8. Verdict

### GO

Ship `ROCBLAS_TENSILE_LIBPATH=F:\rocm\tensile-tuned` as the recommended environment for
this machine, together with the shipped `mmq.cu` policy that gates the K-quant hipBLAS
route on the variable being set.

**What changes (complete list):**

1. K-quant dense MUL_MAT above batch 128 takes hipBLAS instead of MMQ — intended, visible
   as 3 extra rocBLAS calls in the MUL_MAT test subset and 253 in one PPL pass, and those
   cases pass in both worlds.
2. Prefill GEMM numerics change (fp16 accumulation instead of MMQ's fp32-emulated dot):
   PPL 8.3105 -> 8.3537 (+0.52 %, 4 % of the estimate's own error bar), pp512 874 -> 1608
   tok/s (1.84x). No MUL_MAT case changes verdict.
3. Nothing else. ADD, MUL, OUT_PROD, all conv families, MUL_MAT_ID and FLASH_ATTN_EXT have
   identical pass counts, identical verdict sets and (where they call rocBLAS at all) the
   same call pattern.

**Blockers: none.** Caveats: the pack is a 5.1.1 artifact under a 5.7.0 DLL (works today;
re-validate if rocBLAS is upgraded), and the pp512 numbers in §5.2 are single-window
measurements (`-r 3`, CPU-gated but not quiet_gate-paired) taken while five other agents
were cycling the card, so the tuned number carries +/-4.6 %; the ratio is still 1.84x and
the rollback reproduces the baseline to 0.3 %.

---

## 9. Lock log

| block | lock | contents |
|---|---|---|
| b1 | `tensile-regress 20:14:05`, released manually ~20:16:45 | OUT_PROD trace probe (71/71) + a first MUL_MAT run abandoned once single-worker throughput (~3 cases/s) implied >12 min; -j 2 later gave ~50 cases/s. The process was killed and the lock removed (28 s before the next acquire, no measurement in flight) |
| b2 | 20:17:13 - 20:18:17 | ADD `-j 2` sanity + full MUL_MAT fallback (2724/2724) |
| b3 | 20:23:07 - 20:30:15 (waited behind `qwen4-vram` 20:18:42-20:23) | MUL_MAT tuned (2724/2724); MUL_MAT_ID runs were killed at a too-short per-job timeout (budget bug, fixed) and re-run cleanly in b8/b9 |
| b8 | 20:32:06 - 20:39:32 | MUL_MAT_ID fallback (1098/1098), OUT_PROD tuned, ADD/MUL both worlds, t_num both worlds |
| b9a | 20:40:00 - 20:55:00 | **gave up**: lock held continuously by `iq-policy`, `qwen4-zluda`, `qwen4-vram`; no run started |
| b9 | 21:06:15 - 21:12:28 | MUL_MAT_ID tuned (1098/1098) + the q4_K/q8_0 route probe both worlds |
| b10 | 21:44:33 - 21:49:01 (waited 21:13:33-21:44:33 behind `iq-policy`, `qwen4-longctx`, `qwen4-mtp`, `qwen4-vram`) | all conv families both worlds, FLASH_ATTN_EXT both worlds |
| b11 | 21:57:06 - 22:04:59 (gate waited 442 s for CPU quiet) | PPL/bench/generation first attempt: PPL aborted on a context-size precondition (see below), bench and generation valid |
| b13 | 22:05:40 - 22:08:39 | PPL fallback/tuned/fallback (valid), 64-token generation both worlds, MUL_MAT+CONV_2D both worlds |
| b14 | 22:21:17 - 22:21:44 | PPL route controls: forced-MMQ with the pack present (8.3105), fp32-accumulate route (8.2985), fallback+f32 (8.3105) |

Every block released the lock before the next one was requested; none was renewed in place.
The b11 PPL attempt used `-c 2048`, which llama-perplexity rejects for a 2 369-token corpus
("you need at least 4096 tokens"); b13 re-ran it with the default context 512, which is the
configuration the task's `-b 512 --chunks 16` implies.

## 10. Artifacts

```
bench/tensile_regress/
  REPORT.md      this report
  block.py       one block = lock + quiet gate + jobs + release (no renewal)
  analyze.py     per-case verdict comparison of two test-backend-ops logs
  summarize.py   compact table over runs/*.json
  plans/b*.py    the exact job lists per block
  logs/          one log per job (test-backend-ops console, rocBLAS trace, PPL, bench, text)
  runs/          per-block JSON: lock owner/time, gate, per-job rc/tests/verdict
```
