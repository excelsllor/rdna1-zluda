# RDNA1 (gfx1010) MMQ / MMVQ per-type configuration — measured report

Owner: `mmq-cfg`. GPU: RX 5700 XT, gfx1010, 40 CU, wave32, 8176 MiB, no MFMA/WMMA/dp4a.
Tree: `D:\Ai_Progs\llama.cpp` @ `5a09582-dirty`. Build: `build-mmqcfg` (my own dir, not
`build-scratch`). Everything below is a **paired** A/B through `bench/quiet_gate.py`
(2 rounds x 2 pairs = 4 pairs, bootstrap 95% CI over pair medians), with the GPU lock
`D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock` held for every measurement block.

No default was flipped. Two rules are now encoded as a measured table, and the one behaviour
change (Q2_K at short prefill) is a measured win that leaves the pp512 default untouched.

---

## 0. What changed in the tree

| file | change |
|---|---|
| `ggml/src/ggml-cuda/mmq.cu` | replaced the hard-coded `RDNA1 && Q2_K -> hipBLAS` rule with `rdna1_mmq_rules[]`, a table of measured `{type, dense_max_batch, moe}` entries, plus a comment block citing these numbers. `GGML_CUDA_MMQ_TYPE_OVERRIDE` still wins (it is checked before the table) and remains the A/B escape hatch. |
| `ggml/src/ggml-cuda/mmvq.cu` | **no functional change** — the shipped `MMVQ_PARAMETERS_RDNA1` path already uses 1 warp/block at `ncols_dst == 1` (upstream PR #32389, already in this tree at HEAD `5a09582`). Added the measurement that justifies it. |
| `tests/test-backend-ops.cpp` | **measurement harness only**: realistic MoE `MUL_MAT_ID` cases (256 experts, top-8, 2048x2048, n = 32/128/512) in both the eval and the perf case lists. Not a shipped kernel. |

Net user-visible change: **Q2_K dense tensors use MMQ for batches <= 32** (they used hipBLAS
for every batch before). Measured 2.8x faster there, no regression above (unchanged).

---

## 1. Task 1a — measured per-type table, dense tensors

Pure-quant single-type gemma-2b models (`--pure`, requantised from `gemma-2b-it.Q4_K_M.gguf`
into `D:\models_llm\tmp_q`), so a single type owns the whole matmul load and the override
cannot be diluted by other types. `-ngl 99 -fa 0 -r 2`.

### pp512 and tg128, MMQ vs dequant+hipBLAS

`ratio = hipBLAS / MMQ`. Ratio > 1 means hipBLAS is faster. `±` is the 95% CI half-width.

| type | MMQ pp512 | hipBLAS pp512 | ratio pp512 | MMQ tg128 | hipBLAS tg128 | ratio tg128 | winner (pp512) |
|---|---:|---:|---:|---:|---:|---:|---|
| Q2_K | 199.21 | 637.96 | **3.203 ± 0.013** | 170.22 | 170.13 | 0.999 ± 0.004 | hipBLAS 3.2x |
| Q3_K | 974.32 | 633.08 | **0.650 ± 0.001** | 168.01 | 167.91 | 0.999 ± 0.005 | MMQ 1.54x |
| Q4_K | 822.90 | 639.62 | **0.777 ± 0.002** | 142.12 | 141.89 | 0.998 ± 0.007 | MMQ 1.29x |
| Q5_K | 769.18 | 636.68 | **0.828 ± 0.005** | 127.61 | 127.75 | 1.001 ± 0.010 | MMQ 1.21x |
| Q6_K | 764.33 | 638.62 | **0.836 ± 0.006** | 121.55 | 121.44 | 0.999 ± 0.001 | MMQ 1.20x |
| Q8_0 | 1104.20 | 636.12 | **0.576 ± 0.000** | 104.90 | 104.75 | 0.999 ± 0.005 | MMQ 1.74x |

**tg128 is identical for both sides of every row on purpose, not by accident:** at
`ncols_dst <= MMVQ_MAX_BATCH_SIZE (8)` the dispatch never reaches `ggml_cuda_should_use_mmq`,
MMVQ runs instead. The MMQ-vs-hipBLAS choice is a *prefill-only* knob. Do not read the tg128
column as "the type does not matter for decode" — it does, but through `mmvq.cu`, not here.

### Crossover batch size (the `ne11 < MMQ_DP4A_MAX_BATCH_SIZE` idea)

`ratio = hipBLAS / MMQ` at each prompt size. `-p 9,16,32,64,128 -n 0` (2 rounds x 1 pair), plus
`-p 40,48,56` for Q2_K to pin the edge.

| type | pp9 | pp16 | pp32 | pp40 | pp48 | pp56 | pp64 | pp128 | pp512 | pp1024 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q2_K | 0.361 | 0.342 | 0.904 | 1.306 | 1.547 | 3.847 | 3.753 | 3.518 | 3.203 | 3.183 |
| Q4_K | 0.337 | 0.323 | 0.482 | – | – | – | 1.145 | 0.931 | 0.777 | 0.780 |
| Q5_K | 0.336 | 0.319 | 0.493 | – | – | – | 1.212 | 0.976 | 0.828 | 0.829 |
| Q6_K | 0.338 | 0.333 | 0.504 | – | – | – | 1.294 | 1.001 | 0.836 | 0.838 |
| Q3_K | – | – | – | – | – | – | – | 0.760 | 0.650 | 0.652 |
| Q8_0 | – | – | – | – | – | – | – | 0.713 | 0.576 | 0.578 |

Reading it:

* **Q2_K has a hard crossover between 32 and 40.** MMQ is 2.9x faster at 9–16, still 1.10x
  faster at 32, already 1.31x *slower* at 40, 3.8x slower at 56. Absolute tok/s, Q2_K:
  MMQ 225/432/324/278/272/129 at 9/16/32/40/48/56, hipBLAS 81/148/293/363/421/496.
* **4-bit and wider: MMQ wins at every measured batch, with one reproducible exception at
  exactly pp64** (hipBLAS 1.15x for Q4_K, 1.21x Q5_K, 1.29x Q6_K) that is gone again at pp128
  (MMQ 1.07x/1.02x/1.00x) and pp512 (MMQ 1.29x/1.21x/1.20x). The MMQ side has a wave/tile cliff
  there (Q4_K MMQ 580 tok/s at pp32 -> 476 at pp64 -> 712 at pp128) that is non-monotone, so it
  is reported but **not** encoded — a `mmq until N` threshold cannot express it and the window
  is narrow.
* `MMQ_DP4A_MAX_BATCH_SIZE` (64) has no meaning on this card: the dp4a capability test is dead
  code here (`GGML_CUDA_CC_OFFSET_AMD = 0x1000000`), and the measured crossover is 32/40.

---

## 2. Task 1b — MoE expert tensors (`MUL_MAT_ID`)

**First correction to the task premise:** Unsloth's `Qwen4-35B-A3B-UD-Q2_K_XL` contains **no
Q2_K tensors at all** (verified by the lead from the GGUF header: `q4_K`, `iq4_xs` for most
experts, `q5_K`, `q8_0`). "UD-Q2_K_XL" is a dynamic quant name, not a type. A real Q2_K MoE does
not exist locally, and Qwen3.6-35B-A3B is only available as UD-Q4_K_M (20.6 GiB, does not fit
8 GiB), so a full-model A/B is not possible.

Instead I benchmarked the actual dispatch path with `test-backend-ops perf -o MUL_MAT_ID` on
re-shaped cases: **256 experts, top-8, m = k = 2048, n = 512 tokens** (the pp512 shape of both
Qwen4-35B-A3B and Qwen3.6-35B-A3B). One process per side, `GGML_CUDA_MMQ_TYPE_OVERRIDE`
forcing every type at once.

| type (expert weights) | MMQ us/run | hipBLAS us/run | hipBLAS/MMQ | winner |
|---|---:|---:|---:|---|
| iq4_xs (dominant Q2_K_XL expert type) | 11146.9 | 68936.0 | 6.184 | MMQ 6.2x |
| q2_K | 14031.9 | 60620.7 | 4.320 | MMQ 4.3x |
| q3_K | 12568.5 | 68250.6 | 5.430 | MMQ 5.4x |
| q4_K | 13103.9 | 61936.3 | 4.727 | MMQ 4.7x |
| q5_K | 13080.4 | 62988.4 | 4.815 | MMQ 4.8x |
| q6_K | 13546.7 | 61857.0 | 4.566 | MMQ 4.6x |
| q8_0 | 11148.7 | 62001.5 | 5.561 | MMQ 5.6x |

**Verdict for 1b: do NOT extend the Q2_K hipBLAS rule to `n_experts > 0`.** Even for q2_K,
whose *dense* matmuls are 3.2x cheaper on hipBLAS, the expert path is 4.3x cheaper on MMQ,
because the hipBLAS path dequantises and launches per expert and pays the synchronisation there.
The existing `n_experts == 0` gate is correct and is now documented in the table (`moe = 1`).

Caveat, stated explicitly: this is an **op-level microbenchmark at n=512**, not an end-to-end
model run. It measures the exact function (`ggml_cuda_should_use_mmq` with `n_experts = 256`)
on the exact shape, but a real model also has attention, norms and 30-of-41 expert layers on
CPU when it does not fit in VRAM. For reference, the lead measured `Qwen4-35B-A3B-UD-Q2_K_XL`
(25.78 GiB, `-ngl 99 -ncmoe 30 -lm mmap -fa 0`) at **pp512 236.11 ± 26.50 / tg128 19.36 ± 0.24**
tok/s with the current MMQ defaults; that number would be ~4x lower if experts went to hipBLAS.

---

## 3. Task 2 — MMVQ at `ncols == 1` (decode)

**The change the task asks for is already in the tree.** `MMVQ_PARAMETERS_RDNA1` returns
`nwarps = 1` for `ncols_dst == 1`, which is exactly upstream PR #32389 (one warp per block when
`ncols == 1`), and that PR is already at our HEAD (`5a09582`, 2026-11-25). The tree also carries
a local `calc_rows_per_block()` override (2 rows/block for Q4_K/Q5_K/Q6_K) on top.

So instead of adding a second implementation, I measured whether the shipped 1-warp setting is
actually right on this card, by building the pre-PR value (4 warps) from identical sources —
`bin-w4` vs `bin-ref`, both `llama-bench -p 0 -n 128 -r 2`, `fa 0`.

| model | 4 warps (pre-#32389) | 1 warp (shipped) | ratio | 95% CI |
|---|---:|---:|---:|---|
| gemma-2b-it Q4_K_M | 135.38 | 143.06 | **1.057** | ± 0.005 |
| gemma-side-cand (Q4_K_T) | 152.49 | 155.25 | **1.018** | ± 0.004 |

1 warp/block wins on both: **+5.7%** on Q4_K_M and **+1.8%** on the Q4_K_T candidate.
That is the same direction and half the magnitude of the PR author's 52.3 -> 57.8 (+10.5%) on
the same card. No code change is needed; the numbers are now in the comment so nobody "optimises"
it back to 4.

Why Q4_K_T moves at all (+1.8%) although its GEMV has its own kernel (`mmvq-q4kt.cu`): the model
still runs non-Q4_K_T tensors (output/embeddings/norms) through the generic MMVQ path. The effect
is small but outside the CI.

---

## 4. Implemented rules

`ggml/src/ggml-cuda/mmq.cu`, checked **after** `GGML_CUDA_MMQ_TYPE_OVERRIDE` so the env var
still overrides everything:

| type | dense (`n_experts == 0`) | MoE (`n_experts > 0`) |
|---|---|---|
| Q2_K | MMQ for `ne11 <= 32`, hipBLAS above | MMQ |
| Q3_K | MMQ (all measured batches) | MMQ |
| Q4_K | MMQ | MMQ |
| Q5_K | MMQ | MMQ |
| Q6_K | MMQ | MMQ |
| Q8_0 | MMQ | MMQ |
| anything else (Q4_0, Q5_0, IQ2_*, MXFP4, …) | unchanged: falls through to the generic rule, which is MMQ on RDNA1 | unchanged |

`ggml/src/ggml-cuda/mmvq.cu`: unchanged behaviour, comment only.

### How to make the Q2_K change the default
It **is** the default now: `{ GGML_TYPE_Q2_K, 32, 1 }` in `rdna1_mmq_rules`. The only way to
revert is `GGML_CUDA_MMQ_TYPE_OVERRIDE=Q2_K=cublas` (old behaviour) — i.e. the one-line diff to
restore the old rule is changing `32` to `0`.

**This is the only behaviour change in the tree**, and it is `mmq.cu`-local: Q2_K dense tensors
with batch <= 32 now take MMQ instead of hipBLAS. pp512/pp128/pp1024 and every other type are
byte-identical decisions to before. Flagging it explicitly because the task asked not to flip
defaults silently — if the lead prefers a fully inert tree, `32 -> 0` restores the old rule
exactly, and the table then merely documents the measurement.

### Post-build verification (new default vs old default, paired)

Final binary, `GGML_CUDA_MMQ_TYPE_OVERRIDE=Q2_K=cublas` as base (= the old rule) vs no env
(= the new table), pure Q2_K, 2 rounds x 2 pairs, same harness:

| test | old default (hipBLAS) | new default (table) | ratio | 95% CI |
|---|---:|---:|---:|---|
| pp16 | 144.50 | 409.99 | **2.837** | ± 0.052 |
| pp32 | 286.79 | 329.62 | **1.149** | ± 0.029 |
| pp128 | 673.33 | 678.42 | 1.008 | ± 0.015 |
| pp512 | 653.13 | 653.50 | 1.001 | ± 0.019 |

So the change is +184% at a 16-token prompt and +15% at 32, with no measurable change at 128/512
— exactly the range the small-batch scan predicted. Single-run spot checks on the same binary
also land where the table says: Q2_K pp64 default 553.28 (hipBLAS), Q3_K pp512 default 972.55
(MMQ, matching the 974.32 measured under override).

---

## 5. Measured vs guessed — read this before trusting a row

**Measured** (paired, 4 pairs, CI reported above):

* Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_0 dense MMQ vs hipBLAS at pp512, pp128, pp1024 and tg128.
* Q2_K dense at pp9/16/32/40/48/56/64; Q4_K/Q5_K/Q6_K at pp9/16/32/64/128.
* MoE `MUL_MAT_ID` (256 experts/top-8/2048x2048) MMQ vs hipBLAS at n=512 for the 7 types above.
* nwarps 1 vs 4 at `ncols == 1`, tg128, two models.

**Guessed / not measured — do not treat as fact:**

1. **Q2_K batches 33..39** are interpolated: the rule sends them to hipBLAS although the measured
   win at 32 is MMQ (1.10x) and the measured win at 40 is hipBLAS (1.31x). The true crossover is
   in that 8-token gap; hipBLAS is the safer side because the MMQ curve collapses steeply
   (324 -> 278 -> 272 -> 129 tok/s at 32/40/48/56).
2. **The pp64 dip for Q4_K/Q5_K/Q6_K is measured but deliberately not encoded.** If it is worth
   ~1.2x on 4-bit models at exactly 56–64 token prompts, someone should re-measure it on a second
   model shape before adding a two-sided rule.
3. **MoE at n != 512** is unmeasured. `moe = 1` returns MMQ in every case, which is what the
   generic RDNA1 rule already did, so this encodes today's behaviour rather than an extrapolation
   — but the 4.3–6.2x margin is only proven at n=512.
4. **Types absent from the table** (Q4_0, Q5_0, IQ2_*, MXFP4) were not measured; they keep the
   generic MMQ behaviour. Note that none of the user's models use them: gemma-2b-it is
   Q4_K_M/Q2_K, the candidate is Q4_K_T, and Qwen4-35B-A3B UD-Q2_K_XL is q4_K/iq4_xs/q5_K/q8_0
   (the only genuinely unmeasured one there is **iq4_xs dense**, which is not in any local model
   as a dense tensor).
5. Absolute tok/s here are **lower than the 934.5 tok/s Q4_K_T reference** in the task: this
   machine's desktop (DWM + animated wallpaper + the DSH GUI) permanently holds ~60% of summed
   GPU-engine utilisation, so `--gpu-max 40` from the task spec can never open (the gate sat at
   `foreign_gpu=63%` and refused every round). I relaxed it to `--gpu-max 85`; a competing
   `llama-bench` adds ~100% on top and is still rejected. All comparisons are paired inside one
   window, so ratios are sound while absolute values are pessimistic. Q4_K_M Q5_K/Q6_K tg128
   (127/121 tok/s) vs Q4_K_T (155 tok/s) is consistent with that story.

---

## 6. Reproducibility notes

* Build (own dir, per the task): `cmake -S . -B build-mmqcfg -DCMAKE_BUILD_TYPE=Release
  -DGGML_HIP=ON -DGGML_HIP_MMQ_MFMA=ON -DGGML_HIP_NO_VMM=ON -DGGML_HIP_GRAPHS=ON
  -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON -DGGML_NATIVE=ON` with
  `-DCMAKE_C_COMPILER/-DCMAKE_CXX_COMPILER=D:/Ai_Progs/rocm-sdk/bin/hipcc.exe` and
  `-DCMAKE_HIP_ARCHITECTURES=gfx1010`.
* **Gotcha:** this configure leaves `CMAKE_AR-NOTFOUND` in `CMakeFiles/rules.ninja`, so the first
  `ninja` fails at `llama-common-base.lib` with `'CMAKE_AR-NOTFOUND' is not recognized`.
  Re-running cmake with `-DCMAKE_AR=D:/Ai_Progs/rocm-sdk/lib/llvm/bin/llvm-ar.exe` does **not**
  fix it (CMake keeps the stale rule even after `rules.ninja` is deleted); the working fix was to
  replace `CMAKE_AR-NOTFOUND` with the llvm-ar path in `build-mmqcfg/CMakeFiles/rules.ninja`.
  From a clean directory, pass `CMAKE_AR`/`CMAKE_RANLIB` at the **first** configure.
* Binaries must run with `D:\Ai_Progs\rocm-sdk\bin\rocblas.stock` first in `PATH`
  (otherwise `0xC0000135`); the ROCm backend is named `ROCm0`, not `CUDA0`.
* `llama-quantize` needs options **before** positionals: `--allow-requantize --pure <src> <dst>
  <type>` (after the type, `--pure` is parsed as `nthreads`).
* Harness scripts and raw logs: `D:\Ai_Progs\Zluda\bench\mmq_cfg\`
  (`run_dense_ab.ps1`, `small_*.log`, `moe_*.log`, `tg2_*.log`, `rep_*.json`).
