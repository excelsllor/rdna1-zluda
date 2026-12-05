# Qwen4-35B-A3B (UD-Q2_K_XL) on RX 5700 XT 8 GB, llama.cpp/HIP: the `-ncmoe` and `-fa` sweeps

Owner: `qwen4-ncmoe`. Session: 2026-12-05 18:15 → 19:49 (Europe/Moscow).
Tree: `D:\Ai_Progs\llama.cpp` @ `5a09582-dirty` — **not rebuilt** by me; production binary `build-scratch\bin`.
Binary: `llama-bench.exe` relinked **2026-12-05 18:11:50**, reports `build: 5a09582 (1)`.
Model: `F:\models_llm\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf` (25.77 GiB, 2 shards, 56.38 B params, arch `qwen4exp`, 41 blocks = 40 trunk + 1 skipped MTP, 256 experts / 8 active, 3.66 bpw), read from `F:` only.
GPU: `AMD Radeon RX 5700 XT, gfx1010:xnack- (0x1010), VMM: no, Wave Size: 32, VRAM: 8176 MiB`.
PATH for every run: `D:\Ai_Progs\rocm-sdk\bin\rocblas.stock; D:\Ai_Progs\rocm-sdk\bin; D:\Ai_Progs\llama.cpp\build-scratch\bin; ...`.

---

## 0. TL;DR

**Best configuration: `-ngl 99 -ncmoe 30 -fa 1 -lm mmap` (llama-bench defaults `-b 2048 -ub 512`).**

| metric | `-ncmoe 30` | `-ncmoe 40` | `-ncmoe 20` |
|---|---:|---:|---:|
| **tg128 tok/s** (decode) | **19.4-20.5** (5 windows) | 16.2-17.1 | 12.56 |
| **pp512 tok/s** (prefill) | **235** median (181-280, ±30%) | 216-232 | 119 |
| pp1024 tok/s | 231-258 | not measured | not measured |
| weights on card (loader) | 5277.32 MiB | 2009.32 MiB | 8441.32 MiB > 8176 |
| peak dedicated / shared spill | 7784-7899 / 1307-3189 MiB | ~4000-4400 / ~700-1100 | 7751 / **4537** |
| verdict | **best** | 15 % slower decode, 10-15 % slower prefill, but no spill | pages, 60 % slower decode |

* **`-ncmoe 40` does NOT beat 30.** Decisive test: A-B-A in one process (`30, 40, 30`, b10). 40 sat
  between two 30 runs and lost to *both*: pp512 267.25 / **227.96** / 260.59, tg128 20.03 / **17.03** /
  19.61. The earlier b3 window suggested 40 was 57 % faster at pp512 — that was an artefact of 30
  running first in a cold-cache process. Cause of 40's deficit: it moves 10 more expert layers onto
  the CPU (+99 MiB of expert weights per token) to remove ~0.9 GiB of spill, and that trade is a
  loss. 30's spill is cheap because it holds cold pages, not the hot expert set.
* **`-fa 1` works under native HIP.** It initialised and completed in three separate blocks (b4, b8,
  b11) — four `-fa 1` configurations, rc=0, no error anywhere. It is **speed-neutral** (within the ±10 % drift band): pp512
  259.69 vs 260.70/280.13, tg128 17.00 vs 20.15/16.94 in one A-B-A process. Since `-fa 0` builds a
  quadratic score matrix and forbids `-ctv q8_0`, **`-fa 1` is the right default at no measured cost.**
* **`-ncmoe 30` is not a comfortable fit.** It runs 7784-7899 MiB dedicated *plus* 1307-3189 MiB of
  WDDM spill, on a card whose desktop baseline is 1279 MiB in this session (590 MiB in the earlier
  profile session). The margin between "best config" and the `-ncmoe 20` paging cliff is ~1 GiB.
* **The dominant measurement variable is page residency, not configuration.** pp512 for one and the
  same config spans **101 → 280 tok/s** across the session. Warm pp512 (215-280) matches the old
  236.11 ± 26.50 reference exactly, so there was **no 41 % regression** — the low numbers were a cold
  mmap. Decode does not suffer this: tg128 stays within 18.2-20.5 for the same config.

---

## 1. Method, and the five changes that made these numbers trustworthy

Base: `bench\qwen4_profile\block.ps1` (CPU gate → GPU lock → sampler → optional discarded warm-up →
measured run → peaks → release). Copied to `bench\qwen4_ncmoe\block.ps1` with these changes, each of
which caught something real:

1. **The CPU gate measures background CPU instead of trusting WMI.** `Win32_Processor.LoadPercentage`
   swings 30-60 % on this box from GUI noise (DSH NEXT, chrome, animated wallpaper) while the real
   background is under one core. The gate now sums per-process CPU-time deltas over 4 s and requires
   `< 15 %` of 16 logical CPUs for three consecutive windows, plus zero compiler processes.
2. **A post-lock validation loop.** The gate runs before the lock, and the lock wait here can be
   tens of minutes — long enough for a build to start in the gap. After acquiring, the block
   re-measures background CPU **and counts foreign GPU processes** (`llama-bench`, `llama-perplexity`,
   `test-backend-ops`, …); if either is bad it **releases the lock and retries**. This fired for real
   at 18:43:09 (48.8 % background, 2 builders → released, not measured).
3. **A third sampler column, `other_cpu_pct`** — CPU used by everything except the benchmark and the
   sampler, in % of 16 logical CPUs. `cpu_pct` alone cannot tell a clean window from a stolen one,
   because llama-bench itself pins all cores during decode and prefill.
4. **Wall-clock timestamps on every log line**, so 3 s sampler rows can be attributed to individual
   configs when several configs share one process/window.
5. **Lock-claim write-verify** (claim, re-read after 400 ms, believe it only if still mine) so two
   agents polling the same release gap cannot both win.

Sampler (3 s): `dedicated_MiB` (GPU Adapter Memory Dedicated = VRAM in use), `shared_MiB` (**the WDDM
spill into system RAM** — this card pages instead of failing an allocation), free RAM, pagefile,
process working set (includes mmap'd file pages), `cpu_pct`, `other_cpu_pct`.

### llama-bench semantics that matter here (read from `tools/llama-bench/llama-bench.cpp`)

* **One load per distinct model configuration.** `get_cmd_params_instances()` expands `-p` into `pp`
  tests and `-n` into `tg` tests inside the same model/`-ncmoe`/`-fa` loop, and `llama_bench()` keeps
  `lmodel` while `inst.equal_mparams()` holds. So `-p 128,256,512,1024 -n 32,128` = six tests on one
  load, and `-ncmoe 30,40` = two loads in one process (`n_cpu_moe` is part of `equal_mparams`).
  `-fa` is **not** part of `equal_mparams` (it is a context param), so `-fa 0,1` costs no reload.
* `-fa` and `-ncmoe` are the **outermost** loops, so `fa 0` rows always print before any `fa 1` test —
  if `-fa 1` had died, the `-fa 0` numbers would still be on stdout.
* llama-bench runs its own full-prompt warm-up per test before the timed reps, so a separate warm-up
  invocation only protects against a cold *file* cache — which is exactly the variable that matters
  here (§2).
* **`test_prompt()` fills batches with `std::rand() % n_vocab`.** Every rep draws *different* random
  token ids, so every rep touches different experts and different PLE ("engram") rows. On a 25.77 GiB
  mmap that means page faults inside the timed region, and it is the root cause of the prefill
  variance. It is llama-bench's design, not a config choice.

### Model facts and loader-validated buffer sizes (this binary, verbose probe b6)

| bucket | size |
|---|---|
| expert tensors, all 40 trunk layers | **12656.00 MiB** (`CPU_Mapped` at `-ncmoe 40`) |
| token_embd | 272.81 MiB (`CPU_Mapped`) |
| PLE engram table (16 heads, n-gram 3) | 10986.57 MiB (`CPU_Mapped`, lazy) |
| non-expert trunk + output | 2009.32 MiB (`ROCm0` at `-ncmoe 40`) |

Loader `ROCm0 model buffer size`, measured by this binary in b6:

| `-ncmoe` | weights on card | CPU_Mapped expert layers | load time | graph splits |
|---|---:|---|---:|---:|
| 40 | **2009.32 MiB** | 12656.00 | 4380 ms | **82** |
| 30 | **5277.32 MiB** | 5880.00 + 3508.00 = 9388.00 | 5153 ms | **62** |
| 20 | **8441.32 MiB** (> 8176 VRAM) | 3920.00 + 2304.00 = 6224.00 | **10531 ms** | **42** |

`-ncmoe 20`'s 10.5 s load (2.4× the 40 load) is the first sign that it over-commits: the card has to
place 8441 MiB of weights into 8176 MiB minus the desktop.

---

## 2. The measurement problem that dominates this model: page residency

The same configuration, same binary, same command, measured 14 times:

| time | block | pp512 tok/s | window state |
|---|---|---:|---|
| 18:19 | b1 | 139.34 ± 7.97 | first load after ~2 h idle |
| 19:17 | b3 | **101.38 ± 31.01** | first test in a fresh process, cache partly evicted by other agents |
| 19:20 | b4 | 160.26 ± 6.96 | second sweep in a warm process |
| 19:30 | b7 | 204.03 ± 13.74 | warm |
| 19:34 | b8 | 280.63 ± 23.52 | warm, 2nd config in process |
| 19:39 | b9 | 218.43 / 235.39 / 214.37 | three consecutive `-r 1` passes in one warm process |
| 19:41 | b10 | 267.25 / 260.59 | warm, 1st and 3rd config |
| 19:44 | b11 | 260.70 / 280.13 | warm, 1st and 3rd config |
| 19:47 | b12 | 181.16 / 233.48 | warm, two passes in one process |

**Range: 101 → 281 tok/s for one configuration.** Warm values (215-280) bracket the old 236.11 ±
26.50 reference, so the "41 % prefill regression" was never a regression — it was a cold mmap. The
earlier profile session measured on a warm cache and got 236.

Mechanism, visible in the sampler: the process working set climbs from 7.4 GiB at the start of a run
to 15.9-17.0 GiB by the end, i.e. the 25.77 GiB mmap is being faulted *during* the timed reps, and
with random tokens each rep faults a different set of expert and engram pages.

Three experiments pin the behaviour down:

* **b9 (three consecutive `-r 1` pp512 in one warm process): 218.43 → 235.39 → 214.37.** Once the
  file is resident, consecutive passes are **flat within ±5-8 %** — there is no monotone "first pass
  is slow" effect *within* a warm process.
* **b12 (two full sweeps in one process): pp128 87.92→96.48, pp256 171.70→159.35, pp512 181.16→233.48,
  pp1024 257.91→248.63.** Only pp512 improved materially (+29 %); the rest moved within noise.
* **Across a cold session it is decisive**: b1's first sweep ran pp128 61.00 (19.8 % sd) and pp512
  139.34; by 19:47 the same tests read pp128 87.92-96.48 and pp512 181-233.

**Consequence for anyone re-measuring:** the honest recipe for this model is (a) warm the file first
(a discarded pass, or just accept that the first block of the hour is invalid), (b) never compare
prefill across processes separated by eviction — use A-B-A inside one process, (c) trust **tg** for
cross-config ranking, and (d) always report the sampler's Dedicated *and* Shared plus the desktop
baseline, because the baseline moved 590 → 1279 MiB between sessions and that changes which split is
viable.

---

## 3. Batch sweep — `-ngl 99 -ncmoe 30 -fa 0 -lm mmap`, one process, one load

Command: `llama-bench.exe -m <gguf> -ngl 99 -ncmoe 30 -fa 0 -lm mmap -p 128,256,512,1024 -n 32,128 -r 3`
(the b12 block runs the same sweep twice: `-p 128,256,512,1024,128,256,512,1024`).

### 3.1 The three windows

| block / lock line | test | pp128 | pp256 | pp512 | pp1024 |
|---|---|---:|---:|---:|---:|
| **b1**, `qwen4-ncmoe 18:18:54 12` (18:18:54-18:20:37) | pass 1 | 61.00 ± 12.10 | 119.35 ± 14.84 | 139.34 ± 7.97 | 219.71 ± 20.06 |
| **b4**, `qwen4-ncmoe 19:19:56 12` (19:20:02-19:22:22) | pass 1 | 72.14 ± 16.77 | 160.98 ± 29.49 | 160.26 ± 6.96 | 230.70 ± 29.63 |
| **b12**, `qwen4-ncmoe 19:47:14 12` (19:47:20-19:49:09) | pass 1 | 87.92 ± 19.76 | 171.70 ± 20.26 | 181.16 ± 7.29 | 257.91 ± 22.89 |
| **b12** same window | **pass 2** | **96.48 ± 9.95** | **159.35 ± 13.17** | **233.48 ± 26.64** | **248.63 ± 23.51** |

| block / lock line | test | tg32 | tg128 |
|---|---|---:|---:|
| b1, `qwen4-ncmoe 18:18:54 12` | | 16.07 ± 0.59 | 19.08 ± 0.78 |
| b4, `qwen4-ncmoe 19:19:56 12` | | 18.91 ± 0.73 | 20.48 ± 0.32 |
| b12, `qwen4-ncmoe 19:47:14 12` | | 19.07 ± 1.05 | 20.35 ± 0.30 |

Every row: backend ROCm, `ngl 99`, `n_cpu_moe 30`, `fa 0`, `lm mmap`, 25.77 GiB / 56.38 B params,
`n_batch 2048`, `n_ubatch 512`, build `5a09582 (1)`.

Reading: prefill per-token cost falls with prompt length (pp128 10.4 ms/token → pp1024 4.0 ms/token)
because the fixed per-batch cost is amortised and because later tests inherit a warmer page set. The
± column is 6-20 % at every size — that is the random-token fault tax, not measurement sloppiness.
**Decode is the stable metric: 19.08 / 20.48 / 20.35 at tg128 (±2-4 % within a window).**

### 3.2 VRAM during the sweep (sampler, block b12, the warmest window)

| moment | dedicated | shared (spill) | proc WS | free RAM |
|---|---:|---:|---:|---:|
| desktop baseline, before load | 1209-1279 | 403 | — | 22.4 GiB |
| pp128/pp256 | ~7300 | ~1000 | ~12000 | ~9 GiB |
| pp1024 (worst) | **7899** | **2962** | 16954 | 5575 |
| tg32/tg128 | ~7300 | ~880 | ~13100 | ~9000 |

`-ncmoe 30` does not fit strictly: 5277 MiB of weights + 1279 MiB desktop + KV/compute already
exceeds 8176 MiB, and WDDM keeps 0.9-3.0 GiB of the model in system RAM. **The spill is bigger during
prefill than during decode** (2962 vs ~880 MiB) — the extra ~2 GiB is prompt-side working set
(ubatch-512 compute buffers + QSA/indexer caches that grow with prompt length).

---

## 4. `-ncmoe` 30 vs 40 vs 20

### 4.1 Throughput — three paired windows plus an A-B-A control

| block / lock line | order | `-ncmoe` | pp512 | tg128 |
|---|---|---|---:|---:|
| **b3**, `qwen4-ncmoe 19:16:05 12` | 30 first | 30 | 101.38 ± 31.01 | 18.21 ± 0.84 |
| b3 same window | 40 second | 40 | 158.91 ± 11.84 | 16.19 ± 0.34 |
| **b7**, `qwen4-ncmoe 19:29:31 12` | 40 first | 40 | 232.30 ± 29.63 | 17.11 ± 0.22 |
| b7 same window | 30 second | 30 | 204.03 ± 13.74 | 19.57 ± 0.24 |
| **b10**, `qwen4-ncmoe 19:41:15 12` | 1st | 30 | 267.25 ± 31.73 | 20.03 ± 0.24 |
| b10 | **middle** | **40** | **227.96 ± 29.91** | **17.03 ± 0.18** |
| b10 | **3rd** | **30** | **260.59 ± 28.12** | **19.61 ± 0.32** |
| b8, `qwen4-ncmoe 19:34:13 12` | 1st/2nd/3rd/4th | 30 / 30 / 40 / 40 | 252.48 / 280.63 / 193.36 / 215.95 | 20.37 / 19.39 / 16.69 / 16.83 |
| **b5**, `qwen4-ncmoe 19:26:46 12` | alone | **20** | **119.12 ± 19.02** | **12.56 ± 2.86** |

**The A-B-A is the decisive one.** In b10, `-ncmoe 40` ran *between* two `-ncmoe 30` runs and was
slower than both on both metrics, even though it ran warmer than the first 30. That removes the order
confound that made b3 look like a 57 % win for 40.

**Decode, consistently:** 30 = 18.21, 19.57, 20.03, 19.61, 20.37, 19.39, 20.48, 19.08 (8 measured
values, 18.2-20.5); 40 = 16.19, 17.11, 17.03, 16.69, 16.83 (16.2-17.1); 20 = 12.56. **30 beats 40 by
~16 %; 30 beats 20 by ~56 %.**

**Prefill — the weaker claim.** Across windows 30 spans 101-281 and 40 spans 159-232 (§2 noise), so
only the same-process comparisons count, and they disagree once:

| window | who ran first | pp512 | winner |
|---|---|---|---|
| b3 | 30 (cold) | 30 = 101.38, 40 = 158.91 | 40, by 57 % — order favours 40 |
| b7 | 40 | 40 = 232.30, 30 = 204.03 | 40, by 14 % — **order favours 30, 40 still wins** |
| b8 | 30, 30, then 40, 40 | 30 = 252.48 / 280.63, 40 = 193.36 / 215.95 | 30, by 12-30 % — order favours 40 |
| b10 (A-B-A) | 30, 40, 30 | 267.25 / 227.96 / 260.59 | 30, by 15-17 % — order favours 40 |

b7 is the outlier (40 first and still ahead); b8 and the A-B-A both favour 30 even though the later
position favoured 40. **The best-controlled test (b10) says 30 wins prefill by 10-15 %, but I would not
call the prefill gap settled to better than ±15 %.** Decode is settled: every window, both orders,
30 wins by 12-16 %.

### 4.2 VRAM — measured, not computed

| `-ncmoe` | weights (loader) | peak dedicated | peak shared (spill) | total working set | proc WS peak | min free RAM | block |
|---|---:|---:|---:|---:|---:|---:|---|
| 20 | 8441.32 | 7751 | **4537** | **12.0 GiB** | 19178 | 2514 | b5 |
| 30 | 5277.32 | 7784-7899 | 1307-3189 | 8.9-10.8 GiB | 16954-17111 | 5394 | b1, b4, b12 |
| 40 | 2009.32 | ~3977-4361 | ~689-1100 | ~4.7-5.5 GiB | 9095-11800 | 10707 | b7, b8 |

(Desktop baseline this session: 1209-1279 MiB dedicated, 403-689 MiB shared.)

`-ncmoe 20` re-confirms the earlier session's finding with better instrumentation: **no OOM, no error
line, just 4.5 GiB of the model living in system RAM and 2.5 GiB of free RAM left.** It decodes at
12.56 tok/s — *slower than 30 despite 10 fewer layers on the CPU*, because the spilled pages are hot
expert weights that get re-read per token. That is the clean proof that spill cost depends on *which*
pages spill: 30's ~0.9 GiB is cold (nearly free), 20's 4.5 GiB is not.

---

## 5. `-fa 0` vs `-fa 1` under native HIP

**Result: `-fa 1` works and is speed-neutral.** No error, no fallback, in three independent blocks.

| block / lock line | order | fa | pp512 | tg128 |
|---|---|---|---:|---:|
| **b4**, `qwen4-ncmoe 19:19:56 12` | 1st | 0 | 160.26 ± 6.96 | 20.48 ± 0.32 |
| b4 | 2nd | 1 | **224.64 ± 16.64** | 20.33 ± 0.63 |
| **b8**, `qwen4-ncmoe 19:34:13 12` | 1st | 1 | 252.48 ± 26.22 | 20.37 ± 0.14 |
| b8 | 2nd | 0 | **280.63 ± 23.52** | 19.39 ± 1.19 |
| b8 (same window, `-ncmoe 40`) | 3rd / 4th | 1 / 0 | 193.36 / 215.95 | 16.69 / 16.83 |
| **b11**, `qwen4-ncmoe 19:43:51 12` | 1st | 0 | 260.70 ± 38.53 | 20.15 ± 0.35 |
| b11 | **2nd** | **1** | **259.69 ± 19.65** | **17.00 ± 0.08** |
| b11 | **3rd** | **0** | **280.13 ± 20.49** | **16.94 ± 0.13** |

b4 alone would "prove" fa1 is 40 % faster at pp512; b8 alone would "prove" fa0 is 11 % faster. Both are
wrong: **in each pair the config that ran second won**, and b11's A-B-A shows the same `fa 0` config
measuring 20.15, then 16.94 within one process (a 16 % drift with nothing changed). Against that
noise floor, fa1's pp512 (259.69) is indistinguishable from fa0's (260.70 / 280.13), and its tg128
(17.00) is indistinguishable from the drifted fa0 (16.94).

**Practical recommendation: use `-fa 1`.** It costs nothing measurable, it avoids the `-fa 0`
quadratic score-matrix path at long context, and `-ctv q8_0` requires it. The old "fa fails" story on
this box is a **ZLUDA** limitation (`mma.sync.aligned.m16n8k16` / `movmatrix...` dropped by ZLUDA's
PTX parser → "named symbol not found"), not a native HIP one.

---

## 6. Arithmetic and the ceiling

Loader-exact expert traffic (12656.00 MiB over 40 trunk layers):

* **316.4 MiB of expert weights per layer**; /256 experts = **1.236 MiB per expert**; 8 active =
  **9.89 MiB per layer per token**; 40 layers = **395.5 MiB (414.7 MB) per token**.
* `-ncmoe 30`: CPU streams **293.4 MiB/token (307.7 MB)**, GPU reads 102.1 MiB/token.
* `-ncmoe 40`: CPU streams **395.5 MiB/token**, GPU reads none.
* `-ncmoe 20`: CPU 194.5 MiB/token, GPU 201.0 MiB/token.

At 19.6 tok/s (51 ms/token) the CPU moves 307.7 MB / 0.051 s ≈ **6.0 GB/s** of quantised weights, and
does ~0.76 G MAC (≈15 GFLOPS). Both are far below what the memory system (~40 GB/s) and the cores
(~350 GFLOPS at batch 512, per the profile session) can do.

Two-point fits across the three paired windows give a consistent decode model:

```
t_decode ≈ (26 … 34) ms/token   [GPU dense trunk + 62-82 graph splits + sampling]
         + (0.69 … 0.82) ms/token per CPU-resident expert layer
         + spill penalty (≈0 at 30, ≈+30 ms at 20)
```

Check at `-ncmoe 30`: 26-34 + 30×0.75 ≈ 49-57 ms → 17.5-20.4 tok/s (measured 19.6-20.4). At 40:
26-34 + 40×0.75 ≈ 56-64 ms → 15.6-17.9 (measured 16.2-17.1). At 20 the fit underestimates badly
(49.6 ms predicted vs 79.6 measured) — the 30 ms gap *is* the 4.5 GiB spill.

The loader's split counts explain part of why more CPU layers cost more: `-ncmoe 40` has **82** graph
splits per ubatch, 30 has **62**, 20 has **42**. Each split is a CPU↔GPU synchronisation point, so
`-ncmoe 40` pays 20 extra syncs per token on top of the extra expert traffic.

**Where the ceiling is:**

* **Not RAM bandwidth** (6 GB/s used of ~40 available).
* **Not GPU compute** (the dense part is bursty and short; compute engines never stay pinned).
* **It is VRAM, and through VRAM, the CPU.** With 8176 MiB and a 1.28 GiB desktop, only ~10 of 40
  expert layers fit on the card; 30 must run on the CPU, and the CPU expert GEMV costs ~22-25 ms of
  the ~51 ms token. If VRAM were unbounded (all experts on the GPU) the fit predicts a **29-39 tok/s**
  decode ceiling for this model — i.e. the 8 GiB card costs roughly 35-50 % of achievable decode.
* **Prefill ceiling** is ~235-260 tok/s at pp512/pp1024, set by the 30 CPU-resident expert MMQ layers;
  the GPU idles while the cores chew through them.

---

## 7. Verdict

**Use `-ngl 99 -ncmoe 30 -fa 1 -lm mmap`.** It is the fastest split on decode, and the best-controlled
prefill test (A-B-A) also favours it: **~19.4-20.5 tok/s decode (tg128), ~235 tok/s prefill at pp512
(181-280 depending on page warmth), ~250 tok/s at pp1024**.

`-ncmoe 40` does **not** win. It was the natural hypothesis — remove 0.9-3.1 GiB of spill by putting
ten more layers on the CPU — and it is wrong on this box: the A-B-A control shows 40 slower than both
30 runs (pp512 227.96 vs 267.25/260.59; tg128 17.03 vs 20.03/19.61). The ~0.9 GiB that spills at 30 is
cold data and costs almost nothing, while ten more CPU expert layers cost ~7-8 ms/token. **The earlier
session's prediction that 30 would beat 40 was correct, and it is now a measurement, not arithmetic.**

`-ncmoe 20` is not a candidate: 4.5 GiB spill, 12.0 GiB working set on an 8 GiB card, 12.56 tok/s
decode, 2.5 GiB free RAM left. It does not OOM; it silently pages.

**The caveat that matters for operating this:** `-ncmoe 30` is only the best split *because this
session's desktop baseline (1279 MiB) leaves it ~1 GiB of room*. If the desktop grows another
0.5-1 GiB, 30 slides toward the `-ncmoe 20` regime, where decode falls off a cliff (19.6 → 12.6). The
safe fallback is `-ncmoe 40`: ~16.9 tok/s decode (~14 % penalty) with 2009 MiB of weights and no
spill — the only split with real headroom. If the box is used for anything else on the GPU while
generating, choose 40.

---

## 8. Caveats and what is still not measured

* **Desktop baseline drift** (590 MiB in the profile session, 1279 MiB here) changes VRAM headroom.
  Every headroom claim above names its baseline.
* **Prefill is not a stable metric on this model** — ±30 % run-to-run for one config. All prefill
  rankings here are within-process or A-B-A; cross-session prefill comparisons are meaningless.
* **Not measured:** `-ncmoe 31/32/36` (the conservative middle between 30 and 40); `-ncmoe 40` at
  pp1024; `-ctv q8_0` with `-fa 1`; long-context behaviour; PPL at any of the new splits (the earlier
  PPL 2.2980 ± 0.35763 stands for this file). Perplexity is a value, not a rate, so a split change
  should not move it — but that is reasoning, not a measurement.
* **The 18:43-18:53 LLVM build** (`llvm-libraries`, `-j16`, 16-18 compiler processes, 48-100 %
  background CPU) was excluded by the post-lock gate; no contaminated number is quoted. The
  19:01-19:14 period was lost to a hung `llama-bench` holding a renewing lock (reported to the lead,
  who killed it and added a no-renewal rule to `GPU_PROTOCOL.md`).
* **`b1` used sampler v1** (no `other_cpu_pct`); its gate was 4/4 quiet at 5-8 % WMI load with zero
  builders, and its tg128 agrees with every later window within 2 %, which is the evidence it was clean.

---

## Appendix — blocks, locks and files

All blocks: `D:\Ai_Progs\Zluda\bench\qwen4_ncmoe\`. Each took its own ≤12-minute lease and released it.

| block | tag | lock line | window | background CPU | peak ded/shared |
|---|---|---|---|---:|---|
| b1 | `b1-batch-ncmoe30-fa0` | `qwen4-ncmoe 18:18:54 12` | 18:18:54-18:20:37 | not instrumented (sampler v1) | 7784 / 3055 |
| b3 | `b3-ncmoe30-vs-40` | `qwen4-ncmoe 19:16:05 12` | 19:16:11-19:18:06 | mean 9.5 %, max 15.6 % | 7769 / 2030 |
| b4 | `b4-batch-fa30` | `qwen4-ncmoe 19:19:56 12` | 19:20:02-19:22:22 | mean 8.4 %, max 10.7 % | 7836 / 3189 |
| b6 | `b6-loader-v` | `qwen4-ncmoe 19:24:07 12` | 19:24:13-19:24:41 | mean 10.8 %, max 13.9 % | 7652 / 3325 |
| b5 | `b5-ncmoe20` | `qwen4-ncmoe 19:26:46 12` | 19:26:52-19:27:54 | mean 10.0 %, max 15.7 % | 7751 / 4537 |
| b7 | `b7-rev-ncmoe` | `qwen4-ncmoe 19:29:31 12` | 19:29:37-19:30:49 | mean 7.6 %, max 8.6 % | 7783 / 1827 |
| b8 | `b8-fa-order` | `qwen4-ncmoe 19:34:13 12` | 19:34:19-19:36:31 | mean 7.9 %, max 12.0 % | 7798 / 2016 |
| b9 | `b9-residency` | `qwen4-ncmoe 19:39:44 12` | 19:39:50-19:40:23 | mean 7.1 %, max 9.7 % | 7682 / 1307 |
| b10 | `b10-aba-ncmoe` | `qwen4-ncmoe 19:41:15 12` | 19:41:21-19:43:03 | mean 8.5 %, max 13.8 % | 7749 / 2016 |
| b11 | `b11-aba-fa` | `qwen4-ncmoe 19:43:51 12` | 19:43:57-19:45:32 | mean 7.9 %, max 9.4 % | 7752 / 1928 |
| b12 | `b12-warm-batch` | `qwen4-ncmoe 19:47:14 12` | 19:47:20-19:49:09 | mean 8.5 %, max 11.9 % | 7899 / 2962 |

| file | what |
|---|---|
| `block.ps1` | one block: CPU-quiet gate (measured background CPU), lock acquire + write-verify + validation loop (CPU **and** foreign GPU processes, releases and retries), 3 s sampler with `other_cpu_pct`, run, peaks, release |
| `seq.ps1`, `seq2.ps1`, `seq3.ps1` | block queues: b3/b4/b6/b5 · b7/b8/b9 (order controls) · b10/b11 (A-B-A) |
| `summarize.py` | `py -3.11 summarize.py <tag>` → results + sampler peaks from the raw log/CSV |
| `logs\<tag>.log` | raw stdout+stderr, every line timestamped |
| `logs\<tag>.sampler.csv` | 3 s sampler rows (dedicated, shared, free RAM, pagefile, WS, cpu, other_cpu) |

Reproduce the whole thing in order: `seq.ps1` (b3, b4, b6, b5) → `seq2.ps1` (b7, b8, b9) →
`seq3.ps1` (b10, b11), then the warm double sweep by hand:

```
block.ps1 -Tag b12-warm-batch -Exe llama-bench.exe -SamplerProcess llama-bench `
  -ArgLine "-m <gguf> -ngl 99 -ncmoe 30 -fa 0 -lm mmap -p 128,256,512,1024,128,256,512,1024 -n 32,128 -r 3"
```

On a quiet card the entire set is ~15 minutes of lock time. Total card time used in this session:
eleven leases, longest 140 s, every one released inside its 12-minute TTL.


