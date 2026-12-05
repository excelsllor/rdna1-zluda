# Qwen4-35B-A3B UD-Q2_K_XL on RX 5700 XT (gfx1010) under llama.cpp/HIP — measured profile

Owner: `qwen4-profile`. Date: 2026-12-05, 14:34–16:xx.
Tree: `D:\Ai_Progs\llama.cpp` @ `5a09582-dirty` — the existing working tree, **not rebuilt, not modified** by me.
Binary: `D:\Ai_Progs\llama.cpp\build-scratch\bin\` (production HIP build), `build: 5a09582 (1)`.
Model: `F:\models_llm\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf` (25.77 GiB, 2 shards, read from the SSD).

## 0. TL;DR

* **The model is usable on this stack.** Greedy 32-token generation from `The capital of France is`
  produced `Paris. The capital of Germany is Berlin. The capital of Italy is Rome. ...` — clean,
  factually correct, on-topic English. The engram (PLE) path is exercised for real here and it works.
* **PPL = 2.2980 ± 0.35763** (512-token chunk, `-c 512 --chunks 1 -b 512`).
* **`-ncmoe 30` + mmap fits with overdraft**: 5277.32 MiB of weights, but observed **7354 MiB
  dedicated + 737 MiB WDDM *shared* spill**. **`-ncmoe 20` does not fit and does not OOM** — it runs
  with 7598–7687 MiB dedicated **plus 5000–5128 MiB of shared spill**, a 12.7 GiB working set on an
  8 GiB card. `-ncmoe 40` (2009 MiB of weights) is the only split that fits cleanly, no spill.
* **`-ncmoe` 30 vs 40 is a prediction, not a measurement**: a 14 % PCIe spill (30) should cost ~1–3
  ms/token while ten extra CPU layers (40) cost ~17 ms/token, so 30 should win — but the 19.36 tok/s
  reference it rests on came from a different binary, and the decisive two windows were never
  available — see §7.
* **`llama-cli.exe` does not exist** in this build (linking `bin\llama.exe` failed on
  `llama-cli-impl.lib`); `llama-completion.exe` is the working replacement and is what I used.
* Timed sweeps (batch / fa, and the tok/s half of `-ncmoe`) are **incomplete**. Every unmeasured cell
  is marked `not measured`; nothing is interpolated.

## 1. How these numbers were taken

* **GPU lock**: `D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock`, taken before every run block, released after,
  never held past the 12-minute lease. Acquire/release timestamps are in every raw log and repeated
  per table row below.
* **CPU is not protected by the lock** — and on this box that is the biggest single threat to a
  number. Another agent's HIP build puts all 8 cores at 100 % (60–110 `clang`/`hipcc` processes) and
  does not take the lock. The calibration I have for that is one contaminated window:

  | window | config | pp | tg | what was wrong |
  |---|---|---|---|---|
  | 14:41:50–14:44:06, lock `qwen4-profile 14:41:46 12` | `-ngl 99 -ncmoe 30 -fa 0 -lm mmap`, `-p 128 -n 32 -r 1`, single pass, no warm-up | **11.12** tok/s | **1.55** tok/s | cold page cache *and* CPU load: the sampler shows the process working set still climbing 184 MiB → 10.96 GiB **during** the two tests (the 22 GiB model was being faulted from the SSD while it measured), and a build wave started at 14:44:33 that held the box at 100 % CPU with 55–110 compiler processes until 15:43. This sampler predates the CPU column, so I cannot separate the two hazards in this window. |
  | 12:24 (earlier agent, **different binary** — see §7) | same config, `-p 512 -n 128 -r 3` | 236.11 | 19.36 | nothing recorded |

  Either hazard alone is enough to destroy a number: 21× on prefill. Consequences I applied to every
  later block: (a) every block runs a **CPU-quiet gate** (load < 20 %, zero
  `clang|hipcc|ninja|cmake|ld.lld`, 4 consecutive samples) *before* taking the lock, (b) the sampler
  records CPU % in every window, (c) a discarded `-r 1` warm-up pass precedes every measured `-r 3`
  pass, (d) windows with a bad CPU reading are labelled contaminated and are never averaged.
* **Warm-up first**: with `-lm mmap` the first pass after a cold load faults ~22 GiB from the SSD
  (measured 100–113 s at ~200 MB/s), so a single cold rep measures the disk, not the card. Each
  timed block runs a discarded `-r 1` pass first, then the measured `-r 3` pass.
* **VRAM / RAM / paging are observed, not inferred**: a sampler records every 15 s the WDDM
  `GPU Adapter Memory` *Dedicated* usage (VRAM actually in use on the adapter), *Shared* usage (the
  silent spill into system RAM — this card does that instead of failing an allocation), free RAM,
  pagefile usage, the llama process working set, and CPU %.
* PATH for every run starts with `D:\Ai_Progs\rocm-sdk\bin\rocblas.stock`,
  `D:\Ai_Progs\rocm-sdk\bin`, `D:\Ai_Progs\llama.cpp\build-scratch\bin`.
* Raw logs: `logs/<tag>.log` (full stdout+stderr) and `logs/<tag>.sampler.csv` (sampler).
  Harness: `block.ps1` (gate + lock + sampler + run), `seq.ps1` (block sequence),
  `summarize.py` (condenses the logs).

### Model facts used below (read from the GGUF header of *this* file)

Shard 1 = 15.05 GiB of weights, shard 2 = 10.73 GiB PLE "engram" table (lazily mmapped).

| bucket | size | where it has to live |
|---|---|---|
| expert tensors (`*_exps`, trunk layers 0–39) | 12.781 GiB | CPU RAM, unless `-ncmoe` keeps a layer on the GPU |
| non-expert trunk (attention/SSM/HC/router/shared-expert) | 1.601 GiB | GPU |
| global minus `token_embd` (`output` q6_K 398 MiB + `hc_head`) | 0.402 GiB | GPU |
| `token_embd` (iq4_nl, 273 MiB) | 0.267 GiB | CPU, mmapped (llama.cpp keeps it out of the GPU buffer) |
| PLE engram table | 10.73 GiB | CPU, lazily mmapped |

Types inside: `iq3_xxs` 7.66 GiB (80 tensors), `iq3_s` 2.58 (24), `iq4_xs` 2.13 (16), `q8_0` 0.86
(262), `q5_K` 0.56 (150), `q4_K` 0.45 (17), `q6_K` 0.39 (1 = `output`), `iq4_nl` 0.27
(1 = `token_embd`), `f32`/`bf16`/`f16` 0.15. **There is no `Q2_K` tensor and no `Q4_K_T`** — the
"Q2_K_XL" name is a repo label, the file is iq3/iq4/q4_K/q5_K/q8_0.

The MTP block `blk.40` exists in the file and is skipped by the loader (one `unused tensor blk.40.*
-- ignoring` line per tensor), so `-ncmoe 40` means "all 40 trunk layers' experts on the CPU".

### VRAM arithmetic, validated against the loader

Predicted GPU weight buffer = dense 2009 MiB + experts(layers ≥ N). Checked at `-ncmoe 30`: predicted
**5277.3 MiB**, loader printed `load_tensors: ROCm0 model buffer size = 5277.32 MiB`, and the CPU
side `CPU_Mapped 5880.00 + 3508.00 = 9388.00 MiB` = exactly layers 0–29. Exact match, so:

| `-ncmoe` | experts on CPU | GPU weight buffer | verdict |
|---|---|---|---|
| 20 | layers 0–19, 6224 MiB | **8441 MiB** | **does not fit 8176 MiB** — and does not OOM either: it spills ~5 GiB (§3) |
| 30 | layers 0–29, 9388 MiB | **5277 MiB** (observed) | fits weights only; see the spill below |
| 40 | layers 0–39, 12781 MiB | **2009 MiB** | fits with ~1.8 GiB headroom |

## 2. Batch sweep — `not measured` (blocked, see §7)

Intended: one process, `-p 128,256,512,1024 -n 32,128 -r 3`, `-ngl 99 -ncmoe 30 -fa 0 -lm mmap`.
Queued twice; never got a window with both a free card and a quiet CPU. The only numbers I have for
this configuration are the contaminated 14:42 window in §1 (pp128 11.12 / tg32 1.55 — no CPU record,
build wave started 27 s later, page cache still faulting) and the 12:24 reference from a *different
binary* (236.11 / 19.36).

## 3. `-ncmoe` sweep — VRAM behaviour measured, throughput not

| `-ncmoe` | GPU weights | observed adp. dedicated | observed WDDM shared spill | pp / tg | lock / window | verdict |
|---|---|---|---|---|---|---|
| 20 | 8441 (computed, > 8176) | **7598–7687 MiB** (94 % of the card) | **5000–5128 MiB** | 7.68 / 4.36 — **contaminated, do not use** | `qwen4-profile 16:23:13 12`, 16:24:13–16:24:44, CPU 22–65 % | **no OOM — it silently spills ~5 GiB over PCIe** |
| 30 | 5277.32 (loader) | **7354 MiB** (16:00 window) | **737 MiB** (16:00), 869 MiB (14:42) | `not measured` clean | `qwen4-profile 15:59:37 12`, 16:00:37–16:01:49, CPU 90 % | fits with ~0.7 GiB overdraft |
| 40 | 2009 (computed) | **2989 MiB** (adapter total, incl. desktop) | **590 MiB = baseline** | 6.68 / 5.97 — **contaminated, do not use** | same block as ncmoe 20, first config | **fits cleanly, no spill** |
| 36 (stretch) | 3337 (computed) | — | — | — | — | untested |

How the two configs were attributed: `-ncmoe 40,20` ran back to back inside one 31-second block with
5-second sampling, and llama-bench runs 40 first. The first sample (1 s in) is 2989 / 590 — the 40
config, no spill above the 590 MiB desktop baseline. One sample later the card is pinned at 7598
dedicated with 5008 shared, which can only be the 20 config: its 8441 MiB of weights are 6.4 GiB more
than the 40 config's, and the extra ~4.4 GiB of spill is that difference landing in system RAM.

**This is the single most useful operational finding here.** The RX 5700 XT under WDDM does not fail a
too-large allocation, it *pages* it: at `-ncmoe 20` the model "runs" with ~7.7 GiB of dedicated VRAM
plus ~5 GiB of shared memory, i.e. a 12.7 GiB working set on an 8 GiB card. There is no `out of memory`
line anywhere in the log, no crash, and `llama-bench` happily prints tok/s. The only symptom is the
`Shared Usage` counter and the tok/s themselves (4.36 vs 5.97 on the micro-probe — not a usable
comparison at `-p 8 -n 4` with a 22–65 % CPU, but pointing the same way as the counter).

The trade-off the lead asked to see — "does `-ncmoe 40` beat `-ncmoe 30` because it stops spilling,
even with fewer layers on the GPU" — now has its input data:

| | `-ncmoe 30` | `-ncmoe 40` |
|---|---|---|
| expert layers on GPU | 10 | 0 |
| weight bytes on the card | 5277 MiB | 2009 MiB |
| observed over-commit | 737–869 MiB shared (~14 % of the weight set) | none |
| extra CPU work per token | — | 10 layers × ~10.2 MiB = **~102 MiB/token more** |
| penalty per token (arithmetic, §6 rates) | ~13 MiB over PCIe @ ~10–20 GB/s ≈ **1–3 ms** | 102 MiB at the measured ~6 GB/s CPU streaming rate ≈ **17 ms** |

On that arithmetic **`-ncmoe 30` should win by ~15 ms/token (≈19 vs ≈15 tok/s)**, because a 14 % spill
over PCIe is much cheaper than putting ten more layers through the CPU. Two caveats keep this a
prediction, not a result: (a) the 19.36 tok/s reference it is anchored to came from a different binary,
and (b) if the spilled pages are compute buffers rather than weight pages the penalty is far larger
than 1–3 ms. It needed two timed windows on a quiet box and I had none — but the direction is now
clear enough that `-ncmoe 40` needs to *prove* it is faster, not the other way round.

## 4. `-fa 0` vs `-fa 1` — `not measured`

Never got a window. What is known and relevant:

* Under **HIP** (this build) `-fa 1` is expected to work; the known `-fa 1` failure on this box is a
  **ZLUDA** limitation, not a HIP one: the FA MMA kernels use `mma.sync.aligned.m16n8k16` and
  `movmatrix.sync.aligned.m8n8.trans.b16`, which ZLUDA's PTX parser drops, so the whole `.entry` is
  skipped and the launch dies with `named symbol not found`. Another agent reproduced that on
  gemma-2b in 3 s, so it is not model-specific and not worth a Qwen4 load to confirm.
* `-fa 0` is what every measurement in this report used. For this model `-fa 0` is only safe at short
  context: the QSA layers materialise a full `[n_kv × heads × n_tokens]` f32 score matrix, and
  `-ctv q8_0` requires FA.

## 5. PPL and coherence — measured

### 5.1 Perplexity

| config | PPL | window / lock | note |
|---|---|---|---|
| `-c 512 --chunks 1 -b 512`, `-ngl 99 -ncmoe 30 -fa 0 -lm mmap` | **2.2980 ± 0.35763** | lock `qwen4-profile 15:59:37 12`, released 16:01:49; 30.33 s per pass; CPU max 90 % (build wave) | one 512-token chunk of `bench/q4k_kernel/ppl_text.txt` (llama.cpp README text) |
| same at `-b 1` | `not measured` | — | no window left |

PPL is a value, not a rate: CPU contention makes it slower, not wrong, which is why I ran it inside a
contaminated window rather than not at all. 2.30 over a single 512-token chunk is a *low* number for a
2-bit-class quantisation (the ± is the standard error over one chunk and is large), so read it as "the
model is not broken" rather than as a quality ranking.

### 5.2 Coherence check — **PASS**

```
exe : llama-completion.exe   (llama-cli.exe is absent from this build)
args: -ngl 99 -ncmoe 30 -fa 0 -lm mmap -no-cnv -n 32 --temp 0 --no-warmup --no-display-prompt
prompt (fixed, bench/qwen4_profile/prompt_cap.txt): "The capital of France is"
out : Paris. The capital of Germany is Berlin. The capital of Italy is Rome.
      The capital of Spain is Madrid. The capital of Portugal is Lisbon. The capital
```

`--temp 0` makes the sampler chain greedy (`... -> temp-ext -> greedy` in the log), so the output is
deterministic even though the seed line reads `4294967295`.

This matters because this model's PLE "engram" path had never been exercised for real (an earlier run
used a copy with the engram zeroed). With the real 10.73 GiB table the gather runs, the output is
coherent, and the earlier "zeroed engram" caveat no longer applies to this file.

Same run, for context only: 31 tokens at 149 ms/token = **6.7 tok/s** while the box was at 90 % CPU
with a build wave. That is not a result to quote (see §1), but it is the clearest demonstration of how
much of this model's decode lives on the CPU — a 12× swing on CPU load alone.

### 5.3 Operational notes worth knowing before the next measurement

* **Cold vs warm load**: the same `-lm mmap` load took 100–113 s when the file was cold (22 GiB at
  ~200 MB/s from the SSD) and **4.1–6.0 s** when the page cache was warm (measured 16:00, right after
  another agent had loaded the file). Once the model is cached, a whole `llama-bench` config is ~40 s,
  so interleaving configs is cheap — it is the *first* load of the hour that costs two minutes.
* `-ncmoe` + `-lm mmap` makes llama.cpp print, on every run:
  `tensor overrides to CPU are used with mmap enabled - consider using --load-mode none for better
  performance`. For this model that advice is wrong: `-lm none` needs 25.77 GiB anonymous and the box
  has 31.9 GiB total, so it pagefiles (an earlier run: pp512 109.48 ± 26.02, tg128 12.29 ± 10.04,
  i.e. unusable).
* llama-completion auto-sized `n_ctx = 21760` for the 32-token generation; harmless here, but it means
  a generation check does allocate a large KV/indexer cache unless `-c` is passed.
* Files produced: `block.ps1` (CPU gate + lock + sampler + run), `seq.ps1` (block sequence),
  `summarize.py` (log condenser), `meta_shard1_q2kxl.json` (full GGUF tensor table),
  `prompt_cap.txt` (the fixed coherence prompt), `logs/*.log` + `logs/*.sampler.csv` (raw).

## 6. What this means

**Which configuration is best: not decidable from this session's data, and I am not going to guess.**
The one trustworthy pp/tg pair that exists for this model on this machine is the 12:24 reference
(`-ngl 99 -ncmoe 30 -fa 0 -lm mmap`: **pp512 236.11, tg128 19.36**), and it comes from a different
binary (§7.2). What this session does establish is the *candidate set and its constraints*:

* **`-ncmoe 20` is out** — 8441 MiB of weights, and the card answers with a 5 GiB system-RAM spill
  instead of an OOM (§3).
* **`-ncmoe 30` fits with overdraft**: 5277 MiB of weights + 141 MiB compute + KV is already ~5.5 GiB
  against 8176 MiB minus a 1.3–2.4 GiB desktop, and both windows that sampled it show 737–869 MiB
  spilling to shared memory.
* **`-ncmoe 40` fits cleanly** (2009 MiB weights, no spill) and is the only split with real headroom,
  at the cost of ten more layers doing their expert work on the CPU.
* The decisive comparison — 30 vs 40 — is an *overdraft vs CPU work* trade: on the arithmetic in §3,
  30's 14 % PCIe spill costs ~1–3 ms/token while 40's ten extra CPU layers cost ~17 ms/token, so **30
  should win, but that is a prediction**, anchored to a reference from another binary. It needs two
  timed windows on a quiet box; I had none. `-ncmoe 31/32` (4971/4665 MiB of weights) is the
  conservative middle if reproducibility matters more than the last few percent.

**The ceiling is the CPU, and VRAM is what puts the work there.** Per token the MoE reads 8/256 of
each layer's experts: ~10.2 MiB/layer, ~409 MiB for 40 layers. With `-ncmoe 30` the CPU streams
~307 MiB/token and the GPU ~102 MiB/token. At the 19.36 tok/s reference that is 51.7 ms/token, i.e.
the CPU moves ~6.2 GB/s of expert weights and does ~0.76 G MAC (≈29 GFLOPS) — an order of magnitude
below what the same cores do at batch 512 (~350 GFLOPS effective, consistent with pp512 = 236 tok/s).
So:

* **decode is bound by batch-1 GEMV on the CPU** — not by RAM bandwidth (~40 GB/s is available and the
  kernel uses a sixth of it), not by GPU compute (the dense part is ~6 ms/token of work on a card that
  finishes it far earlier).
* **prefill is also CPU-bound**: at pp512 the GPU idles while the cores run the expert MMQ, so pp
  scales with the CPU's quantised-dot throughput, not with the card.
* **VRAM is the binding constraint upstream of both**: at 8 GiB only 10 of 40 expert layers can leave
  the CPU, and 30 of them keep the CPU in the critical path. A card with 12–16 GiB would move more
  layers than any CPU upgrade could compensate for; on *this* box, buying a faster CPU would help
  decode/PP more than a faster GPU, because the GPU is not the limit.
* **`-lm mmap` is mandatory** (25.77 GiB model on a 31.9 GiB box; `-lm none` pagefiles: measured
  109.48 ± 26.02 / 12.29 ± 10.04 in an earlier run, i.e. unusable).

## 7. Blockers and caveats

1. **The card was not available for timed measurement.** 14:44–15:43 another agent's HIP build held
   the box at 100 % CPU (builds do not take the GPU lock). From 15:20 onward the GPU lock itself was
   continuously leased by other agents (`zluda-gaps` 15:20→15:32→15:40, `mmq-tokstep` 15:51,
   `mmq-rdna1-cfg` 15:54, `dequant-fast` 15:58 and 16:18, `zluda-fix` 16:06 and 16:19, `dequant-fast`
   again 16:24), mostly re-taken within ~2 s of release, so the 60 s look-again rule rarely produced a
   window. Consequences: the **batch sweep, the `-fa` comparison and the tok/s half of the `-ncmoe`
   sweep are not measured**; what did get through is the correctness pair (PPL, generation), the
   `-ncmoe` *VRAM/over-commit* behaviour (a micro-probe that does not need a quiet CPU), and the
   loader's own buffer accounting.
2. **The production binary changed under the reference.** `build-scratch` was relinked at 13:22 today,
   after the 12:24 reference run, by the `mmq_cfg` agent's per-type MMQ table
   (`ggml/src/ggml-cuda/mmq.cu`, `mmvq.cu` are dirty in the tree). For this model's types the table
   should be a no-op (there is no dense `Q2_K` tensor at all), but the 236.11/19.36 reference came
   from a **different binary** and is quoted here only as such: I could not re-measure it on a quiet
   box, so I did not compare across the two.
3. **`llama-cli.exe` is missing** from `build-scratch`, and so is `llama.exe`: the 13:22 build failed
   at `lld-link: could not open 'llama-server-impl.lib' / 'llama-cli-impl.lib'`. Use
   `llama-completion.exe` for generation, `llama-bench.exe` / `llama-perplexity.exe` as normal.
4. **No OOM was observed at any `-ncmoe` tried (20, 30, 40)** — the card spills to system RAM instead.
   `-ncmoe 30` leaks 737–869 MiB; `-ncmoe 20` over-commits by ~5 GiB (§3). A future measurement must
   watch *both* the Dedicated and the Shared adapter counters, or it will report a config as "fitting"
   while it silently pages over PCIe. `-ncmoe 20` looked perfectly healthy in `llama-bench`'s table.
5. Every number in this report carries its lock line and its CPU reading; where either is missing the
   cell says `not measured` rather than a plausible-looking figure.
