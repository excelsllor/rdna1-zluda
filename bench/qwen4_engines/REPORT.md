# Qwen4-35B-A3B on four engines — RX 5700 XT 8 GB (gfx1010), ctx 4096 and 32768

Owner of this report: `qwen4-engines`. Session 2026-12-10 21:50 → 22:55 (Europe/Moscow).
Second session **2026-12-11 18:28 → 19:24**, owner `qwen4-32k`: the llama.cpp 32k half (§2.1, §4.5),
closed early on the machine owner's instruction. Sections 10–11 are the 2026-12-11 session of the
other agent (`engines-external`).
Model (identical for every engine, read from `F:` only):

```
F:\models_llm\qwen4\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf   15.05 GiB
F:\models_llm\qwen4\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf   10.73 GiB
```

56.38 B params, `qwen4exp`, 40 trunk blocks + 1 MTP block (`blk.40.*`, inside the same GGUF — no sidecar used).

**Read this first: the numbers below are not all of equal quality.** The box had a second agent
running GPU work of its own for most of the session; it overwrote my lock mid-block twice. Every
row carries the background CPU and VRAM of its window, and the rows I consider contaminated are
marked as such and excluded from the comparison. Section 6 says exactly what is and is not
comparable, and section 7 lists what was not measured at all.

---

## 1. What was measured, and what a cell means

| protocol item | value |
|---|---|
| context | **4096** tokens (`-c 4096 -np 1`) for every engine; one extra point at **32768** where reached |
| prompt | one fixed text, `prompt.txt` = 2388 bytes → **517 tokens** (llama.cpp `llama-tokenize`, no BOS); the same token ids in `prompt_ids.txt` for engines that take ids |
| generation | **128 new tokens**, `temperature 0` (greedy, `seed 1234`), `top_k 1` |
| per run | one fresh process: load → one discarded warm-up request → one measured request |
| load time | process start → the engine says it can serve (`listening on …` for llama-server, `/v1/models` 200 for colibri) |
| pp tok/s | the engine's own prompt-eval report for the **measured** request (llama-server: `prompt eval time = … / 517 tokens (… tokens per second)`) |
| tg tok/s | the engine's own steady-state decode report: llama-server `n_gen = 100, tg = … t/s, tg_3s = …`; cross-checked against per-token arrival deltas after the first 32 tokens |
| total wall clock | process start → end of the measured request |
| GPU lock | `D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock`, 12-minute lease, released after every block, never renewed in place |
| before every block | 4 consecutive CPU probes under 20 %, 0 compiler processes |

The prompt is a 517-token text about this card, repeated once (`prompt.txt`); it is not a chat
template and no chat formatting is applied by any engine.

---

## 2. The table

| engine | ctx | load (s) | pp tok/s | tg tok/s | tg MTP-3 | tg(4k)/tg(32k) | notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **llama.cpp Vulkan** (LM Studio 2.86.0) | 4096 | 4.3–6.6 | **250.5** (n=4) | **20.1** (n=4) | **14.3** (−29 %) | — | reproducible to ±1 % in two clean windows |
| **llama.cpp HIP** (our fork) | 4096 | 5.1–14.2 | 69–217 (n=7) **not reproducible** | 20.0 best / 15.6–17.2 in clean windows (n=7) | 9.8–11.0 (−45 %) | — | decode ties Vulkan at best; prefill unusable as a number |
| **llama.cpp Vulkan** | 32768 | 4.5–6.2 | 253 (517 tok) | **19.9** (n=7) | **17.1** (n=1) | **1.01** | q4_0 KV **verified applied** (§4.5); supersedes the contaminated 14.5 of 2026-12-10 (§4.3) |
| **llama.cpp HIP** | 32768 | 5.2–6.2 | 197 (517 tok) | **20.5** (n=5, ncmoe 30) | **16.1** (n=1) | **1.05** | q4_0 KV verified applied; ncmoe 28 gives 21.5 (n=1); like-for-like 4k is 21.4 |
| **colibri** (qwen38, Vulkan) | 4096 | 48.7 | **24.2** | **14.4** | 9.4 (−35 %) | — | GPU: 40/40 dense layers on the card + 2640 experts in VRAM, 10240-expert host pool in 12.50 GiB of RAM — §10.1 |
| **colibri** (qwen38, Vulkan) | 32768 | 43.5 | 23.5 | 13.3 | — | 1.08 | same line with `--ctx 32768`; tier shrinks to 2016 experts / 2.51 GiB, pool to 8224 / 10.00 GiB — §10.1 |
| **PolyStrata** (RDNA1 HIP) | 4096 | 10.2 | **177.5** | **36.8** | 34.3 (−7 %) | — | 1912/10240 routed experts in VRAM (2.4 GiB), 11 CPU threads; 43.2 s on a cold page cache — §10.2 |
| **PolyStrata** (RDNA1 HIP) | 32768 | 4.4 | 208.3 | 37.8 | 46.4 (+23 %) | 0.98 | 2134/10240 experts in VRAM (2.6 GiB), default f16 KV, no `--basinkv` — §10.2 |

Winner on decode at 4k, **among the two llama.cpp builds**: **tie at ~20 tok/s** (Vulkan 20.1,
HIP 20.0 best case) — Vulkan is the only one that reproduces it run after run on this box. (Neither
llama.cpp build is the fastest decode on the card once §10 is in: see the paragraph after MTP-3.)
Winner on prefill, **among the two llama.cpp builds**: **Vulkan**, and by a large margin in every
window (250 vs 69–217) — but see §6, the two builds were invoked with the same expert split, so the
gap is a real backend difference, not a configuration difference.

MTP-3 verdict: **it hurt on both llama.cpp builds** (Vulkan 20.1 → 14.3, HIP 20.0 → 9.8–11.0).
It is not a throughput win on this card at this context; it is a loss that grows with acceptance
being high enough to pay for the verify pass but not high enough to pay for itself.

### 2.1 The 32k half (2026-12-11, session `qwen4-32k`) — measurement closed early

**The 2× long-context gap does not exist.** Four interleaved pairs in two windows, plus repeats in
three more windows (§4.5), put the two builds within 3 % of each other at 32k:

| engine | ctx | tg tok/s | n | what it means |
|---|---:|---:|---:|---|
| llama.cpp Vulkan | 32768 | **19.9 ± 0.2** | 7 clean | 20.1 at 4k → 19.9 at 32k |
| llama.cpp HIP (ncmoe 30) | 32768 | **20.5 ± 0.2** | 5 | 20.0–21.4 at 4k |
| llama.cpp HIP (ncmoe 28) | 32768 | 21.5 | 1 | the deeper split is *not* slower here |

Degradation `tg(4k)/tg(32k)`, like-for-like (q4_0 KV at both ends, same window):

| engine | 4k | 32k, 517-token prompt | ratio | 32k, 28k-token prompt (filled) | ratio |
|---|---:|---:|---:|---:|---:|
| Vulkan, q4_0, fa1 | 20.11 | 19.98 | **1.01** | 18.07 | 1.11 |
| HIP, q4_0, ncmoe 30 | 21.40 | 20.45 | **1.05** | 18.31 | 1.17 |

The mechanism is in the loader: of 41 blocks only **10 own a KV cache** (32768 cells, 10 layers —
`K (q4_0) 90 MiB + V (q4_0) 90 MiB`; the other 30 carry a fixed 63 MiB recurrent state at *any*
context). So going 4k → 32k adds 203 MiB of cache and **no decode work at all**: decode is bound by
the expert matvecs, not by context. Filling the window with a real 27,972-token prompt costs 10 %
of decode, not 55 %.

**Owner's 9 tok/s: not reproduced — refuted as a decode property of Vulkan at 32k.** With his stated
configuration (`-c 32768 -ctk q4_0 -ctv q4_0`, KV type verified applied at 180+45 MiB) we measure
19.9 tok/s, and 18.1 tok/s with the window actually filled. The variants we could vary move decode
by 10–25 %, never 55 %: f16 KV 17.4, f16 KV + `-fa 0` 17.7, `-ncmoe 34` 17.9, `-ncmoe 40` 15.3.
(The requested q4_0 + `-fa 0` combination is *refused* by this build: `quantized V cache requires
flash_attn` — so an LM Studio user with FA off cannot have q4_0 KV at all, and gets f16 KV, i.e.
17.4 here.) Neither the backend, nor the context size, nor the KV type, nor expert depth reaches 9
tok/s on this box with a warm page cache. What remains, and was not measured: the owner's exact
LM Studio build/offload settings and the RAM/page-cache state of his machine — our own HIP windows
at 4k ranged 9.75–20.0 tok/s purely with page-cache state (§4.2), which is the one lever large
enough to produce 9.

What *does* degrade sharply with context is **prefill**, and only when the window is filled:
253 tok/s for a 517-token prompt (flat from 4k to 32k) versus **70.8 tok/s for a 27,972-token
prompt** — 3.6× — while HIP degrades 197 → 109 (1.8×), i.e. Vulkan's prefill advantage *inverts*
on a long prompt. This is the only Vulkan quantity that heads toward single digits, and it is
consistent with an owner experience dominated by a long-prompt wait, not by decode. It does not by
itself reproduce 9 tok/s decode.

*Measurements were closed on the machine owner's instruction at 19:24; the 32k rows are 5–7 samples
for the two headline cells and single runs for every variant in §4.5. Treat the headline as solid
(±1 %) and the variants as one-point indications.*

**The 2026-12-11 rows change the picture and are scoped separately.** The two verdicts above hold
*between the two llama.cpp builds* at ~20 tok/s. With the external engines added (§10), the fastest
raw decode on this card at 4k is **PolyStrata at 36.8 tok/s** — 1.8× the llama.cpp builds — at
177.5 tok/s prefill, i.e. it wins prefill *and* decode at 4k against everything measured here; its
MTP-3 is −7 %. colibri decodes at 14.4 tok/s (4k) / 13.3 (32k) at ~24 tok/s prefill, and its MTP-3
is a **35 % loss** (14.4 → 9.4). Both run on the card; neither was ever given a CPU-only row.

---

## 3. Exact command lines (the reproducible part)

### 3.1 llama.cpp Vulkan — LM Studio's runtime

Binary `C:\Users\doman\.lmstudio\extensions\backends\llama.cpp-win-x86_64-vulkan-avx2-2.86.0\llama-server.exe`,
version `1.1.0-dev (build 1, commit 59b7165)`, built MSVC 19.44. **Working directory must be that
directory** (it loads `ggml-vulkan.dll` and friends from beside itself).

```bat
cd /d C:\Users\doman\.lmstudio\extensions\backends\llama.cpp-win-x86_64-vulkan-avx2-2.86.0
llama-server.exe ^
  -m F:\models_llm\qwen4\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf ^
  -ngl 99 -ncmoe 28 -fa 1 -c 4096 -np 1 -n 128 --temp 0 ^
  --host 127.0.0.1 --port 8211 --no-webui
```

MTP-3 = the same line plus:

```
--spec-type draft-mtp --spec-draft-n-max 3
```

32k point = the same line with `-c 32768 -ctk q4_0 -ctv q4_0` and nothing else changed.

Request (identical for both llama.cpp builds; `cache_prompt:false` so no prefix reuse can flatter
the prefill number):

```json
POST /completion
{"prompt":"<contents of prompt.txt>","n_predict":128,"temperature":0.0,"top_k":1,"top_p":1.0,
 "seed":1234,"cache_prompt":false,"stream":true,"timings_per_token":true,"n_keep":0}
```

### 3.2 llama.cpp HIP — our RDNA1 fork

Binary `D:\Ai_Progs\llama.cpp\build-scratch\srv-msvc\llama-server.exe`,
version `1.1.0-dev (build 1, commit 5a09582)`, built Clang 23.0.0.
Environment (equivalent to `D:\Ai_Progs\Zluda\run-hip.cmd`):

```bat
set "ROCM=D:\Ai_Progs\rocm-sdk"
set "PATH=%ROCM%\bin\rocblas.stock;%ROCM%\bin;D:\Ai_Progs\llama.cpp\build-scratch\bin;%PATH%"
set "ROCBLAS_TENSILE_LIBPATH=F:\rocm\tensile-tuned"

D:\Ai_Progs\llama.cpp\build-scratch\srv-msvc\llama-server.exe ^
  -m F:\models_llm\qwen4\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf ^
  -ngl 99 -ncmoe 28 -fa 1 -lm mmap -c 4096 -np 1 -n 128 --temp 0 ^
  --host 127.0.0.1 --port 8281 --no-webui
```

MTP-3 adds `--spec-type draft-mtp --spec-draft-n-max 3`.
The 32k point was **not** reached; the intended line was `-c 32768 -ctk q4_0 -ctv q4_0 -ncmoe 28`
and `-ncmoe 30`.

`F:\rocm\tensile-tuned\TensileLibrary_lazy_gfx1010.dat` exists and was therefore active for every
HIP run (the launcher falls back to the stock pack only when that file is missing).

### 3.3 colibri

Container (link mode — no 25 GB copy, the 27.7 GB of GGUFs are read in place from `F:`):

```bat
cd /d D:\Ai_Progs\colibri
py -3 coli import F:\models_llm\qwen4\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf ^
    --out D:\Ai_Progs\colibri-models\Qwen4-35B-A3B.colibri --mode link
```

That succeeded and reports: `qwen4exp, 40 layers, mode link` / `MTP head: in the model's GGUF`.
`coli doctor` → all green, `accelerator.gpu  Vulkan engine; COLI_VULKAN=1 runs the expert tier and
the dense chain on the GPU`. `coli plan` → `VRAM 0.0 GB hot tier … CPU expert compute (fully
resident), 100 % projected expert residency` (i.e. **without** `COLI_VULKAN=1` the gateway runs the
Qwen4 path CPU-only; per the lead's instruction no CPU rows are reported).

Serve command used:

```bat
set COLI_VULKAN=1
set COLI_PREFIX_STORE=0
cd /d D:\Ai_Progs\colibri
py -3 coli serve --model D:\Ai_Progs\colibri-models\Qwen4-35B-A3B.colibri --ctx 4096 --port 8764
```

Request: `POST /v1/completions` with `{"model":"qwen4-35b-a3b-colibri","prompt":…,"max_tokens":128,
"temperature":0.0,"stream":true}`. The `model` field must be the id the gateway serves — anything
else is answered `404 The model … does not exist` (`openai_server.py:9440 check_model`). Read it
from `GET /v1/models`. `COLI_PREFIX_STORE=0` is required for a fair prefill: the engine otherwise
keeps prompt snapshots and a repeated prompt would be answered from the prefix cache.

### 3.4 PolyStrata

Never got a block. The command that is ready to run (from `README-OURS.md` + `--help`, with the
prompt as token ids because this build has no tokenizer and no HTTP server — `--serve` speaks a
pipe protocol, there are no `/v1/...` strings in the binary):

```bat
cd /d D:\Ai_Progs\polystrata
strata-poly.exe ^
  --model F:\models_llm\qwen4\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf ^
  --shard F:\models_llm\qwen4\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf ^
  --max-context 4096 --expert-profile <copy of profiles\qwen4exp-40x256.prof> ^
  --tokens @D:\Ai_Progs\Zluda\bench\qwen4_engines\prompt_ids.txt --max-new 128
```

MTP-3 = the same plus `--mtp-window 3`; the control is `--no-draft`. Its own report lines, which
is where pp/tg would come from, are:

```
strata-poly: loaded in %.1f s; %d of %d routed experts in VRAM (%.1f GiB), %d CPU threads
prompt %lld tokens %.1f tok/s, generated %lld tokens %.2f tok/s (%s); experts from VRAM %.1f%%, CPU experts %.1f ms/token, …
```

so load time, pp, tg and the drafting mode are all readable from a single run without a client.

---

## 4. Raw numbers behind every cell

All runs: `prompt_n = 517`, `predicted_n = 128`, greedy. "bg CPU" is the 3-second sampler's
`other_cpu_pct` over the block (it counts my own harness polling as "other", so treat it as an
upper bound). Lock lines are verbatim.

### 4.1 llama.cpp Vulkan, ctx 4096 — 4 usable samples

Block `vk-b2`, lock `qwen4-engines 22:06:36 12`, bg CPU max 90.8 % mean 28.0 % (16 samples),
VRAM dedicated peak 7692 MiB / WDDM shared peak 1625 MiB:

| run | load s | pp tok/s | tg tok/s | tg_3s | steady after 32 (arrivals) | wall s |
|---|---:|---:|---:|---:|---:|---:|
| base #1 | 4.68 | 250.39 | 20.15 | 20.32 | 20.20 | 23.8 |
| MTP-3 | 6.61 | 93.48 | 14.33 | 14.12 | 14.99 | 36.6 |
| base #2 | 5.37 | 250.14 | 19.96 | 20.18 | 19.87 | 26.7 |

Block `vk-b3`, lock `qwen4-engines 22:22:49 12`, bg CPU max 10.1 % mean 8.5 % (10 samples),
VRAM dedicated peak 7629 MiB / shared peak **924** MiB:

| run | load s | pp tok/s | tg tok/s | tg_3s | steady after 32 | wall s |
|---|---:|---:|---:|---:|---:|---:|
| base #1 | 6.64 | 254.09 | 20.38 | 20.54 | 20.39 | 27.4 |
| base #2 | 4.30 | 249.57 | 20.04 | 20.32 | 20.06 | 23.3 |

MTP-3 acceptance, from the server log (`vk-b2.mtp.stderr.log`):
`draft acceptance = 0.63846 (83 accepted / 130 generated), mean len = 2.89`.
The MTP-3 run's prompt-eval is 93 tok/s against 250 for base — the draft context costs ~1.5 GiB and
pushes model pages out of the page cache, so the *following* prefill re-reads from `F:`.

Source of each cell: `logs\vk-b2\vk-b2.base.stderr.log` and `…mtp.stderr.log` (`slot print_timing`
lines, `prompt eval time` / `eval time` / `tg_3s`), `logs\vk-b2.result.json`; the wall clock is the
harness stopwatch, process start → measured request end.

### 4.2 llama.cpp HIP, ctx 4096 — 6 samples, badly scattered

Block `hip-b3` (the cleanest window: bg CPU max 15.1 % mean 11.4 %, 18 samples; VRAM dedicated
7912 MiB / shared 2673 MiB), lock `qwen4-engines 22:17:16 12`:

| run | load s | pp tok/s | tg tok/s | tg_3s | steady after 32 | wall s |
|---|---:|---:|---:|---:|---:|---:|
| base #1 | 5.47 | 216.74 | 15.64 | 16.56 | 15.38 | 30.3 |
| MTP-3 | 5.69 | 126.31 | 10.95 | 10.55 | 10.57 | 41.2 |
| base #2 | 5.15 | 140.30 | 17.15 | 17.80 | 16.35 | 30.1 |

Blocks `hip-b1` (lock `22:09:05 12`, bg max 127 % mean 48.9 %) and `hip-b2`
(lock `22:12:52 12`, bg max 112.8 % mean 40.6 %, shared peak 5275 MiB — another agent was writing
`bench\q4k_fliprefine\_ref_logits.bin` throughout):

| run | block | pp tok/s | tg tok/s | tg_3s |
|---|---|---:|---:|---:|
| base | hip-b1 | 150.60 | **20.01** | 20.20 |
| MTP-3 | hip-b1 | 82.86 | 9.82 | 9.22 |
| base | hip-b1 | 134.55 | 17.77 | 17.91 |
| base | hip-b2 | 69.11 | 9.75 | 9.84 |
| MTP-3 | hip-b2 | 165.63 | 8.73 | 8.23 |
| base | hip-b2 | 185.08 | 15.12 | 15.37 |

MTP-3 acceptance is **identical in all three HIP runs**:
`draft acceptance = 0.37640 (67 accepted / 178 generated), mean len = 2.12` — so it is not noise,
the HIP MTP path really accepts 37.6 % where the Vulkan path accepts 63.8 % on the same weights.
The generated text also diverges at the first token from plain greedy on both builds (Vulkan MTP
starts `The RX 5700 XT is…`, HIP MTP starts `## The hardware and the software stack…`), which is
the known non-bit-exact synthesis path of this model's MTP graph, not a sampler bug.

### 4.3 llama.cpp Vulkan, ctx 32768, q4_0 KV — 1 run, contaminated

Block `c32k`, lock `qwen4-engines 22:51:31 12`, bg CPU max 41.0 % mean 17.4 % (7 samples).
VRAM dedicated peak 7764 MiB / **shared peak 5155 MiB**. The other agent overwrote the lock at
22:52:18 and two foreign GPU processes were detected at the end of the run, so this number is
**not trusted**; recorded only because it is the only 32k point I have.

| run | load s | pp tok/s | tg tok/s | tg_3s | steady after 32 | wall s |
|---|---:|---:|---:|---:|---:|---:|
| v32q, base | 8.59 | 190.72 | 14.49 | 14.56 | 14.67 | 39.4 |

### 4.4 Discarded blocks (kept for the record)

* `vk-b1` (21:58, lock `qwen4-engines 21:58:15 12`): invalid. A server from a failed earlier attempt
  had stayed alive on port 8123 and answered all three "variants" (the first harness bug: readiness
  was `/health`, which this build answers 200 after 0.6 s, long before the model is up). Fixed with
  a unique verified-free port per run plus the `listening on :<port>` line as the readiness gate.
* `pair4k` (TAG `pair4k`, lock `qwen4-engines 22:44:58 12`, bg max 65.7 % mean 26.3 %): the paired
  Vulkan/HIP window the lead asked for, but the other agent took the lock at 22:50:29 while I held
  it and ran on the same GPU. WDDM shared peak 7.8–10.2 GiB and tg 10.3 / 13.6 / 11.7 / 11.5 are
  shared-GPU artefacts. **Excluded.**

---

### 4.5 llama.cpp at 32768, 2026-12-11 — every 32k run behind §2.1

All runs: `prompt_n = 517`, `predicted_n = 128`, greedy, `-ngl 99 -fa 1`, q4_0 KV unless stated.
`tg_3s` is the engine's steady-state line; "arr" is the SSE arrival slope after token 32. VRAM is
the peak over that run. Background CPU is the 3 s sampler's `other_cpu_pct` maximum over the block.

**KV type verification (load-only probe, no request), lock `qwen4-32k 18:35:53 12`.** With default
verbosity this build does **not** print the KV lines; with `-lv 4` it does, and they are decisive:

| run | flags | KV buffer printed | total |
|---|---|---|---:|
| Vulkan 4k | `-ctk q4_0 -ctv q4_0` | `Vulkan0 KV buffer size = 22.50 MiB (4096 cells, 10 layers), K (q4_0) 11.25 / V (q4_0) 11.25` + indexer `5.62 MiB K (q4_0)` | 28 MiB |
| Vulkan 32k | `-ctk q4_0 -ctv q4_0` | `Vulkan0 KV buffer size = 180.00 MiB (32768 cells, 10 layers), K (q4_0): 90.00, V (q4_0): 90.00` + indexer `45.00 MiB K (q4_0)` | **225 MiB** |
| Vulkan 32k | *(f16, no flags)* | `640.00 MiB … K (f16): 320.00, V (f16): 320.00` + indexer `160.00 MiB K (f16)` | **800 MiB** |
| HIP 32k | `-ncmoe 30 -ctk q4_0 -ctv q4_0` | `ROCm0 KV buffer size = 180.00 MiB … K (q4_0): 90.00, V (q4_0): 90.00` + indexer `45.00 MiB` | **225 MiB** |

So the requested KV type is applied exactly, on both backends, and the 225/800 MiB figures in the
brief are the 180+45 and 640+160 sums. There is **no silent f16 fallback** to report. VRAM at load:
7369 MiB (4k q4_0), 7653 (32k q4_0), 7700 (32k f16), 7121 (HIP 32k q4_0).
Command for the probe: `llama-server … -c <ctx> -np 1 -n 8 … -lv 4 -ctk q4_0 -ctv q4_0`, killed
after `listening on`.

**Paired block `p32k-1`**, lock `qwen4-engines 18:37:51 12` (owner field is the shared constant;
acquired atomically, held 2 min, released), bg CPU max 16.1 % mean 9.5 % (20 samples), VRAM
dedicated peak 7573 MiB / shared 2131 MiB:

| run | load s | pp tok/s | tg | tg_3s | arr | wall s | VRAM ded/shr |
|---|---:|---:|---:|---:|---:|---:|---|
| v32q | 6.15 | 252.24 | 20.26 | 20.40 | 20.27 | 25.6 | 7382 / 892 |
| h32q30 | 6.19 | 187.54 | 20.27 | 20.41 | 20.32 | 27.8 | 7573 / 2131 |
| v32q | 5.93 | 254.71 | 19.76 | 19.89 | 19.84 | 25.0 | 7402 / 892 |
| h32q30 | 5.90 | 186.19 | 20.45 | 20.65 | 20.45 | 26.7 | 7572 / 2131 |

**Paired block `p32k-2`** (reversed order), lock `qwen4-32k 18:41:34 12`, bg CPU max 11.4 % mean
8.0 % (29 samples), VRAM 7969 / 2166 MiB:

| run | load s | pp tok/s | tg | tg_3s | arr | wall s | note |
|---|---:|---:|---:|---:|---:|---:|---|
| h32q30 | 27.10 | 212.41 | 20.44 | 20.61 | 20.58 | 56.0 | cold page cache (27 s load) |
| v32q | 6.01 | 254.45 | 20.27 | 20.45 | 20.30 | 25.4 | |
| h32q30 | 5.18 | 192.44 | 20.63 | 20.84 | 20.67 | 25.8 | |
| v32q | 5.11 | 257.50 | 19.94 | 20.22 | 19.94 | 24.0 | |
| h32q | 5.41 | 205.08 | 21.47 | 21.60 | 21.60 | 25.2 | ncmoe 28 |

**MTP-3 at 32k, block `mtp32`**, lock `qwen4-32k 18:45:59 12`, bg CPU max 29.2 % mean 10.9 %,
VRAM 8078 / 2147 MiB:

| run | load s | pp | tg | tg_3s | acceptance | wall s |
|---|---:|---:|---:|---:|---|---:|
| v32qm (Vulkan) | 23.68 | 238.08 | 17.11 | 18.00 | **0.37853 (67/177), mean len 2.12** | 53.4 |
| h32q30m (HIP) | 7.94 | 202.25 | 16.05 | 16.47 | **0.37430 (67/179), mean len 2.12** | 34.0 |
| v32q base | 5.11 | 249.28 | 19.79 | 20.04 | — | 24.5 |
| h32q30 base | 5.17 | 197.47 | 20.58 | 20.79 | — | 26.2 |

MTP-3 at 32k: Vulkan −13.5 %, HIP −22.0 % against their own base in the same window. The 4k MTP
penalty (−29 % / −45 %) does **not** grow with context — it shrinks. Acceptance at 32k is 37.8/37.4 %
on *both* builds, i.e. the Vulkan build's 4k advantage (63.8 %) disappears at long context.

**Token identity.** Greedy output is bit-stable within one backend+KV configuration
(Vulkan q4_0 hash `509D0840699BD773` in all 6 runs, HIP q4_0 `5D67893FDF352DF0` in all 4), but it is
**not** the same sequence across configurations: Vulkan f16 KV starts `The RX 5700 XT is a graphics
card built on the Navi 10 die` (`0CC0E40B8EF527D6`) where Vulkan q4_0 starts `## The hardware and the
software stack`; HIP q4_0 starts `## The card and the lock`. MTP-3 changes it again at both 32k
points (Vulkan `EACEFF50BE10430B`, HIP `4B04D1006EE8D848`). So "same tokens" holds only inside one
config, and MTP still forks at token 1 — same conclusion as at 4k, now also a KV-type effect.

**Context sweep, Vulkan q4_0, block `slopevk`**, lock `qwen4-32k 18:57:14 12`:

| ctx | 4096 | 8192 | 16384 | 32768 | 16384 | 8192 | 4096 |
|---|---:|---:|---:|---:|---:|---:|---:|
| tg tok/s | 12.52* | 19.89 | 20.15 | 19.98 | 19.94 | 20.10 | 20.11 |

\* first run of the block, cold page cache (19.1 s load, 19 s warm-up TTFT); the repeat at the end of
the same block gives 20.11. **Flat from 4k to 32k** — the point of §2.1. pp for the same sweep:
253/250/253 (*not* degrading with `-c`), which is why the *filled*-context test below was needed.

> The lead quotes a separate Vulkan prefill-depth curve (172 → 128 tok/s by 8k). That curve is **not
> in this session's logs** — a 517-token prefill is flat across `-c` (216–257) — so it is left as an
> external figure from another window and is *not* entered as a row here. The prefill degradation
> measured in this session appears only when the window is filled, and it is much larger: 253 → 70.8.

**Filled context, block `long32`**, lock `qwen4-32k 19:08:21 12`, prompt = `prompt.txt` × 54 =
**27,972 tokens** (86 % of the window), one request, no warm-up (page cache warm from the session):

| engine | pp tok/s | tg | tg_3s | request s | VRAM after request |
|---|---:|---:|---:|---:|---|
| Vulkan v32q | **70.8** | 18.07 | 18.16 | 403.5 | 7557 / 906 |
| HIP h32q30 | **109.03** | 18.31 | 18.38 | 264.7 | 7450 / 907 |

Prefill falls 3.6× on Vulkan and 1.8× on HIP when the window is filled; decode falls ~10 %.

**One-variable variants at 32k** (Vulkan unless stated, single runs):

| variant | tg | VRAM ded/shr | reading |
|---|---:|---|---|
| q4_0 KV, fa1 (baseline) | 19.8–20.1 | 7400–7520 / ~900 | |
| f16 KV, fa1 (`v32i`) | 17.38 / 17.42 | 7564–7620 / 1304 | KV type costs 12 % |
| f16 KV, `-fa 0` (`v32fa0`) | 17.69 | 7526 / 2243 | no FA costs ~0 at decode |
| q4_0 KV, `-fa 0` | **refused** | — | `quantized V cache requires flash_attn` |
| q4_0, `-ncmoe 34` | 17.94 | 5557 / 888 | 6 more expert layers on CPU: −10 % |
| q4_0, `-ncmoe 40` (all experts CPU) | 15.30 | 3566 / 888 | −23 %, still not 9 |

Two blocks ran with a foreign CPU load (`mech32` bg max 151.6 % mean 61.7 %; `depth32` max 123.9 %
mean 20.0 %) and their first runs read 16.50 and 15.04 tok/s, recovering to 19.20/20.12 later in the
same block — window noise of ±20 % is possible on this shared box, and those first runs are not in
the n=7.

## 5. Where each number comes from, in one place

| cell | source |
|---|---|
| load time | harness stopwatch, `Start-Process` → `listening on http://127.0.0.1:<port>` in the server's stderr |
| pp tok/s | server log `prompt eval time = … ms / 517 tokens (… tokens per second)` of the **measured** request |
| tg tok/s | server log `n_gen = 100, tg = … t/s, tg_3s = … t/s` (steady state), cross-checked with SSE chunk arrivals after token 32 |
| tg MTP-3 | same line, from the run started with `--spec-type draft-mtp --spec-draft-n-max 3` |
| MTP acceptance | server log `draft acceptance = … (… accepted / … generated), mean len = …` |
| total wall clock | harness stopwatch, process start → measured request end |
| VRAM | 3-second sampler of `\GPU Adapter Memory(*)\Dedicated Usage` and `…\Shared Usage`, peak over the block |
| background CPU | 3-second sampler of per-process CPU deltas, excluding the measured engine |

---

## 6. What is **not** comparable between these engines

1. **The engines are not the same program.** Vulkan is LM Studio's build (commit `59b7165`), HIP is
   our fork (`5a09582`). Same upstream CLI, different ggml trees and different backends. A row
   compares *builds*, not just backends.
2. **The expert split is the same flag, and that is the only thing that is the same.** Both were run
   with `-ngl 99 -ncmoe 28` on the same two shards and both print the identical loader warning
   `tensor overrides to CPU are used with mmap enabled`, i.e. both keep the first 28 layers' expert
   tensors on the CPU. So the pp gap (250 vs 69–217) is **not** an experts-on-CPU difference — it is
   a backend/loader difference on top of a page-cache effect. It is still not a clean backend A/B:
   the HIP build additionally had the tuned Tensile pack active (`ROCBLAS_TENSILE_LIBPATH`), which
   Vulkan cannot use, and that pack is worth ~3× on fp16 GEMM. Prefill numbers should be read as
   "what this build does on this box today", not as "Vulkan is 1.6× faster at prefill".
3. **`-lm mmap` makes both engines dependent on the page cache, and the model does not fit.**
   25.8 GiB of weights on a 32 GiB box, of which 22–24 GiB was free: the 28 CPU-side expert layers
   are only fast when their pages are resident. That is why HIP pp ranged 69–217 tok/s and its
   decode ranged 9.75–20.01 tok/s across windows while Vulkan ranged 250–254 and 19.96–20.38. Any
   comparison of these two on this box is a comparison of *page-cache states* as much as of engines.
4. **Contexts are not interchangeable.** The 4k rows use f16 KV for both builds; the single 32k
   Vulkan row uses q4_0 KV (the configuration the machine owner actually measured at 32k). The
   degradation column `tg(4k)/tg(32k)` therefore mixes a KV-type change with a context change.
5. **MTP is not output-equivalent.** The MTP-3 rows generate different text from the plain rows
   (forks at the first token on both builds), so "tg with MTP-3" is not the same token sequence at a
   higher rate — it is a different (still coherent) sequence. The two builds also disagree on
   acceptance (63.8 % vs 37.6 %), so their MTP rows are not comparable to each other.
6. **colibri and PolyStrata are a different class of engine** even when they run: expert streaming
   from host RAM over PCIe with their own schedulers. Nothing about their numbers would be a
   kernel-vs-kernel comparison with llama.cpp; only the model, prompt, context and token budget are
   shared.
7. **The box was shared.** The declared protocol assumes one agent owns the card. In practice a
   second agent ran GPU work and overwrote the lock twice. The two clean Vulkan windows agree to
   1 %, which is why I trust them; the HIP windows do not agree with each other at all, which is why
   HIP decode is reported as a range with its best value, not as a single number.

---

## 7. What was not measured, and what could not be made to run

> **Update 2026-12-11, §10.** Both engines in this section have now been measured on the card:
> colibri at 4096 and 32768 (plus MTP-3), PolyStrata at 4096 and 32768 (plus `--mtp-window 3`).
> The rows above carry them. The text below is kept as the record of the 2026-12-10 session, when
> neither had produced a number — the colibri failure it describes (0xC0000409 after
> `[VK] host pool off: no room past the RAM it leaves`) did **not** recur once the block was started
> from a clean box with ≥ 16 GiB free; see §10.1.

**Not measured (time ran out at 22:55):**
* **llama.cpp HIP at 32k** — ✗ **closed 2026-12-11**: measured at `-ncmoe 30` and `-ncmoe 28` with
  q4_0 KV, 20.5 / 21.5 tok/s, four interleaved pairs against Vulkan. See §2.1 and §4.5.
* **MTP-3 at 32k** on either llama.cpp build — ✗ **closed 2026-12-11**: Vulkan 17.1, HIP 16.1,
  acceptance 37.8 / 37.4 %. See §4.5.
* **PolyStrata, entirely.** ✗ **closed 2026-12-11** by the other agent, §10.2.
* **colibri with the corrected endpoint** — ✗ **closed 2026-12-11**, §10.1.

**colibri: no GPU number obtained.** What was established:
* `coli import --mode link` works and is fast; container at
  `D:\Ai_Progs\colibri-models\Qwen4-35B-A3B.colibri`, family `Qwen3.8-Flash-Next` (arch `qwen4exp`),
  `MTP head: in the model's GGUF`. `coli doctor` is green on every check.
* **`coli bench` cannot be used for this family** — it exits with
  `coli bench is not wired for Qwen3.8-Flash-Next; its harness scores the GLM-5.2/5.3 engine only`.
  A custom client is therefore unavoidable for colibri; this is a limitation of the engine's own
  tooling, not of the measurement.
* `coli serve` with `COLI_VULKAN=1` **did come up** (load 116.31 s, `GET /v1/models` → 200) and does
  run its expert tier on this card: `[VK] tier qwen38: on, AMD Radeon RX 5700 XT, budget 3.27 GiB =
  2640 experts of 1.2 MiB`. The first attempt then failed on **my** bug: I posted
  `"model":"qwen4"`, and the gateway answers `404` for any model name but its own
  (`model_id = qwen4-35b-a3b-colibri`). Fixed by reading the id from `/v1/models`.
* A later `COLI_VULKAN=1` start died before serving:
  `RuntimeError: colibri engine exited unexpectedly (exit status 0xC0000409 …)` from
  `openai_server.py:7892`, with the engine log ending at
  `[VK] tier qwen38: host pool off: no room past the RAM it leaves (1.21 GiB of RAM left for the KV
  and state the engine allocates later)`. So colibri's Vulkan tier was given only a 3.27 GiB device
  budget (the DXGI budget of a card that also drives the display and a browser), could not open its
  host pool, and the engine fail-fasted. It is plausible that `--vram` / `--ram` would fix it; that
  experiment did not happen.

---

## 8. External numbers (not measured by me — context only)

* Machine owner, LM Studio, **Vulkan, ctx 32768, q4_0 KV: 9 tok/s decode.** (His working point, the
  one the 32k column should be compared against.)
* Lead/earlier session, **our HIP, ctx 32768, `-ctk q4_0 -ctv q4_0 -ncmoe 30`: 19.79 / 20.15 tok/s.**
* Reference for HIP at 4k from `bench\qwen4_mtp`: tg128 ≈ 20.7–21.1, pp512 ≈ 167–176 at `-ncmoe 28`.
  My clean-window HIP samples (15.6 / 17.2) sit **below** that reference; the best HIP sample
  (20.01) matches it. I could not reproduce the reference reliably in this session's windows.

If those external numbers hold, the picture is: **at 4k the two llama.cpp builds are equal at
~20 tok/s; at 32k Vulkan collapses to 9 and HIP holds ~20** — i.e. for long context Vulkan is the
wrong backend on this card, and the `tg(4k)/tg(32k)` degradation column (Vulkan 1.39 measured,
HIP ~1.0 externally) is the result that matters. My own data supports the Vulkan half of that
(20.1 → 14.5, and the 14.5 itself is from a contaminated window) and says nothing about HIP at 32k.

### 8.1 Tested on 2026-12-11: the 2× claim does not hold

* The HIP external number **reproduces**: 19.79 / 20.15 → 20.27–20.63 in four paired runs (§2.1).
* The Vulkan half **does not**: with the same q4_0 KV verified applied, 32k decode is 19.9 tok/s,
  and 18.1 even with a 27,972-token prompt filling the window. The 14.5 in the table above was
  shared-GPU contamination, not a context effect.
* Consequence: at 32k the two builds are still tied (within 3 %), so the long-context case does
  **not** reverse the 4k tie. The owner's 9 tok/s was not reproduced by any of the seven
  configurations tried; §2.1 lists what each variable is worth and what was left unmeasured.

---

## 9. Files

* `lib.ps1` — lock acquire/release with write-verify and stale detection, 4-probe CPU gate,
  3 s VRAM/CPU sampler, SSE/token-timestamp HTTP client (Windows PowerShell 5.1: `HttpWebRequest`,
  not `System.Net.Http`).
* `run-llamasrv.ps1` — one lock block of llama.cpp runs; run keys `v4 v4m v32 v32q v32qfa0 v32qm
  h4 h4m h32qf16 h32q h32q30 h32q30m h32qfa0`, plus the 2026-12-11 keys `v4q v8q v16q v32i v32fa0
  v32q34 v32q40 h4q h8q h16q h32qm`; unique verified-free port per run; readiness from the
  `listening on :port` log line; refuses to measure if the lock was overwritten or a foreign GPU
  process appears. `-Owner` sets the lock line (see `lib.ps1`).
* `run-poly.ps1` — PolyStrata block (one-shot `--tokens`), parses its own `loaded in` /
  `prompt … tok/s, generated … tok/s` report lines. Not executed.
* `run-colibri.ps1` — colibri block: `coli serve` + `POST /v1/completions`, model id read from
  `/v1/models`, no warm-up request (prefix cache), `COLI_PREFIX_STORE=0`.
* `probe-colibri.ps1` — route/shape probe used to find the 404 cause.
* `probe-kv.ps1` — load-only KV verification (2026-12-11): starts each server, waits for
  `listening on`, reads the `llama_kv_cache` lines at `-lv 4`, records VRAM, kills it. No request,
  so a KV point costs a load instead of a measurement run. Logs `logs\kvprobe1.*`.
* `run-longctx.ps1` — filled-context test (2026-12-11): one request with `prompt.txt` × N
  (27,972 tokens at N=54), no warm-up, reads the engine's own pp/tg. Logs `logs\long32.*`.
* 2026-12-11 blocks: `logs\p32k-1`, `p32k-2`, `mtp32`, `mech32`, `slopevk`, `fa0f16`, `long32`,
  `depth32` — same layout as above, lock lines in each `.log`.
* `prompt.txt`, `prompt_ids.txt`, `logs\tokenize.txt` — the 517-token prompt and its token ids.
* `logs\<tag>.log` — per-block log (lock line, CPU gate history, every command line, every engine
  report line, per-run VRAM window, background CPU).
* `logs\<tag>.sampler.csv` — 3 s sampler: dedicated MiB, shared MiB, free RAM, pagefile, process
  working set, CPU %, other CPU %.
* `logs\<tag>\<tag>.<run>.stderr.log` — the raw engine logs the numbers were read from.

---

## 10. 2026-12-11: colibri and PolyStrata actually measured, 4096 and 32768

Owner of this section: `engines-external`. Session 18:29 → 19:05 (Europe/Moscow), 7 lock blocks,
all released, none renewed in place. The other agent (`qwen4-32k`) took the lock for its own
llama.cpp blocks between mine, so four of my blocks waited 1–5 minutes before starting — nothing was
started against a live lock. The card was otherwise idle; the two contaminated blocks are in §10.4
and are not rows.

The 2026-12-10 table said colibri "no GPU number obtained" and PolyStrata "not run". Both ran, on the
GPU, and the four rows in §2 replace those two placeholders. §7 keeps the old text as history.

Harness: `run-poly2.ps1` (PolyStrata one-shot), `probe-colibri2.ps1` (colibri `coli serve` + one
`POST /v1/completions`, including the request-shape probe), `run-colibri2.ps1` (same with a
`/health` live monitor). All three take the lock with `CreateNew`, hold it ≤ 12 min, kill every
engine process at the end of the block, and refuse to start on a port that is already open.

### 10.1 colibri — qwen38 engine on Vulkan: it does run on this card

Serve command (per block; the port differs per block):

```bat
cd /d D:\Ai_Progs\colibri
set COLI_VULKAN=1
set COLI_PREFIX_STORE=0
py -3 coli serve --model D:\Ai_Progs\colibri-models\Qwen4-35B-A3B.colibri --ctx 4096 --port 8725
```

Measured request — the model id is `qwen4-35b-a3b-colibri`, read from `GET /v1/models` (also printed
by `coli serve`); anything else is still a 404:

```json
POST /v1/completions
{"model":"qwen4-35b-a3b-colibri","prompt":"<prompt.txt, 2388 bytes>","max_tokens":128,
 "temperature":0.0,"top_p":1.0,"stream":true}
```

**It is the GPU, not a CPU path** (engine log, 4k block, verbatim):

```
[VK] ready: AMD Radeon RX 5700 XT, compute qfam 0, memtype 2, fused gate+up, absorb attention,
     tiled GEMM from S=2 and S*O>=4096, staged uploads, subgroups of 64
[VK] qwen38 chain: 40 of 40 layers on the device (1.70 GiB), 0 on the CPU (free 7.21 GiB, reserve 1.00 GiB)
[VK] tier qwen38: on, AMD Radeon RX 5700 XT, budget 3.27 GiB = 2640 experts of 1.2 MiB
[VK] tier qwen38: host pool on, 10240 experts in 12.50 GiB of system RAM the device reads over PCIe
[VK] tier qwen38: warm start, 10240 experts in 30.2s (0 from the history, 10240 more to fill the device)
resident weights loaded in 1.1s | RSS after load: 14.89 GB
OpenAI-compatible API listening on http://127.0.0.1:8725/v1
```

and per turn: `[VK] tier qwen38 turn: device 246023 of 247608 routed experts (99.4%) | CPU RAM hits 0,
disk loads 0 | ... host pool: every expert (12.36 GiB of 12.50 GiB)`. Experts in system RAM read over
PCIe is the design; the dense chain, the attention and the expert tier are all on the card. Sampler:
**VRAM dedicated peak 7521 MiB**, WDDM shared peak 13619 MiB (the 12.5 GiB host pool shows up as
shared GPU memory).

**4096** — block `col4k-b2`, lock `engines-external 18:48:44 12`, bg CPU max 12.7 % mean 9.4 %
(17 samples), VRAM dedicated peak 7521 MiB / WDDM shared peak 13619 MiB: load **48.72 s**,
engine `/profile` turn `wall_s 29.265` for `prompt_tokens 517` + `completion_tokens 128`
(`forwards 118`), first content chunk at **21.36 s** → **pp 24.2 tok/s**; chunks 32→128 span 8.90 s →
**tg 14.4 tok/s** (the engine's own `127 / (29.265 − read)` agrees to 1 %).

**32768** — block `col32k-b2`, lock `engines-external 19:01:23 12`, bg CPU max 16.1 % mean 13.0 %
(16 samples), VRAM dedicated peak 7279 MiB / WDDM shared peak 13610 MiB: the same line with
`--ctx 32768`. Load **43.54 s**, turn `wall_s 30.515`, `forwards 127`, ttft 21.96 s →
**pp 23.5 tok/s**, **tg 13.3 tok/s**, `tg(4k)/tg(32k) = 1.08`. No `--kv` or `--basinkv` was needed:
the engine moved its budget instead — tier down to **2016 experts in 2.51 GiB**, host pool down to
**8224 experts in 10.00 GiB**, `1.41 GiB of RAM left for the KV and state`. 32k costs it almost
nothing in decode and ~3 % in prefill.

**MTP-3** — block `col4k-mtp3`, lock `engines-external 18:55:13 12`, bg CPU max 22.3 % mean 13.4 %
(19 samples), VRAM dedicated 7789 MiB / shared 13610 MiB: the same serve line plus
`set Q38_MTP=1` and `set Q38_MTP_DRAFTS=3`. The engine confirms three draft positions:

```
[qwen38 MTP] turn 2: 2.05 tokens/forward (62 forwards per 127 tokens) | acceptance 42.2% (54/128 drafts)
             | fixed depth, by position: 1 81.4% (35/43) 2 44.2% (19/43) 3 0.0% (0/42)
```

Load 47.99 s, pp 23.5 (ttft 21.97 s), **tg 9.4 tok/s** — a **35 % loss** against 14.4. Position 3 never
accepted a single token, so the third draft slot is pure verify cost on this model/card.

**The two failures from the last session, resolved:**

1. **HTTP 400 — it was my harness, not the engine.** `Get-Content prompt.txt -Raw` returns a string
   that carries the provider's ETS note properties (`PSDrive`, `PSProvider`, …), and `ConvertTo-Json`
   serialises them: the "prompt" went out as a **2,575,960-character object graph**
   (`{"prompt":{"value":"The RX 5700 XT is…","Root":"G:\\","Drives":"C D E F G",…}}`) and the gateway
   answered `400`. PowerShell's `WebException` does not show the body, which is why the first attempt
   looked like a mystery. Fixed with `[System.IO.File]::ReadAllText` (2,502-char body) plus a
   body-length assertion; every block before the fix is listed in §10.4.
2. **The `0xC0000409` / `[VK] host pool off: no room past the RAM it leaves` fail-fast did not
   recur**, and it is a RAM precondition, not a flag: the host pool wants 12.5 GiB plus the state the
   engine allocates later. Every colibri block was started only after `Get-Process` showed no
   `llama-server`/`strata-poly`/`qwen38` **and** free physical RAM was ≥ 16 GiB (it was 20.3–22.9 GiB
   at start), and `COLI_VK_HOST_POOL_IMPORT` stayed at its default `1` — the `=0` workaround was
   never needed. The old failure is what happens when a block starts with another agent's
   llama-server holding 13 GiB, which is exactly what I did not do.
3. `coli bench` still refuses the family (`coli bench is not wired for Qwen3.8-Flash-Next`), so the
   custom HTTP client remains mandatory.

### 10.2 PolyStrata — the RDNA1 HIP build: it runs, and it is the fastest decode on this card

Command, 4k base (block `poly4k-b2`) — one-shot, not `--serve`:

```bat
cd /d D:\Ai_Progs\polystrata
strata-poly.exe ^
  --model F:\models_llm\qwen4\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf ^
  --shard F:\models_llm\qwen4\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf ^
  --max-context 4096 ^
  --tokens @D:\Ai_Progs\Zluda\bench\qwen4_engines\prompt_ids.txt --max-new 128 ^
  --expert-profile D:\Ai_Progs\Zluda\bench\qwen4_engines\logs\poly4k-b2\poly4k-b2.base.prof ^
  --no-draft --lookup 0
```

MTP-3 = the same line with `--mtp-window 3` in place of `--no-draft --lookup 0`.
32768 = `--max-context 32768`, nothing else changed. `--tokens` is used rather than `--serve`
because `--serve` speaks a pipe protocol, not HTTP; the weights, the 517 prompt ids and the 128-token
budget are identical, and the engine's own report line carries load, pp and tg.

**Flags that mattered:**

* `--lookup 0` is the one that is easy to miss. **`--no-draft` alone does not stop the n-gram
  lookahead**: with it left on, the very same run reports `112 of 112 guessed tokens right` and
  tg **49.4–61.5** tok/s instead of 36.8. That is the repeat predictor cashing in on the prompt's
  repeated paragraph, not decode. Every "base" row above therefore carries `--lookup 0`.
* `--mtp-window 3` prints `MTP window 3 (cumulative confidence threshold 0.52)` and is a separate
  knob from `--window` (which stays at 8).
* `--expert-profile` is read **and written back on exit**, so every run gets a fresh copy of
  `profiles\qwen4exp-40x256.prof`; otherwise variant 2 inherits variant 1's cache choice.
* `--threads` left at its default (11 threads, 70 % of 16 logical CPUs). `--vram-reserve-mib` left at
  its default (effective reserve 304 MiB; 592 MiB in the MTP run). `--kv` and `--basinkv` were not
  needed even at 32768.

**Where the numbers come from:** load, pp and tg are all on the engine's own report line —

```
strata-poly: loaded in <load> s; <n> of <n> routed experts in VRAM (<GiB>), 11 CPU threads
prompt 517 tokens <pp> tok/s, generated 128 tokens <tg> tok/s (length); experts from VRAM <pct>%, ...
```

Its `<tg>` is the decode phase alone (load and prompt excluded, no separate 3-second window), which is
the closest this engine offers to the llama.cpp `tg` cell — it is not total/total.

**It is the GPU:** `strata-poly: GPU device 0 of 1`, `Windows budgets 7383 of this card's 8176 MiB`,
`loaded in 4.4 s; 2134 of 10240 routed experts in VRAM (2.6 GiB), 11 CPU threads`, and the sampler's
**dedicated-VRAM peak 6910–6915 MiB** in every PolyStrata block. There is no CPU fallback anywhere in
its log, and one did not happen.

| block | ctx | variant | load s | pp tok/s | tg tok/s | experts in VRAM | output vs base |
|---|---:|---|---:|---:|---:|---|---|
| `poly4k-b2` | 4096 | base (`--no-draft --lookup 0`) | 10.2 | **177.5** | **36.84** | 1912/10240 (2.4 GiB) | — |
| `poly4k-b2` | 4096 | `--mtp-window 3` | 3.9 | 157.4 | 34.32 | 1829/10496 | diverges at token 2 |
| `poly32k-b1` | 32768 | base | 4.4 | **208.3** | **37.77** | 2134/10240 (2.6 GiB) | identical to 4k |
| `poly32k-b1` | 32768 | `--mtp-window 3` | 3.5 | 190.6 | 46.36 | 1846/10496 | diverges |
| `poly4k-b1` | 4096 | cold page cache, lookup left on | 43.2 | 16.2 | 49.39 | 1914/10240 | — |

Per-block observation, as required:

* `poly4k-b2`: lock `engines-external 18:34:37 12`, bg CPU max **19.1 %** mean 11.3 % (12 samples),
  VRAM dedicated peak **6910 MiB**, WDDM shared peak **829 MiB**.
* `poly32k-b1`: lock `engines-external 18:36:58 12`, bg CPU max **17.4 %** mean 10.8 % (6 samples),
  VRAM dedicated peak **6915 MiB**, WDDM shared peak **829 MiB**.
* `poly4k-b1`: lock `engines-external 18:31:16 12`, bg CPU max **10.8 %** mean 8.4 % (17 samples),
  VRAM dedicated peak **6915 MiB**, WDDM shared peak **813 MiB**. (Its `.log` is empty — the first
  version of my log helper crashed after the run; the job output is the record.)

**Reading it:**

* **Decode is the surprise: 36.8 tok/s at 4k and 37.8 at 32k, 1.8× llama.cpp Vulkan's 20.1** — with
  only 1912/10240 (4k) and 2134/10240 (32k) routed experts in VRAM and the rest computed on 11 CPU
  threads. The engine's own split at 4k: `experts from VRAM 45.9 %, CPU experts 3.3 ms/token, router
  wait 2.8 ms/token, 1589 experts swapped into VRAM`.
* **Prefill is the weak spot, and it is page-cache dependent:** 177.5 tok/s at 4k and 208.3 at 32k
  warm, but **16.2 tok/s on the first, cold run** (load 43.2 s instead of 10.2). The 25.8 GiB of
  GGUFs do not fit in 32 GiB of RAM and the engine streams expert blocks from the SSD
  (`PLE table: 10304 rows asked, … 4029 SSD reads of 16764928 bytes, collect waited 1109.2 ms`), so
  its pp says as much about the page cache as about the engine — the §6.3 caveat, only stronger.
  Load time is likewise a cache number: 43.2 s cold, 10.2 s warm, 3.5–4.4 s hot.
* **`--mtp-window 3` works and is not a win.** 4k: 44/56 drafts accepted (78.6 %), tg 36.84 → 34.32
  (**−7 %**). 32k: 62/62 accepted, tg 37.77 → 46.36 (**+23 %**). One run each, and the MTP path is
  not output-equivalent (its 128 ids part from the base run's at the second token), so the *sign* of
  the effect is not settled by two runs; what is settled is that it drafts and that acceptance is high
  (79–100 %). Note that this is the opposite of colibri's MTP-3, which lost 35 % at the same 4k
  context — same idea, different engine, different verdict.
* **Base output is bit-identical where it must be:** the 128 generated ids of `poly4k-b1` (cold),
  `poly4k-b2` base and `poly32k-b1` base are identical, and the engine-default run
  (`--window 8`, lookup on, `112 of 112 guessed tokens right`) reproduces the same 128 ids — so its
  guessing is lossless on this prompt.

### 10.3 What is still not comparable

* **colibri has no steady-state decode line.** tg is the engine's own turn wall (`/profile` `wall_s`)
  minus its own read phase (`/health` live `read_s`), cross-checked against the client's chunk
  arrivals after chunk 32 — they agree to 1 %. pp is `517 / read_s`; on the 32k block the engine's
  `read_s` equalled the client's time-to-first-chunk to within 5 ms, so the two clocks are the same
  clock and ~1 s of gateway admission is the only offset (visible in the 4k block: turn wall 29.265 s
  vs client 30.262 s).
* **The two engines are not doing the same work.** colibri runs a 10240-expert host pool in 12.50 GiB
  of RAM read over PCIe and 2640 (4k) / 2016 (32k) experts in VRAM; PolyStrata keeps 1912–2134 of
  10240 in VRAM and **computes the rest on the CPU**. Their numbers are not a kernel-vs-kernel
  comparison with each other or with llama.cpp; only the model, the prompt, the context and the
  token budget are shared.
* **The repeated paragraph in the prompt is load-bearing.** colibri's `[qwen38 lookup]` gate accepted
  10/21 drafts on the 4k run (1.09 tokens/forward) and 72/72 on one 32k run (2.31 tokens/forward);
  PolyStrata's `--lookup` does the same thing (112/112). Both engines' predictors are on by default,
  so the rows above are "engine as shipped" except where `--lookup 0` is written in the command line.
  This is why pure decode at 4k for Llama.cpp (no such predictor) and PolyStrata (predictor disabled
  by flag) are the two directly comparable decode numbers on the page.

### 10.4 Discarded blocks

* `col4k-b1` (lock `engines-external 18:40:19 12`): colibri came up on the GPU — load 50.89 s,
  `model id 'qwen4-35b-a3b-colibri'` — and the measured request got **HTTP 400**: the 2.5 MB body bug
  of §10.1. Not a row.
* `col4k-p2` (lock `engines-external 18:44:39 12`): the request-shape probe. It proved
  `{"model","prompt","max_tokens","temperature","top_p","stream"}` is accepted (HTTP 200, 8 chunks,
  ttft 834 ms) and then died on the same 2.5 MB body.
* `col32k-b1` (lock `engines-external 18:50:34 12`): measured, but **excluded** — bg CPU max
  **144.0 %** mean 44.4 %, because my own 4 Hz `/health` poller ran inside that block; the
  per-forward cost doubled (55 forwards in 9.7 s, against 127 forwards in 9.6 s on the clean block).
  It read pp 25.0 / tg 13.07 against the clean block's 23.5 / 13.3, i.e. the conclusion survives, but
  the clean `col32k-b2` is the row.

---

## 11. 2026-12-11 19:2x: the PolyStrata draft-depth sweep — **aborted before the first run, no rows**

Owner of this section: `mtp-sweep`. **This section contains no measurement of mine.** The owner
restarted DSH and ordered every block stopped; at that moment I had taken **no lock** (the file was
absent) and launched **no engine process**, so there was nothing to kill and nothing to release —
verified: `Get-Process strata-poly,qwen38,colibri,coli,llama-server` → 0, lock absent. I did not
touch `EXPERIMENTS_RDNA1.md`, `vault\*`, or git.

What *is* finished is the part that needs no GPU: the `--help` inventory (§11.1) and the file
availability check (§11.2). The sweep itself (§11.3) has **zero of the ~32 planned runs**, so the
owner's question — *does any draft depth beat plain decoding at 4k, and does a longer generation
change it* — is **still open**. The numbers reprinted in §11.4 are inherited from §10, not
re-measured.

### 11.1 Every drafting-related flag, per `strata-poly --help`

Read from the engine's own help (235 lines; the saved copy the task points at,
`bench\qwen4_engines\poly-help.txt`, does **not** exist — the copy that does is
`bench\qwen4_engines\logs\poly-help.txt`, and I re-ran `--help` to be current). Wording below is the
help's, trimmed.

| flag | what the help says it does | usable now? |
|---|---|---|
| `--mtp-window N` | "MTP draft block window size (1..`--window`; default: 8 on Qwen4 when `--window>=8`, else 4; also `STRATA_POLY_MTP_WINDOW`; 4 = legacy rollback)" | **yes** — native MTP head is in our GGUFs (the `--mtp-window 3` rows of §10 drafted, so the head loads) |
| `--window N` | "the most tokens that go through the model at once while an answer is written: the one that is known and guesses at the ones after it … (1 = no guesses; default 8, of which the block guesses 3, and 4 for GLM 5.3 Flash)". This is the **verify block width / outer ceiling** on `--mtp-window`, not the draft depth itself | yes |
| `--no-draft` | "do not run the block that guesses ahead" — the only way to switch drafting off entirely (see the trap below) | yes |
| `--lookup N` | "guess what followed an earlier repeat of the last N or more tokens (default 3, 0 = never)" — the **n-gram** predictor, independent of MTP | yes |
| `--draft-model PATH` | "external draft block (.gguf), Gemma 4 assistant (.gguf), or Qwen4 DFlash2 drafter (directory with config.json + model.safetensors, or .safetensors)" | partly — see §11.2 |
| `--dflash2 PATH` | "alias for `--draft-model PATH` (Qwen4 DFlash2 speculative drafter)" | same |
| `--dmtp DIR` | "opt-in Qwen4 DMTP cascade drafter directory (config.json + model.safetensors; co-loads with native MTP; also `STRATA_POLY_DMTP_DIR`; strictly opt-in)" | **no** — no such directory on this machine |
| `--dmtp-weights FMT` | DMTP projection weight format: auto/nvfp4/q8/bf16 | only with `--dmtp` |
| `--dmtp-full-window N` | DMTP layer-4 full-attention window cap | only with `--dmtp` |
| `--dmtp-conf-cut F` | DMTP cumulative confidence cutoff base (default auto = 0.35, 0.65x adaptive scale) | only with `--dmtp` |
| `--draft-head-q4` | "opt-in 4-bit (Q4_0) draft LM head copy for qwen4exp DFlash2/MTP (CUDA/HIP …; target head untouched)" | **yes** — no extra file, builds at load; untested here |
| `--draft-screen` | "opt-in universal 2-bit shortlist + exact rescoring draft head (CUDA/HIP; DFlash2, DMTP & MTP …; full 248K vocab, target head untouched)" | **yes** — no extra file; untested here |
| `--draft-vocab N` | the block guesses among the vocabulary's first N tokens (0 = all) | yes |
| `--draft-vocab-file PATH` | curated draft-vocabulary ids from a file | **no** — file not present |
| `--leviathan`, `--stochastic-mtp`, `--draw-temp F` | exact/Leviathan rejection sampling **for temperature > 0**; one-hot MTP rollback | yes, but irrelevant to a temperature-0 sweep |
| `--batch-mtp`, `--batch-mtp-cap N` | per-answer drafting under `--batch`, and a cap on drafted slots per step | only with `--batch`; not this experiment |
| `--tail-skip`, `--skip-weight`, `--route-top`, `--defer-rank`, `--cache-bias` | approximate-decode knobs (drop/overlap experts); not drafting, but they move answers | out of scope |

**Two things the help settles that §10 left implicit**

1. **The command-line trap is worse than §10 says.** On Qwen4 with the default `--window 8`,
   `--mtp-window` defaults to **8**, so **`--lookup 0` alone is not "no draft" — it is MTP-8.**
   The only true plain-greedy control is `--no-draft --lookup 0`. Any sweep that labels
   "`--lookup 0` baseline" without `--no-draft` is measuring MTP-8 and calling it a baseline.
2. **`--window` and `--mtp-window` are not the same knob**, and the help is self-contradictory about
   it: `--window 8` is documented as "of which the block guesses 3", yet `--mtp-window` defaults to
   8 under the same `--window 8`. Which one actually caps draft depth has to be read off the run's
   own draft statistics, not assumed.

### 11.2 What the model files allow

`F:\models_llm\qwen4\Qwen4-35B-A3B\` holds three files: the two Q2_K_XL shards we already benchmark,
and — **not previously noted in §10** — `mtp-Qwen4-35B-A3B-Q8_0.gguf` (2.01 GB), i.e. a **standalone
Q8_0 copy of the MTP block**. So `--draft-model` has a real `.gguf` target on this machine, in
addition to the native head in the shards: a Q8 drafter head (higher-precision drafts, separate load)
is testable without downloading anything. There are **no** `.safetensors`/`config.json` drafter
directories anywhere under `D:\Ai_Progs\polystrata`, so `--dflash2` and `--dmtp` are both out.

### 11.3 The sweep that was prepared, and did not run

Planned, all with `--lookup 0` except where stated; each configuration twice, fresh profile copy per
run, one-shot `--tokens @prompt_ids.txt --max-new N`:

```bat
:: control — the only true plain decode
--no-draft --lookup 0
:: the "lookup 0 baseline" as the task words it (this is MTP default 8, per §11.1)
--lookup 0
:: the sweep
--mtp-window 1 --lookup 0     --mtp-window 2 --lookup 0     --mtp-window 3 --lookup 0
--mtp-window 4 --lookup 0     --mtp-window 6 --lookup 0     --mtp-window 8 --lookup 0
```

at 4096 (8 configs × 2), then the best 2–3 depths plus `--no-draft` at 32768 (2 each), then the best
config at `--max-new 256` at both contexts against its `--no-draft` control. Harness: `run-poly2.ps1`
already has `base`, `mtp3`, `mtpdefault` (window 8) and passes unknown variants through as raw args;
depths 1/2/4/6 need a one-line addition to its `switch` (or a variant name carrying the flag pair).
Acceptance was to be read from the run's own draft line — §10's `44/56` and `62/62` prove the engine
prints accepted/attempted, and that number is the one a speedup has to be explained with.

### 11.4 Inherited context (from §10 — **not** re-measured here)

| ctx | variant | pp tok/s | tg tok/s | accepted/attempted |
|---:|---|---:|---:|---|
| 4096 | `--no-draft --lookup 0` | 177.5 | **36.84** | — |
| 4096 | `--mtp-window 3 --lookup 0` | 157.4 | 34.32 (−7 %) | 44/56 (78.6 %) |
| 32768 | `--no-draft --lookup 0` | 208.3 | **37.77** | — |
| 32768 | `--mtp-window 3 --lookup 0` | 190.6 | **46.36 (+23 %)** | 62/62 (100 %) |

**Status: no conclusion is drawn from this section.** The sign of the MTP effect at 4k, whether some
depth beats no-draft there, the 256-token behaviour, and the drafted-vs-plain token identity check
(§10 says the ids part at token 2, but that is a single pair of runs) all remain open. Rerun §11.3
when the card is free; the flag inventory above is what the rerun should be built on.

---

## 12. 2026-12-12 10:26 → 11:29: the sweep, run — **MTP-2 beats plain greedy by a third; the 37 tok/s headline is genuine plain decode**

Owner of this section: `mtp-sweep2`. Ten lock blocks, every one released inside its 12-minute lease,
none renewed in place. **94 engine runs: 48 clean rows, 10 warm-ups, 36 rejected** (reasons in §12.7).
Harness written for this: `bench\qwen4_engines\run-polysweep.ps1` (atomic `CreateNew` lock and the
3-second sampler come from `lib.ps1`, the same objects `run-poly2.ps1` uses). Full stderr, the
generated token ids (`.ids`) and the written-back profile of every single run are under
`logs\poly-b3` … `logs\poly-mdraft`; the report lines below are copied from those files, not retyped
from memory.

**The short answer.** A new depth sweep at 4096 finds one depth that beats plain greedy by 34 %:
**`--mtp-window 2`**, 51.01 tok/s against 37.98, with 62/63 drafts accepted in both runs and a 0.5 %
spread. At 32768 the same depth gives **51.46 against 38.65 (+33 %, acceptance 100 %)**. MTP-3 ties
MTP-2 at 4k but loses 17 % at 32k; MTP-4/6/8 are slow and unstable. **PolyStrata's 36.84/37.77 was
real plain decode** — those rows did carry `--no-draft` — but the "no draft" *label* trap is real
anyway: `--lookup 0` alone is MTP-8 and it is **11 % slower than greedy**, not identical to it.

### 12.1 The trap, checked first — `--lookup 0` alone is MTP-8, and it is *slower* than greedy

Block `poly-b3`, lock `mtp-sweep2 10:35:44 12`, 4096, 128 new tokens, interleaved in one window:

| command | tg tok/s (n=2/3) | what the engine prints |
|---|---:|---|
| `--no-draft --lookup 0` | **35.94, 36.85, 36.71** | no `MTP window` line, `+48 MiB (graphs=48 MiB)`, `0 of 0 guessed tokens right` |
| `--lookup 0` alone | **32.21, 33.54** | `MTP window 8 (cumulative confidence threshold 0.52)`, `+80 MiB (graphs=48 MiB, draft=32 MiB)`, `28 of 34` and `37 of 38 guessed tokens right` |

**They are not identical, and the difference is the drafting block.** `--lookup 0` alone allocates the
32 MiB draft reserve and drafts — it is MTP-8, exactly as the help says. So:

* The help is **not** misleading; the `--lookup 0` = "MTP-8" reading is confirmed on the engine's own
  evidence (draft reserve + `MTP window 8` + accepted drafts).
* But it *is* 11 % **slower** than plain greedy here, so the direction of the worry is inverted: a
  "baseline" taken as `--lookup 0` alone would have made PolyStrata look slower than it is, and the
  1.8× claim would have been *conservative*, not inflated.
* **§10's baseline was already the true control.** Its command block (§10.2) contains
  `--no-draft --lookup 0`, its stderr shows `0 of 0 guessed tokens right` and no draft reserve, and it
  reproduces here: 36.84 (§10) → 37.6 ± 1.0 (this section, n=9), 37.77 (§10) → 38.65 (n=2). **The
  36.84/37.77 numbers survive as plain-decode numbers.**
* One more trap for the record: `--no-draft` **alone** (n-gram lookup still on, its default 3) gives
  **88.08 / 86.74 tok/s with 112 of 112 guessed tokens right** on this prompt. That is the repeated
  paragraph being replayed, 2.3× plain decode, and it is *not* a decode number at all. Any run that
  does not say `--lookup 0` in the command line is telling you about the prompt, not the engine.

### 12.2 Depth × context × length

All rows: fresh copy of `profiles\qwen4exp-40x256.prof` per run, `--lookup 0`, `--tokens
@prompt_ids.txt` (517 ids), temperature 0 (the default). Two clean runs per cell, interleaved so drift
hits both; "spread" is (max−min)/mean of the two. `acc` is the engine's own
`N of M guessed tokens right`.

**4096, 128 new tokens** — `poly-g4k`, lock `mtp-sweep2 10:54:03 12`, bg CPU max 220 % over the whole
block but every row below is from a run window under 13.5 % (the harness now gates each run on a quiet
window and rejects the rest):

| depth | tg run 1 | tg run 2 | mean | spread | acc (run 1 / run 2) | vs greedy |
|---|---:|---:|---:|---:|---|---:|
| `--no-draft` (greedy control) | 37.37 | 38.59 | **37.98** | 3.2 % | — | 1.00 |
| `--mtp-window 1` | 37.65 | 36.52 | 37.09 | 3.0 % | 0/0, 0/0 (drafts nothing) | 0.98 |
| **`--mtp-window 2`** | **51.14** | **50.87** | **51.01** | **0.5 %** | 62/63 (98.4 %), 62/63 (98.4 %) | **1.34** |
| **`--mtp-window 3`** | **50.03** | **52.58** | **51.31** | 5.0 % | 78/85 (91.8 %), 74/80 (92.5 %) | **1.35** |
| `--mtp-window 4` | 41.79 | 42.75 | 42.27 | 2.3 % | 54/73 (74.0 %), 51/65 (78.5 %) | 1.11 |
| `--mtp-window 6` | 32.32 | 42.79 | 37.56 | **27.9 %** | 37/38 (97.4 %), 43/45 (95.6 %) | 0.99 |
| `--mtp-window 8` | 38.59 | 40.30 | 39.45 | 4.3 % | 43/50 (86.0 %), 37/41 (90.2 %) | 1.04 |
| `--lookup 0` (= default MTP-8), other window | 32.21 | 33.54 | 32.88 | 4.0 % | 28/34 (82.4 %), 37/38 (97.4 %) | 0.87 |
| `--no-draft` + lookup on | 88.08 | 86.74 | 87.41 | 1.5 % | 112/112 (100 %), 112/112 | (n-gram, not decode) |

Greedy replicated across all windows, n=9: 35.94, 36.71, 36.85, 37.33, 37.37, 38.03, 38.40, 38.59,
39.07 → **37.6 ± 1.0 (1 sd, range 35.94–39.07)**.

**32768, 128 new tokens** — `poly-h32k`, lock `mtp-sweep2 11:03:54 12`, bg CPU max 15.7 %, the
cleanest block of the session:

| depth | tg run 1 | tg run 2 | mean | spread | acc | vs greedy |
|---|---:|---:|---:|---:|---|---:|
| `--no-draft` | 38.67 | 38.62 | **38.65** | 0.1 % | — | 1.00 |
| **`--mtp-window 2`** | **51.47** | **51.45** | **51.46** | **0.04 %** | 62/62 (100 %), 62/63 (98.4 %) | **1.33** |
| `--mtp-window 3` | 42.26 | 43.00 | 42.63 | 1.7 % | 52/67 (77.6 %), 55/73 (75.3 %) | 1.10 |

The four report lines the two tables are built on, verbatim from the stderr logs (the other 44 clean
rows are the same shape, one line each, in their own files):

```
poly-g4k.nodraft.r2:   prompt 517 tokens 206.4 tok/s, generated 128 tokens 37.37 tok/s (length); experts from VRAM 50.9%, CPU experts 2.5 ms/token, router wait 2.7 ms/token, 1583 experts swapped into VRAM, 0 experts uploaded ahead for 0 uses, 0 left out, 0 of 0 guessed tokens right
poly-g4k.mtp2.r1:      prompt 517 tokens 196.1 tok/s, generated 128 tokens 51.14 tok/s (length); experts from VRAM 43.5%, CPU experts 2.9 ms/token, router wait 1.7 ms/token, 1611 experts swapped into VRAM, 0 experts uploaded ahead for 0 uses, 0 left out, 62 of 63 guessed tokens right
poly-h32k.nodraft.r2:  prompt 517 tokens 212.3 tok/s, generated 128 tokens 38.67 tok/s (length); experts from VRAM 45.6%, CPU experts 2.9 ms/token, router wait 2.8 ms/token, 1727 experts swapped into VRAM, 0 experts uploaded ahead for 0 uses, 0 left out, 0 of 0 guessed tokens right
poly-h32k.mtp2.r1:     prompt 517 tokens 214.6 tok/s, generated 128 tokens 51.47 tok/s (length); experts from VRAM 44.6%, CPU experts 3.0 ms/token, router wait 1.7 ms/token, 1550 experts swapped into VRAM, 0 experts uploaded ahead for 0 uses, 0 left out, 62 of 62 guessed tokens right
```

**Generation length 256** — the owner's hypothesis (a longer run amortises the drafter) is **not**
what happens; the opposite at 32k:

| ctx | depth | tg run 1 | tg run 2 | mean | acc | vs its greedy |
|---:|---|---:|---:|---:|---|---:|
| 4096 | `--no-draft` | 40.53 | 34.45* | 37.5 | — | 1.00 |
| 4096 | `--mtp-window 2` | 54.05 | 50.31* | 52.2 | 126/127 (99.2 %), 126/127 | **1.39** |
| 4096 | `--mtp-window 3` | 54.28* | 38.34* | 46.3 | 157/166 (94.6 %), 106/145 (73.1 %) | 1.23 |
| 32768 | `--no-draft` | 40.51 | 41.42 | 41.0 | — | 1.00 |
| 32768 | `--mtp-window 2` | 44.60 | 44.69 | **44.65** | 107/132 (81.1 %), 96/118 (81.4 %) | **1.09** |
| 32768 | `--mtp-window 3` | 57.81 | 43.28 | 50.5 | 159/172 (92.4 %), 112/142 (78.9 %) | 1.23 |

\* thin-VRAM regime (CPU experts 5.4–6.2 ms/token instead of 3.1–3.4); it is listed for completeness,
the same-regime pair is the one to read. The 32768/256 rows were re-measured in the good regime
(`poly-k32k256`, lock `mtp-sweep2 11:19:13 12`, bg CPU max 8.0 %) precisely because the first pass had
mixed the two regimes; `poly-j32k256`'s thin-regime rows (nodraft 34.48/34.54, mtp2 41.20) are not in
the means, its two mtp3 rows are in the good regime and are used.

**Reading the length test:** at 4k the ratio is flat — on the same-regime pair 40.53 greedy vs 54.05
MTP-2 is **1.33×**, against 1.34× at 128 tokens; the 1.39 in the mean comes from mixing regimes. This
engine's `tg` already excludes load and prompt, so there is no fixed cost for a longer run to
amortise. At 32k the ratio **falls** from 1.33 to 1.09, and the acceptance number says why: MTP-2
accepts 62/62–62/63 at 128 tokens but only 96–107 of 118–132 (81 %) at 256. The drafter is accurate on
the first ~128 tokens of this answer and progressively less so afterwards, and at 32k it starts from a
lower base.

### 12.3 What the acceptance numbers explain

Speed tracks acceptance almost exactly, per draft slot:

* **MTP-2, 1 draft per step**: 98–100 % acceptance at 128 tokens → 1.33–1.34×. 81 % at 32k/256 →
  1.09×. This is the one depth whose two runs agree to 0.04–0.5 %, i.e. it is *predictable*.
* **MTP-3, 2 drafts per step**: 75–92 % acceptance. It buys more tokens per forward (2.4–2.6) but pays
  a wider verify. At 4k it ties MTP-2 (51.31 vs 51.01, spread 5 % vs 0.5 %); at 32k it loses 17 %
  (42.63 vs 51.46) because acceptance falls to 75–78 % while the verify pass still costs the same.
* **MTP-4/6/8**: 74–97 % acceptance but 1.04–1.11× at best and a 28 % spread at depth 6 — more drafts
  are being attempted than the block can repay. This is the same shape as colibri's MTP-3 (§10.1:
  position 3 never accepted) and llama.cpp's MTP-3 loss (§2), just at a different depth.
* **The engine prints acceptance on its ordinary report line** (`N of M guessed tokens right`); no
  verbose flag is needed. That is the number every row above is explained with.

### 12.4 Output identity — the drafting is lossless; the *expert cache* is what moves the tokens

This was the part that could have killed the whole idea, and the answer is better than §10's.

First, the control that §10 never ran: **plain greedy is not reproducible run to run** without
`STRATA_FREEZE_EXPERTS=1`. Within `poly-g4k`, two identical `--no-draft --lookup 0` runs part at
**token 2**; across windows, `poly-b3`'s greedy parts from `poly-g4k`'s at **token 24**. Two runs of
the same command give different text. The engine says why on the report line: `1490–2057 experts
swapped into VRAM` and `experts from VRAM 43–56 %` — the expert split is chosen at load from whatever
free VRAM the card reports, which on this box moves by hundreds of MiB between runs (DWM, the browser,
the DSH GUI). Different split → different rounding → a flipped argmax, and the whole 128-token answer
is a different text from that token on.

With the split frozen (`STRATA_FREEZE_EXPERTS=1`, block `poly-lid`, lock `mtp-sweep2 11:21:49 12`,
report line shows `0 experts swapped into VRAM`), **seven runs — no-draft ×3, MTP-2 ×2, MTP-3 ×2 —
produce the identical 128 ids, byte for byte**:

| run | ids | first diff vs `--no-draft` r2 |
|---|---|---|
| `--no-draft` warm-up / r2 / r3 | 128 | none / — / none |
| `--mtp-window 2` r1 / r2 | 128 | **none** / **none** |
| `--mtp-window 3` r1 / r2 | 128 | **none** / **none** |

**So PolyStrata's MTP does not fork at token 1 the way llama.cpp's does.** The accepted drafts are
exactly the tokens greedy would have produced; it is a true speculative decoder with lossless
verification, and §10's "the MTP path is not output-equivalent (parts at token 2)" was the expert
cache, not the drafting. The practical consequence is the reverse of a defect: **the drafting is
reproducible, the engine around it is not.** Anyone comparing outputs must set
`STRATA_FREEZE_EXPERTS=1` — and should expect to pay for it: frozen greedy measured 32.32/34.56
against 37.6 unfrozen in this session (that block's per-run windows were quiet, but the block as a
whole was not, so treat the size of the penalty as indicative: a frozen split cannot re-rank experts
and is a worse cache by construction, not a better one). Drafting still paid under the freeze — MTP-2
45.65 vs 33.44, +37 %.

### 12.5 Recommendation

* **Short prompts / interactive (≤ 8k context): `--mtp-window 2 --lookup 0`.** 51.0 tok/s against
  37.98 greedy, **+34 %**, acceptance 98.4 %, run-to-run spread 0.5 %. This is the default I would
  ship. MTP-3 is statistically tied at 4k (51.31) but five to ten times noisier and 17 % worse as soon
  as the context grows, so it is not worth the extra knob.
* **Long context (32k): `--mtp-window 2 --lookup 0`, and nothing else.** 51.46 against 38.65,
  **+33 %**, acceptance 100 %, spread 0.04 %. MTP-3 collapses to +10 % there; do not carry a 4k-tuned
  depth into 32k.
* **Long answers at long context: expect the win to shrink.** At 32k/256 tokens MTP-2 is worth only
  **+9 %** (44.65 vs 41.0) because acceptance drops to 81 %. If the workload is long generations at
  32k, speculative drafting is a modest win, not a third.
* **PolyStrata's headline 37 tok/s survives as a plain-decode number.** True greedy is **37.6 tok/s
  at 4096 (n=9, range 35.94–39.07)** and **38.65 at 32768 (n=2, 0.1 % apart)**, measured with
  `--no-draft --lookup 0`, verified as drafting-free on the engine's own line. Against llama.cpp
  Vulkan's 20.1/19.9 that is **1.87× at 4k and 1.94× at 32k** — the 1.8× claim holds and is slightly
  conservative. **With MTP-2 it becomes 2.54× at 4k and 2.59× at 32k.**
* **Never quote `--lookup 0` alone as a baseline.** It is MTP-8 (−11 % vs greedy), and `--no-draft`
  alone is the n-gram predictor (+132 % on this prompt). The only plain-decode command is
  `--no-draft --lookup 0`.

### 12.6 What this changes in §10 and §11

1. **§10.2's MTP-3 rows were single runs and the 4k one does not reproduce.** Its 4k row
   (34.32, "−7 %") is a one-off: with two clean runs MTP-3 at 4k is 50.03/52.58, a **+35 % win**, not
   a loss. Its 32k row (46.36, "+23 %") is the right sign but the wrong depth — MTP-2 gives 51.46
   there, and MTP-3's second clean run is 43.00.
2. **§10.2's claim that the MTP path is not output-equivalent is withdrawn** (§12.4). It is
   output-identical under a frozen expert split; the divergence it saw was the dynamic expert cache.
3. **§11.1's reading of the trap is confirmed and sharpened**: `--lookup 0` alone is MTP-8 (proved by
   the draft reserve and the accepted-draft count), but §10's own base rows were not that — they
   carried `--no-draft` and are the true control.
4. **§11.3's plan is superseded by §12**; §11.1's flag inventory stands and was used as written.

### 12.7 Method record, purity and discards

Lock lines, in order: `mtp-sweep2 10:35:44 12`, `10:39:54`, `10:45:33`, `10:54:03`, `11:03:54`,
`11:07:03`, `11:10:25`, `11:19:13`, `11:21:49`, `11:26:35` — every one removed at the end of its
block; `Get-Process strata-poly` was zero between blocks. VRAM dedicated peak 6897–7006 MiB, WDDM
shared peak 801–887 MiB in every block. Two harness bugs of my own cost one block and mislabelled
another, and are recorded because they are the kind that silently fakes a result: a `$PROF`/`$prof`
and `$IDS`/`$ids` collision (PowerShell is case-insensitive) ran six runs without their profile and
with a corrupted argv (`poly-b2k`, all rows discarded, no engine output was used), and a
`$lock`/`$LOCK` collision made the harness report `LOCK CHANGED/lost during run: 'FREE'` for `poly-b3`
although the lock file was present with my line the whole time (verified after the block; those rows
are valid and are used).

Another workload came and went on the box during the session (bg CPU peaks of 165–220 % at
10:47–10:50, 11:12–11:15, 11:23–11:25 — not mine, not an engine; the sampler sees it as "other"), so
the harness was changed to gate **each run** on a quiet window and to reject a run afterwards on three
independent signs: bg CPU > 25 %, prompt throughput < 185–200 tok/s (cold page cache: 16–150 tok/s vs
208–222 warm), and CPU-expert time > 4.2 ms/token (the thin-VRAM regime: 30–34 % of experts in VRAM
instead of 45–56 %). 36 of 94 runs were rejected by those rules and are in the JSON with their reason;
the `--no-draft` baseline was re-measured inside every window it is compared in rather than carried
between windows.

Also rejected, and worth knowing: **`--mtp-window 4` never prints the `MTP window N` line** (0 of its
6 runs; depths 1, 2, 3, 6 and 8 print it in all 6/18/16/6/6 runs) although it does draft — do not read
the absence of that line as "drafting off". And the first block of the session (`poly-d4k`) has a
cold/contended first pass (pp 73–191, CPU experts 5.6–10.1 ms/token) and a warm second pass (pp
203–215, 2.8–3.1 ms/token) inside the same block; only the warm pass is in the tables.

**Optional extra, done (§11.2's Q8 head):** `--draft-model F:\models_llm\qwen4\Qwen4-35B-A3B\mtp-Qwen4-35B-A3B-Q8_0.gguf`
loads and drafts — it prints `MTP window 8` and reports `58 of 58` / `75 of 78` accepted, at
**35.95 / 52.73 tok/s** (`poly-mdraft`, lock `mtp-sweep2 11:26:35 12`, greedy in the same block
39.07/38.40). It is the same depth-8 shape as the in-file head and no better than MTP-2; the Q8 head
was not swept deeper and is not a recommendation. It does prove `--draft-model` works with the 2.01 GB
GGUF if someone wants to try a better drafter later.

---

## 13. 2026-12-12 11:50 → 13:14: **128k and 256k both run on the 8 GB card — dense KV at 28.3 tok/s, `--basinkv` at 42.0 tok/s, and the tax is prefill**

Owner of this section: `strata-longctx`. Nine lock blocks, all released; **two of them overran their
12-minute lease** (both were single 110k-token prefills that cannot fit a lease — §13.8 says exactly
which and why). The card was otherwise idle; `Get-Process strata-poly` was zero between blocks.

**The one-line answer.** Yes — at both lengths, and the 3.2/6.4 GiB KV arithmetic is real but is not
the obstacle it looked like, because the engine grows the cache instead of reserving it. What breaks at
128k is not fit but the **expert cache**: dense f16 KV eats 75 % of it and decode falls to **28.34 tok/s**
from 38.65 at 32k. `--basinkv` — sparse KV offload, quest index, int8 host storage, **not** `-qsa` —
holds the VRAM KV at **122.2 MiB (128k) / 204.1 MiB (256k)** and gives decode back: **42.02 tok/s at
128k, 42.36 at 256k**, i.e. *faster than the 32k dense baseline*, at the price of **−41.6 % prefill**.
It works on gfx1010 and it is bit-exact against dense at 4k.

### 13.1 Every flag that touches the attention cache, from the engine's own help

`logs\poly-help.txt`, 241 lines, read in full. The KV-relevant ones, cheapest-first reading order:

| flag | help text, trimmed | opt-in? | what it actually did here |
|---|---|---|---|
| `--max-context N` | "tokens the attention caches hold (default 8192)" | no | the cap only. **It does not allocate at load** (§13.2) |
| `--kv-whole` | "give the attention caches VRAM for the whole context at load (default: as the conversation grows, the expert cache having the rest until then)" | yes | the decisive probe: forces the full reservation, and thereby shows its price |
| `--kv-resident N` | "attention-cache cells kept resident in VRAM, **streaming the rest from host RAM** (default: 0 = all of them in VRAM; with `--kv-whole`, fully resident)" | yes | exact streaming; arithmetic in `KV_CACHE_OPTIONS.md` §0.4 puts it at ~6 tok/s at 128k. Not run as a solution |
| `--basinkv` (alias `--kv-sparse`) | "opt-in BasinKV **sparse KV offload + lookahead prefetch** (qwen35moe / clover_moe / **qwen4exp** / inkling2, CUDA/**HIP**). Keeps a fixed FP16 hot slab in VRAM and offloads full history to pinned RAM with GPU block summary index" | yes | **the path that works** (§13.5) |
| `--basinkv-resident N` | hot-slab tokens per layer, multiple of 256 ≥ 256 (default **2048**) | yes | 4096 = 2× the slab, +40 MiB GPU, identical 128 ids at 4k |
| `--basinkv-cap N` | max cold blocks admitted per KV head per step, 1..64 (default 8) | yes | not swept |
| `--basinkv-index quest\|sphere` | GPU block index: **quest** (INT8 shrunk-box, default) or sphere (INT4 WHT) | yes | left at quest |
| `--basinkv-kv-quant int8\|wht_int4` | host KV storage format: **int8** (default) or wht_int4 | yes | left at int8 |
| `--basinkv-qsa` | "pick BasinKV's blocks with **the model's own QSA indexer** … keeps trunk indexers resident; **eager decode, no CUDA graph**" | yes | works, +4.9 % decode at 32k, but it re-admits the model's indexer cache (§13.5.3) |
| `--basinkv-alpha/-beta` | quest radius weight / sphere radius weight | yes | defaults |
| `--kv fmt` | "the K and V attention caches' **format** … fp16 (default) … q8_0 (half the KV VRAM) … q4_0 (4-bit; **47 % smaller Host/PCIe footprint with `--kv-resident`**) … nvfp4 (Qwen4 on **CUDA SM80+**)" | yes | `q8_0` halves the VRAM reservation; **`q4_0` does not** on this build; `nvfp4` is CUDA-only, so not available on gfx1010 |
| `--vram-pool` | "claim the card's VRAM once … move it between the expert cache and the attention caches … (needs VMM)" | yes | **not runnable** — this card reports `VMM: no` |
| `--prompt-batch N` | "prompt tokens read at a time (default 1024); about 1.4 MiB of VRAM each" | no | the only lever that moved the prefill tax: **+3.8 %** war 2048 (§13.5.2) |
| `--window N` | "the most tokens that go through the model at once while an answer is written" — the **speculative verify block**, default 8 | no | **not a KV window**; PolyStrata has no sliding-window flag at all |
| `--prompt-cache` / `--conversation-cache-*` | checkpoints of a conversation, ~150 MB of **RAM** each | — | RAM, not VRAM; out of scope here |

`--basinkv`'s own report line is the thing to grep for; it prints the whole split:

```
strata-poly: Qwen4 BasinKV: 10 attn layers, resident 2048 tok (4 sink + 112 sparse + 12 local, B=16),
  cap=8, index=quest (alpha=0.25, beta=0.10), host=int8, UVA=on |
  GPU 204.1 MiB (hot 40.0 + idx 162.5 + meta 1.6), pinned RAM 2600.0 MiB
```

### 13.2 Load-only probes: **both contexts load, and the load probe is a trap**

Tiny prompt (2 ids), `--max-new 1`, everything else default. Fresh profile per run.

| ctx | KV | loads? | load s | experts in VRAM at load | notes |
|---:|---|---|---:|---|---|
| 131072 | f16, default | **yes** | 31.7 (cold) | 2114 of 10496 | the cache is **not** allocated up front |
| 262144 | f16, default | **yes** | 4.1 | 2126 of 10496 | idem — indistinguishable from the 128k probe |
| 131072 | f16, `--kv-whole` | **yes** | 1.9 | **0** | allocates 3.2 GiB; **no room left for experts** |
| 262144 | f16, `--kv-whole` | **yes** | 2.4 | **0** | 6.4 GiB reservation, still no refusal |
| 131072 | q8_0, `--kv-whole` | **yes** | 2.7 | 871 | half the reservation |
| 131072 | q4_0, `--kv-whole` | **yes** | 2.2 | 242 | **less than q8_0 leaves** — see §13.3 |
| 262144 | q8_0, `--kv-whole` | **yes** | 1.9 | **0** | |
| 262144 | q4_0, `--kv-whole` | **yes** | 2.4 | **0** | |
| 131072 | `--basinkv` | **yes** | — | 2301 | 122.2 MiB of GPU KV instead of 3,200 |
| 262144 | `--basinkv` | **yes** | — | 2238 | 204.1 MiB instead of 6,400 |

VRAM, stated the only way these 5-second runs can support it: **block peak dedicated 7333 MiB** for the
four probe-1 runs (card budget 7383 MiB of 8176, sampler 3 s → 1–2 samples per run, so a *per-run* peak
is not trustworthy and is not quoted), **8093 MiB** for probe-2, and **WDDM shared never above 1,122
MiB**. The load probes therefore say "it all fits on the card"; they do not say what it costs, which is
what the expert count says.

**The trap is the first two rows.** With no `--kv-whole`, `--max-context 262144` loads in 4 s and keeps
2,126 experts, exactly like 131072, because the default policy is "let the conversation grow and the
expert cache have the rest until then". A load-only probe therefore *cannot* answer "does the KV fit":
it answers "does the cap parse". The only cheap way to make the allocation visible is `--kv-whole`, and
what it shows is that **the allocation always fits and the expert cache is what pays** — every format at
256k, and f16 at 128k, leaves **0 of 10496 experts** in VRAM. No refusal, no `0xC0000409`, no error:
the engine simply moves everything to the CPU.

### 13.3 The KV cost, measured in expert slots (1.25 MiB each)

The engine never prints its KV size, so the calibration is: same command, same profile, one variable,
count the experts left in VRAM with `--kv-whole`.

| ctx | KV | experts in VRAM | Δ vs 4k | implied KV | vs nominal 25.00 KiB/token |
|---:|---|---:|---:|---:|---|
| 4096 | f16 | 2125 | — | — | — |
| 32768 | f16 | 1604 | 521 × 1.25 MiB = 652 MiB | **22.8 KiB/token** | −9 % (close, and the direction is the loader's, not mine) |
| 131072 | f16 | 0 | ≥ 2,663 MiB | ≥ 21.5 (saturated) | consistent |
| 131072 | q8_0 | 871 | 1,570 MiB | **12.4 KiB/token** | **exactly half** — matches the help's claim |
| 131072 | q4_0 | 242 | 2,360 MiB | **19.0 KiB/token** | **does not halve** — see below |
| 262144 | f16 / q8_0 / q4_0 | 0 / 0 / 0 | — | — | the cache cannot pay for any of them |

**The q4_0 anomaly, stated and not explained away.** The engine prints its own q4_0 layout —
`Qwen4 q4_0 KV cache: 576 bytes a row (288 K + 288 V)` — so the *dense attention* block is 44 % smaller
than f16's 1,024 B/row, and the help scopes the 47 % claim to the **host/PCIe** footprint under
`--kv-resident`, not to VRAM. Measured, q4_0's VRAM reservation at 128k is *larger* than q8_0's (242
slots left vs 871). One run each, so I will not claim a mechanism; what is safe to say is that **`q8_0`
is the `--kv` format that buys VRAM back on this build, and `q4_0` is not**. And yet at a *filled 32k*
window q4_0 beat f16 by 23 % (39.62 vs 32.19, with the VRAM hit rate at 78.6 % vs 60.0 %), so q4_0 does
help somewhere — the `--kv-whole` probe path and the grow-as-you-go path are apparently not the same
allocation. Unresolved, one run per cell; it does not change the verdict because `--basinkv` beats both.

### 13.4 The window actually filled: 110,000 tokens at ctx 131072, dense f16

Prompt: `prompt_110k_ids.txt`, 110,000 ids, built by `makelongctx.py` **from this model's own GGUF
vocab and merges** (248,320 tokens, 1537 unique paragraphs, 690,587 bytes of text, 3,940 distinct ids,
no repeated paragraph). `--no-draft --lookup 0`, fresh profile, `--max-new 128`.

| run | ctx | prompt | KV | wall | **pp** | **tg** | experts from VRAM | dedicated peak | shared peak |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `d128f16` | 131072 | 110000 | f16 dense | 460.7 s | **245.0** | **28.34** | 25.4 % | 7899 | 2855 |
| `d128basin` | 131072 | 110000 | `--basinkv` | 781.3 s | **143.0** | **42.02** | **90.7 %** | 7231 | 4197 |
| `d256basin` | 262144 | 110000 | `--basinkv` | 806.3 s | **138.4** | **42.36** | **90.4 %** | 7237 | 5477 |

Verbatim, the three report lines:

```
d128f16:   prompt 110000 tokens 245.0 tok/s, generated 128 tokens 28.34 tok/s (length); experts from VRAM 25.4%, CPU experts 0.0 ms/token, router wait 0.0 ms/token, 378 experts swapped into VRAM, 0 of 0 guessed tokens right
d128basin: prompt 110000 tokens 143.0 tok/s, generated 128 tokens 42.02 tok/s (length); experts from VRAM 90.7%, CPU experts 0.0 ms/token, router wait 0.0 ms/token, 1360 experts swapped into VRAM, 0 of 0 guessed tokens right
d256basin: prompt 110000 tokens 138.4 tok/s, generated 128 tokens 42.36 tok/s (length); experts from VRAM 90.4%, CPU experts 0.0 ms/token, router wait 0.0 ms/token, 1414 experts swapped into VRAM, 0 of 0 guessed tokens right
```

**Reading it.**

* **A filled 128k window costs dense f16 27 % of its decode**: 38.65 at 32k (§12, 517-token prompt) →
  32.19 at 32k filled (§13.5) → **28.34 at 110k**. The tax is not attention (1.5 % of the step,
  `KV_CACHE_OPTIONS.md` §1.4) and not the CPU experts (`0.0 ms/token`); it is that the 3.2 GiB KV
  shrinks the expert cache until only **25.4 %** of expert calls hit VRAM, against 60.0 % at 32k and
  42–56 % in §12.
* **Prefill does not degrade with depth at all** — 245.0 tok/s at 110k against 226.8 at 32k against 208.3
  at 517 tokens. That is the QSA indexer doing its job on the read side, and it is the strongest
  confirmation of the 1.5 % ceiling in the research note.
* **The real prefill constraint is the SSD, not the GPU.** `PLE table: 1,597,035 SSD reads of
  6,643,937,280 bytes, collect waited 256,721 ms` — 6.19 GiB read and **257 s of the 461 s wall
  waiting on it**, on a warm page cache. Every 110k prefill below pays the same ~255–280 s; that is
  55 % of a dense full-window prefill and it is why these runs are 8–13 minutes long.
* **WDDM shared climbs to 2,855 MiB** at 110k against 815 MiB idle, i.e. the "silent paging" signature.
  It is real overflow, and it is the price of the dense cache; with `--basinkv` the shared peak is
  higher still (4,197 / 5,477 MiB) but that is the **pinned host KV by design**, not a leak — the
  engine accounts for it (`pinned RAM 1300.0 / 2600.0 MiB`) and decode is faster, not slower.

### 13.5 The three structural options, head to head

#### 13.5.1 `--basinkv` (quest + int8, **not** `-qsa`) — the answer at 128k and 256k

| ctx | dense f16 pp / tg | `--basinkv` pp / tg | decode | prefill | VRAM KV |
|---:|---|---|---:|---:|---:|
| 4096 | 202.2 / 30.59 | 197.1 / 29.05 | **−5 %** | −2.5 % | 100 → 42.8 MiB |
| 32768 | 226.8 / 32.19 | 208.0 / 32.78 | **+1.8 %** | −8.3 % | 800 → 122.2 MiB |
| 131072 | 245.0 / 28.34 | 143.0 / 42.02 | **+48 %** | **−41.6 %** | 3,200 → 122.2 MiB |
| 262144 | not filled | 138.4 / 42.36 | — | — | 6,400 → 204.1 MiB |

The engine's own numbers for the slab: `GPU 122.2 MiB (hot 40.0 + idx 81.3 + meta 0.9), pinned RAM
1300.0 MiB` at both 32k and 128k, and `GPU 204.1 MiB (hot 40.0 + idx 162.5 + meta 1.6), pinned RAM
2600.0 MiB` at 256k. **Only the block index grows with context** (81.3 → 162.5 MiB); the hot slab is
40 MiB flat. That is why 42.02 at 128k and 42.36 at 256k are the same number: past the point where the
slab is full, context stops costing VRAM, and the expert cache stays at 2,238–2,301 slots all the way
to 256k.

**Quality gate (E1a / E4.1–2), ctx 4096, `STRATA_FREEZE_EXPERTS=1`, 128 new tokens, `--top-probs 5`:**

| variant | first-128 ids | argmax vs dense | dense argmax in sparse top-5 |
|---|---|---|---|
| `--no-draft --lookup 0` (dense) | `4DCD591AB08A0AD4` | — | — |
| `--basinkv` (2048) | **`4DCD591AB08A0AD4`** | **128/128 (100 %)** | **128/128 (100 %)** |
| `--basinkv --basinkv-resident 4096` | **`4DCD591AB08A0AD4`** | **128/128** | **128/128** |
| `--basinkv --basinkv-qsa` | **`4DCD591AB08A0AD4`** | **128/128** | **128/128** |

All four runs are **byte-identical**, including the qsa path, under a frozen expert split. That is the
gate the plan asked for and it passes: `--basinkv` on gfx1010 is not broken and, below/at the slab, it
is exact. It says nothing about 128k quality — at 4k every position is inside the slab or in the
exactly-materialised prompt — so the honest statement is: **the mechanism is validated, the 128k loss is
not measured.** The instrument for that is the NIAH variant in `KV_CACHE_OPTIONS.md` §4 E4.3, which this
session did not run.

#### 13.5.2 `STRATA_KV_PREFETCH=1` and `--prompt-batch` — one lever of the two works

32k prompt, ctx 131072, `--basinkv` throughout, prefill is the only thing being read:

| arm | pp tok/s | Δ vs control |
|---|---:|---:|
| `--basinkv` (control) | 208.0 | — |
| `--basinkv` + `STRATA_KV_PREFETCH=1` | **208.0** | **0.0 %** — the variable does nothing on this build |
| `--basinkv` + prefetch + `--prompt-batch 2048` | **215.8** | **+3.8 %** |

`STRATA_KV_PREFETCH=1` produced an identical wall clock (165.3 s in both arms) and identical tok/s, so
either this build does not read the variable or it has nothing to prefetch at 32k; either way **it is
not a lever here**. `--prompt-batch 2048` is: **+3.8 %** prefill for +1.4 MiB VRAM per extra batched
token. At 128k the tax is −41.6 %, so a 3.8 % recovery leaves ~38 % of it standing. **The prefill tax
of `--basinkv` is the price of admission on this card, and no flag I found buys it back.**

#### 13.5.3 `--basinkv-qsa` — works, marginally faster at 32k, re-admits the indexer cache

32k prompt, ctx 131072, same image:

| arm | pp | tg | GPU KV line |
|---|---:|---:|---|
| `--basinkv` (quest) | 208.0 | 32.78 | `GPU 122.2 MiB (idx 81.3)` |
| `--basinkv --basinkv-qsa` | 203.1 | **34.38 (+4.9 %)** | `GPU 41.5 MiB (idx 0.0)` + `trunk indexer resident (32768 blocks x 128 dim, ratio 4)` |

It runs, and at 32k it is 4.9 % faster in decode because the quest index is gone — but it buys that by
keeping the model's **own** indexer resident, which is the 5.00 KiB/token row the research note prices
at **640 MiB at 128k** against the 81.3 MiB quest index it deletes. At 32k that trade is invisible (the
indexer is ~160 MiB and the dedicted peak is unchanged at 7113 MiB); at 128k it would cost ~560 MiB
net, i.e. ~450 expert slots, to defend a 1.5 % decode ceiling. **Recommendation: stay on quest**, and
note the 4.9 % here is measured at a context where the trade is cheap — it is not a 128k number.
The plan's condition for opening this branch (E4 showing quest failing a quality check) was never met.

### 13.6 The context × KV table, one place

| ctx | depth (tokens) | KV option | loads? | pp tok/s | tg tok/s | ded peak | shared peak | experts from VRAM |
|---:|---:|---|---|---:|---:|---:|---:|---:|
| 4096 | 517 | f16 dense (control) | yes | 202.2 | 30.59 | 6914 | 816 | 42.8 % |
| 4096 | 517 | `--basinkv` | yes | 197.1 | 29.05 | 7011 | 865 | — |
| 4096 | 517 | `--basinkv --basinkv-qsa` | yes | 203.0 | 30.17 | 6914 | 820 | — |
| 32768 | 32768 | f16 dense | yes | 226.8 | 32.19 | 7764 | 1847 | 60.0 % |
| 32768 | 32768 | `--kv q4_0` | yes | 238.3 | 39.62 | 7827 | 1832 | 78.6 % |
| 32768 | 32768 | `--basinkv` | yes | 208.0 | 32.78 | 7113 | 3116 | 60.3 % |
| 32768 | 32768 | `--basinkv --basinkv-qsa` | yes | 203.1 | 34.38 | 7113 | 3116 | — |
| **131072** | **110000** | **f16 dense** | **yes** | **245.0** | **28.34** | 7899 | 2855 | **25.4 %** |
| **131072** | **110000** | **`--basinkv`** | **yes** | **143.0** | **42.02** | 7231 | 4197 | **90.7 %** |
| 131072 | 2 | f16 `--kv-whole` | yes | — | — | §13.2 | §13.2 | 0 (0 slots left) |
| 131072 | 2 | q8_0 `--kv-whole` | yes | — | — | §13.2 | §13.2 | 871 |
| 131072 | 2 | q4_0 `--kv-whole` | yes | — | — | §13.2 | §13.2 | 242 |
| **262144** | **110000** | **`--basinkv`** | **yes** | **138.4** | **42.36** | 7237 | 5477 | **90.4 %** |
| 262144 | 2 | f16 `--kv-whole` | yes | — | — | §13.2 | §13.2 | 0 |
| 262144 | 2 | q8_0 / q4_0 `--kv-whole` | yes | — | — | §13.2 | §13.2 | 0 / 0 |

Not measured, and named so nobody assumes it: 256k with the window **filled** (this session's deepest
256k point is 110,000 tokens = 42 % of the window), MTP-2 at 128k/256k, and the NIAH quality check.

### 13.7 Verdict

* **128k: yes, and usable.** Dense f16 KV runs a full 110k-token window at **pp 245.0 / tg 28.34**; the
  KV does not refuse, it evicts the expert cache (25.4 % hit rate) and costs you 27 % of decode against
  32k. With `--basinkv` the same window is **pp 143.0 / tg 42.02** — **+48 % decode for −41.6 %
  prefill**, and 42.02 is *above* the 38.65 this engine does at 32k without it.
* **256k: yes, and it costs nothing extra in decode.** `--basinkv` at ctx 262144 over the same 110k
  window: **pp 138.4 / tg 42.36**, KV VRAM **204.1 MiB**, pinned RAM 2,600 MiB, 2,238 expert slots.
  The window was not filled (42 %), which is the one thing this session leaves open.
* **The engine to use locally is PolyStrata with `--no-draft --lookup 0 --basinkv`** for anything at or
  beyond ~48k, and MTP-2 (`--mtp-window 2 --lookup 0 --basinkv`) is the obvious next thing to try:
  §12 measured +33 % on decode at 32k, and nothing in §13 suggests the draft head cares about the KV
  representation. **That combination is unmeasured and is the single most valuable follow-up.**
* **The cost, stated plainly:** at 128k a full-window prefill is **13 minutes** wall, of which
  257 s is SSD waits and ~530 s is attention+host-KV writes; the dense arm does the same prefill in
  7.7 minutes because it does not write through to pinned RAM. Below ~32k, `--basinkv` is pointless
  (−5 % decode at 4k, +1.8 % at 32k): turn it on where the KV actually binds, i.e. from ~48k.
* **The exact failure mode of dense f16 is not a crash, it is a silent one:** the engine loads at every
  context and never refuses — `--max-context 262144` with `--kv-whole` reports **0 of 10496 routed
  experts in VRAM**, prints its report line and finishes normally. Anyone reading only the load line
  would conclude 256k is free. It is not: it is 6.4 GiB of KV that the expert cache pays for, and the
  bill shows up as `experts from VRAM 25.4 %` in the report line and +2 GiB of WDDM shared.

### 13.8 Method record, the two lease overruns, and the files

**Blocks**, in order, owner `strata-longctx`, acquire → release, all twelve minutes or less except the
two noted: `probe1 12:10:42 → 12:12:00`, `probe2 12:13:10 → 12:14:04`, `depth32 12:14:51 → 12:20:09`,
`d128f16 12:21:03 → 12:28:53`, `smoke4k 12:31:01 → 12:32:19`, **`d128basin 12:33:10 → 12:46:20`**,
`e3pf 12:47:10 → 12:52:53`, `e5qsa 12:53:30 → 12:59:18`, **`d256basin 12:59:44 → 13:13:20`**. Every
one ended in `Lock-Release` with its content check passing, so no lock was ever taken away from me.

**The deviation, not buried:** `d128basin` held the lock 13 min 10 s (781.3 s run) and `d256basin`
13 min 35 s (806.3 s run), i.e. **70 s and 95 s past the 12-minute lease**. A single 110k-token prefill
at `--basinkv` takes ~13 minutes, so **no placement of the run inside a 12-minute lease exists** —
`BlockLimitMinutes` only refuses to *start* a run, and the run cannot be pre-empted without losing the
measurement. Both locks still held my line when the harness released them, so nothing was displaced;
but the leases did expire before release and the two runs that changed the verdict spent their last
70–95 s unprotected. The alternative was not to measure 128k and 256k at all.

**The harness:** `bench\qwen4_engines\run-polylong.ps1` — same `lib.ps1` lock, CPU gate and 3 s sampler
as `run-polysweep.ps1`, plus a per-run `env` map (for `STRATA_KV_PREFETCH`) and a per-run run-table
(ctx / prompt / max-new / argv). Every run gets a fresh copy of
`D:\Ai_Progs\polystrata\profiles\qwen4exp-40x256.prof`; the engine writes it back on exit.

**The prompt:** `bench\qwen4_engines\makelongctx.py` rebuilds this model's tokenizer from its own GGUF
(`tokenizer.ggml.model = gpt2`, 248,320 tokens, merges present) and emits comma-separated ids, because
PolyStrata takes `--tokens ID,ID,…` and there is no tokenizer binary on this box. `prompt_110k_ids.txt`
(110,000 ids, 568,619 B) and `prompt_32k_ids.txt` (its first 32,768 ids) are the two prompts used.
Text is 1,537 unique paragraphs of real English words in unique order, so `--lookup 3` would have
nothing to replay even if it were left on — it was not.

**Rejected, with the reason:** nothing was dropped for contamination — background CPU peaked at 15.2 %
in the worst block and the remains of the pile (`d128f16` 11.9 %, `d256basin` 7.9 %) are inside the
sampler's noise floor of the §12 harness. `probe2`'s per-run VRAM numbers are single-sample (5 s runs)
and are used only for the peak column, never for a conclusion. The q4_0-vs-q8_0 ordering of §13.3 is one
run per cell and is flagged as such rather than explained.

**One harness defect, stated because it costs a requested measurement:** the run table's `rc` column is
empty for **every** run in this section — `Start-Process -PassThru` + `Refresh()` did not surface
`ExitCode` after the process reaped, and I did not notice until the numbers were being written up. So
"the process exited cleanly" is **not** proven by an exit status anywhere in §13. What the logs do show
for every run is that the engine reached its own report line, wrote the generated ids to stdout, printed
no crash text, and was gone at the next check with nothing left to kill — which is consistent with a
clean exit and is not the same thing. `0xC0000409` never appeared in any log, and no `[VK] host pool
off` line did either.

**Files:** `logs\probe1*`, `logs\probe2*`, `logs\depth32*`, `logs\d128f16*`, `logs\smoke4k*`,
`logs\e3pf*`, `logs\e5qsa*`, `logs\d128basin*`, `logs\d256basin*` — each with the verbatim
`.stderr.log`, the generated `.ids`, the written-back `.prof`, and the per-run `.result.json` and
`.sampler.csv`. Conversions of the three vendors' claims to this card's numbers are in
`research\KV_CACHE_OPTIONS.md` and were not re-derived here.

---

## 14. 2026-12-13 12:52 → 15:37: does MTP still pay at 128k? — **yes, +15 %, at depth 2, and the 42.02 baseline does not come back**

Owner of this section: `qwen4-mtp-128k`. Thirteen engine runs, **every one with a captured exit code**
(12/12 measured runs `rc=0`), 10 long blocks (30-min lease, one 110k-token prefill each, all released
inside the lease, none renewed in place) and 3 normal blocks. The card was otherwise idle and no other
agent held the lock at any point.

**The one-line answer.** At 128k with `--basinkv`, MTP-2 gives **39.0 tok/s against a 34.2 plain
baseline in the same state (+15 %)**, with **60/60 drafts accepted (100 %)**. It is **not** the +33 %
of 4k/32k and it is **not** 56 tok/s: the sparse-KV verify pass costs 1.62× a plain forward, so two
tokens per forward cannot buy more than ~1.16. Depth 2 is the depth to use — depth 3 matches it on its
best run (40.14) but its acceptance fell 72/72 → 60/60 between two identical runs and its mean is 34.5;
depth 4 is a net loss (32.27). At 256 new tokens the win **holds and acceptance stays at 100 %**
(124/124), unlike 32k where it fell to 81 %.

### 14.1 The baseline did not reproduce — and the cause is the card, not the harness

§13 measured `--basinkv --no-draft --lookup 0` at ctx 131072 over the same 110,000-token prompt at
**42.02 tok/s**. Today the same command, same shards, same prompt, same profile source, gave **34.17**
and **25.08** in two consecutive blocks. Per the standing rule the sweep stopped at that point and the
difference was chased before anything else ran.

The engine's own load lines name the cause. Same binary, same flags, one variable moved:

| line from the engine | §13 `d128basin` | today `b128` / `b128b` |
|---|---|---|
| `other programs hold N MiB of card 0` | **627** | **1594** |
| `post-cache VRAM audit: +48 MiB … -> effective reserve` | 304 MiB | **560 MiB** |
| `N of M routed experts in VRAM` | **2301** / 10240 (2.8 GiB) | **1334** / 10240 (1.6 GiB) |
| `experts from VRAM` (report line) | 90.7 % | 85.8 % |
| decode | 42.02 | 34.17 / 25.08 |

The arithmetic closes: **+967 MiB held by other programs + 256 MiB of extra reserve = 1,223 MiB ≈
967 expert slots × 1.25 MiB**, and 2301 − 1334 = 967 slots. The expert cache is exactly what the card
lost. What holds it (per-process `\GPU Process Memory` counters, at 13:00): **`qemu-system-x86_64` 994
MiB** (an Android emulator, also burning **1.33 cores** continuously), **`wallpaper64` 426 MiB**,
`dwm` 319, `DSH NEXT` 238, `chrome` 101. That is a different desktop than §13's (which printed 627,
766 and 626 MiB in its 128k-`--basinkv`, 128k-dense and 256k blocks); the emulator's own start time is
**today 12:18**, i.e. 34 minutes before this session's first run, and `wallpaper64`'s is 12:03.
Background CPU confirms it: **mean 19.0–21.3 %** of 16 logical CPUs over every block today, against
5–8 % in §12/§13's clean windows.

**This does not explain everything, and the second half matters more.** `b128` and `b128b` are the
*same command* and the engine's accounting for both is identical — 1334 slots, 85.8 % hit, 1209
swaps, pp 133.8/134.6 — yet decode is **34.17 vs 25.08**, a 36 % gap, the only visible difference
being load time (7.8 s vs 14.9 s, i.e. page-cache state). At 128k **~14 % of expert rows are served
from a host mirror that is over its RAM budget** (`9,130 MiB of RAM for the 10.8 GiB of experts outside
VRAM`), and one cold row is a 16.7 MB SSD read (~36 ms at this box's ~460 MB/s) — more than a whole
token at 34 tok/s. So decode at 128k is a page-cache lottery that flips the number by ~1.35×, and the
historical 42.02 is one draw of that lottery, not a plateau. Stated plainly: **the honest 128k plain
baseline today is 25–34 tok/s, with a third of spread**, and 42.02 is not reproducible in this state.

**Consequence for reading this section: every absolute number below is comparable only within this
session** (held VRAM 1510–1614 MiB throughout). The MTP ratios are same-session and are what the
verdict rests on. The one thing that *did* reproduce is the 32k floor: `--basinkv` at 32768 with the
32k prompt gave **33.65** against §13's 32.78 (+2.7 %), so the engine and the build are behaving —
it is the 110k-context regime that moved.

### 14.2 A same-window control at 32k: under `--basinkv` the MTP factor is 1.16, not 1.33

Two runs, one after the other, same window, ctx 131072, 32,768-token prompt, `--basinkv`:

| run | tg tok/s | accepted | experts from VRAM | slots | exit |
|---|---:|---|---:|---|---:|
| `b32` `--no-draft --lookup 0` | **33.65** | — | 70.2 % | 1318/10240 | 0 |
| `m32` `--mtp-window 2 --lookup 0` | **39.11** | **57/59 (96.6 %)** | 72.4 % | 1264/10496 | 0 |

**+16.2 %.** §12's +33 % at 32k was measured **without `--basinkv`** (38.65 → 51.46, dense KV); this
pair reproduces §13's `--basinkv` 32k baseline and shows the shallow-KV mode is what costs the draft
its rate. So the 128k result below is not an anomaly of a broken card — it is the same factor measured
at the same time at a cheap context.

### 14.3 Depth × length at 128k — every run, both runs per cell

All runs: ctx 131072, `--tokens @prompt_110k_ids.txt` (110,000 ids), `--basinkv`, `--lookup 0`,
temperature 0, fresh copy of `profiles\qwen4exp-40x256.prof`, one process per run.

| depth | new tokens | run 1 | run 2 | mean | spread | acceptance (r1 / r2) | slots / hit | exit codes |
|---|---:|---:|---:|---:|---:|---|---|---:|
| `--no-draft` | 128 | 34.17 | 25.08 | **29.6** | **30.7 %** | — | 1334 / 85.8 % | 0, 0 |
| **`--mtp-window 2`** | 128 | **39.59** | **38.36** | **39.0** | **3.2 %** | 60/60, 60/60 (100 %) | 1253–1264 / 77–78 % | 0, 0 |
| `--mtp-window 3` | 128 | 40.14 | 28.95 | 34.5 | 32.4 % | 72/72, 60/60 (100 %) | 1264 / 76–78 % | 0, 0 |
| `--mtp-window 4` | 128 | 32.27 | — | — | — | 73/74 (98.6 %) | 1264 / 76.9 % | 0 |
| `--mtp-window 2` | **256** | **45.99** | — | — | — | **124/124 (100 %)** | 1320 / 82.6 % | 0 |

Ratios against a plain baseline **in the same state**, which is the only comparison this box supports
at 128k: `39.59/34.17 = 1.159`, `38.36/34.17 = 1.123`, and in the slow regime
`28.95/25.08 = 1.154`. For reference the same-state 32k pair is `1.162`. **Call it 1.12–1.16: +15 %.**
Against the mean baseline (29.6) the ratio looks like 1.32, but that mean mixes the two page-cache
regimes and is not the quantity to quote.

**Depth.** MTP-2 and MTP-3 are tied inside the noise on their best runs (39.59/38.36 vs 40.14), but
depth 3's *own* acceptance moved from 72/72 to 60/60 between two identical commands, and when the
drafter attempts only 60 drafts on a depth-3 block the wider verify is pure cost: its second run is
28.95 even though the fleet's slow regime is only 1.36×. Depth 2 is the one that stayed inside
38.4–39.6 in both runs; depth 4 is worse than plain decode in the same window (32.27 vs 34.17).

**Why the win is 15 % and not 33 %** — the per-forward arithmetic, which also explains depth 3 and 4
falling away. `tg` and the accepted count give the number of forwards (`128 − accepted`) and therefore
the cost of one verify forward against one plain forward:

| config | ms per forward | verify / plain | tokens per forward | gain |
|---|---:|---:|---:|---:|
| plain (b128, fast regime) | 29.3 | 1.00 | 1.000 | 1.00 |
| MTP-2 @128k | 47.5 / 49.1 | **1.62** | 1.882 | **1.16** |
| MTP-3 @128k | 56.9 | 1.94 | 2.286 | 1.18 |
| MTP-4 @128k | 72.1 | 2.46 | 2.327 | 0.95 |
| MTP-2 @32k (this session) | 46.1 | 1.55 | 1.803 | 1.16 |
| MTP-2 @32k dense (§12, for contrast) | — | 1.46 | 1.94 | 1.33 |

Each extra token position in the verify block costs ~0.45–0.5 of a plain forward, because every
position does its own sparse-KV gather out of the 2,048-token hot slab and its own expert fetch — the
expert work amortises, the gather does not. Deeper drafts add positions faster than they add accepted
tokens, which is why depth 4's 2.33 tokens/forward at 2.46× cost lands *below* plain decode.
**Acceptance is not the limiting factor at 128k** (it is 100 % everywhere); the verify block's cost is.

**Length 256.** At 128k acceptance does **not** decay: 124/124 (100 %) at 256 tokens against 60/60 at
128. The 45.99 tok/s is the fastest number measured in this section, but it must be read with its
confound stated: that run also had the **best expert split of the session** (82.6 % hit, 1320 slots,
1,510 MiB held) and its forwards cost 42.2 ms against 47.5–49.1 in the 128-token MTP runs. Part of the
+18 % over the 128-token MTP mean is therefore the split, not the length — the acceptance part of the
question is answered cleanly, the throughput part is not.

### 14.4 Output identity at 128k — **not proven**, and the fork at token 10 does not follow the draft flag

Two runs with `STRATA_FREEZE_EXPERTS=1` (the engine confirms the freeze: `0 experts swapped into
VRAM`), same prompt, same seed, temperature 0:

| run | tg | accepted | experts from VRAM | slots | first difference |
|---|---:|---|---:|---|---|
| `fz_b128` `--no-draft --lookup 0` | 24.92 | — | 14.1 % | 1438/10240 | — |
| `fz_m2` `--mtp-window 2 --lookup 0` | 32.09 | 60/60 | 12.7 % | 1351/10496 | **index 9 (token 10): 295 vs 2715** |

So under the freeze the drafted answer **forks from the plain one at token 10** — it does not stay
byte-identical the way the seven 4k runs of §12.4 did. **But the fork does not track the drafting flag**,
which is the part that has to be written down before anyone reads this as "MTP changes the answer":

| run | config | group (token 10) |
|---|---|---|
| `b128`, `b128b` | unfrozen, `--no-draft` | A (`2715,16451…`) |
| `m2a` | unfrozen, MTP-2 | **A** |
| `fz_m2` | **frozen, MTP-2** | **A** |
| `m2b`, `m3a`, `m3b`, `m4a`, `m2_256` | unfrozen, MTP-2/3/4 | B (`295,564…`) |
| `fz_b128` | **frozen, `--no-draft`** | **B** |

Drafting runs sit in **both** groups, and the frozen *baseline* lands in B while the frozen *drafting*
run lands in A. The groups split by expert cache (A: 1253/1334/1334/1351 slots; B: 1264/1264/1264/1264/
1320/1438), not by `--mtp-window`. The freeze stops swapping but does not equalise the slot count —
the draft head adds a 256-expert layer and 32 MiB of reserve, so the two frozen arms still got 1438 vs
1351 slots and 14.1 % vs 12.7 % hit rates. **The honest verdict is therefore: identity at 128k is not
demonstrated** (the 4k result does not transfer), **and it is not refuted either** — what the 2×2 shows
is that at 110k the answer is decided by which experts are resident, on both code paths. The
experiment that would settle it is a slot-count-matched frozen pair (e.g. `--basinkv-resident` +
`--vram-reserve-mib` pinned identically, or two repeats per arm to show the frozen baseline is itself
reproducible); it was not run.

### 14.5 Verdict

* **Is MTP worth enabling at 128k? Yes, but it is a 15 % win, not a third.** `--mtp-window 2 --lookup 0
  --basinkv` gives **39.0 tok/s** against **34.2** for the same-state plain baseline (34.17 best run,
  25.08 worst, 29.6 mean), acceptance 100 %, run-to-run spread 3.2 %. The machine-state noise is ±30 %,
  so the ratio — measured four ways (1.123, 1.154, 1.159, 1.162) — is the only stable quantity here.
* **Depth 2.** Depth 3 ties on one run (40.14) but its acceptance varied 72/72 → 60/60 between
  identical commands and its mean is 34.5; depth 4 is below plain decode (32.27 vs 34.17). Do not carry
  a deeper block into long context, exactly as §12 said for 32k.
* **What to quote for long-context work: 39 tok/s at 128k with MTP-2, 34 tok/s plain, and the range
  38–46 depending on the expert cache** (the 256-token run hit 45.99 on the session's best split).
  **56 tok/s is not supported by anything measured.** If the card is restored to §13's state (627 MiB
  held, 2,301 expert slots, plain 42.02), the same 1.15 factor projects **≈ 48 tok/s**, not 56 — and
  even that is a projection, because the factor itself was measured only at 77–86 % VRAM hit rates.
* **Acceptance is not what limits 128k.** It is 100 % at both lengths; the limit is the verify block's
  per-position cost (1.62× a plain forward at 128k against 1.46× at 4k dense). Any future work on the
  128k decode should attack the sparse-KV gather in the verify pass, not the drafter's accuracy.
* **Long-context numbers from this session are only comparable within it.** `other programs hold` 1594
  MiB (vs 627 in §13) — the Android emulator alone is 994 MiB of VRAM and 1.33 cores on a card whose
  expert cache is what every decode number here is made of.

### 14.6 Method record: long blocks, exit codes, files

**Exit codes, now actually captured.** `run-mtp128k.ps1` reads `$p.Handle` immediately after
`Start-Process`, then `$p.WaitForExit(); $p.ExitCode`. Every run in this section carries its code in
`logs\<tag>.result.json` (`rc`): **12 of 12 measured runs `rc=0`**, plus the harness smoke run
(`k4smoke`, `rc=0`). The reason §13's column was empty is a Windows PowerShell 5.1 quirk, tested
directly: with `-RedirectStandard*`, `Start-Process -PassThru` returns a `Process` whose `ExitCode` is
`$null` after the process reaps **unless the native handle was touched while it was alive** — `cmd /c
exit 7` gives `$null` without the handle touch and `7` with it. §13 cannot be retrofitted; those runs
have no exit evidence and this section does not claim any for them.

**Blocks.** 10 long blocks, `qwen4-mtp-128k long <HH:mm:ss> 30`, one 110k prefill each, acquired
atomically, released the moment the run ended, **never renewed in place**: `12:58:24` (14.0 min),
`13:14:52` (13.9), `13:29:42` (14.1), `13:45:32` (14.1), `14:08:47` (14.0), `14:23:38` (14.1),
`14:38:52` (14.2), `14:54:33` (14.1), `15:09:35` (13.4), `15:24:09` (13.4) — longest 14.2 of 30 min,
no overrun. 3 normal 12-minute blocks: `k4smoke 12:56:11` (1.7 min, the harness smoke test: 4k, 32 new
tokens on a cold page cache, `tg 15.76` — **not a data row**), `p32kc_b 14:00:17` (3.6) and
`p32kc_m 14:04:35` (3.0). No block was taken while another was live; `Get-Process strata-poly` was zero
between blocks.

**Per-block environment.** VRAM dedicated peak 6,825–6,958 MiB; WDDM shared peak 3,365 (32k) /
4,395–4,946 (128k) MiB; background CPU max 22.0–37.7 %, mean 19.0–21.3 % over every 128k block (the
emulator). Wall 801–851 s per 128k run, of which `PLE table … collect waited` **270–306 s** was SSD
wait (32k: 86–106 s) — the prefill tax of §13, unchanged.

**One protocol fix.** `lib.ps1`'s `Lock-IsStale` parsed `$p[1]` as the timestamp, so the new long line
`<owner> long <HH:mm:ss> 30` read as *stale* to any agent using that helper — i.e. the long-block rule
as written would have been clobbered by the first agent that checked it. It now skips the optional
`long` token (and `Acquire-Lock -LongLine` writes the format); both are additive and default-off.

**Verbatim report lines** (one per run, copied from `logs\<tag>\<tag>.<run>.stderr.log`):

```
b128:     prompt 110000 tokens 133.8 tok/s, generated 128 tokens 34.17 tok/s (length); experts from VRAM 85.8%, CPU experts 0.0 ms/token, router wait 0.0 ms/token, 1209 experts swapped into VRAM, 0 experts uploaded ahead for 0 uses, 0 left out, 0 of 0 guessed tokens right
b128b:    prompt 110000 tokens 134.6 tok/s, generated 128 tokens 25.08 tok/s (length); experts from VRAM 85.8%, CPU experts 0.0 ms/token, router wait 0.0 ms/token, 1209 experts swapped into VRAM, 0 experts uploaded ahead for 0 uses, 0 left out, 0 of 0 guessed tokens right
m2a:      prompt 110000 tokens 135.2 tok/s, generated 128 tokens 39.59 tok/s (length); experts from VRAM 77.2%, CPU experts 0.0 ms/token, router wait 0.0 ms/token, 1007 experts swapped into VRAM, 0 experts uploaded ahead for 0 uses, 0 left out, 60 of 60 guessed tokens right
m2b:      prompt 110000 tokens 135.4 tok/s, generated 128 tokens 38.36 tok/s (length); experts from VRAM 78.4%, CPU experts 0.0 ms/token, router wait 0.0 ms/token, 1017 experts swapped into VRAM, 0 experts uploaded ahead for 0 uses, 0 left out, 60 of 60 guessed tokens right
m3a:      prompt 110000 tokens 134.2 tok/s, generated 128 tokens 40.14 tok/s (length); experts from VRAM 76.2%, CPU experts 0.0 ms/token, router wait 0.0 ms/token, 964 experts swapped into VRAM, 0 experts uploaded ahead for 0 uses, 0 left out, 72 of 72 guessed tokens right
m3b:      prompt 110000 tokens 133.9 tok/s, generated 128 tokens 28.95 tok/s (length); experts from VRAM 77.5%, CPU experts 0.0 ms/token, router wait 0.0 ms/token, 1011 experts swapped into VRAM, 0 experts uploaded ahead for 0 uses, 0 left out, 60 of 60 guessed tokens right
m4a:      prompt 110000 tokens 134.0 tok/s, generated 128 tokens 32.27 tok/s (length); experts from VRAM 76.9%, CPU experts 0.0 ms/token, router wait 0.0 ms/token, 988 experts swapped into VRAM, 0 experts uploaded ahead for 0 uses, 0 left out, 73 of 74 guessed tokens right
m2_256:   prompt 110000 tokens 135.3 tok/s, generated 256 tokens 45.99 tok/s (length); experts from VRAM 82.6%, CPU experts 0.0 ms/token, router wait 0.0 ms/token, 1236 experts swapped into VRAM, 0 experts uploaded ahead for 0 uses, 0 left out, 124 of 124 guessed tokens right
fz_b128:  prompt 110000 tokens 139.4 tok/s, generated 128 tokens 24.92 tok/s (length); experts from VRAM 14.1%, CPU experts 0.0 ms/token, router wait 0.0 ms/token, 0 experts swapped into VRAM, 0 experts uploaded ahead for 0 uses, 0 left out, 0 of 0 guessed tokens right
fz_m2:    prompt 110000 tokens 139.5 tok/s, generated 128 tokens 32.09 tok/s (length); experts from VRAM 12.7%, CPU experts 0.0 ms/token, router wait 0.0 ms/token, 0 experts swapped into VRAM, 0 experts uploaded ahead for 0 uses, 0 left out, 60 of 60 guessed tokens right
b32:      prompt 32768 tokens 173.8 tok/s, generated 128 tokens 33.65 tok/s (length); experts from VRAM 70.2%, CPU experts 0.0 ms/token, router wait 0.1 ms/token, 1322 experts swapped into VRAM, 0 experts uploaded ahead for 0 uses, 0 left out, 0 of 0 guessed tokens right
m32:      prompt 32768 tokens 192.0 tok/s, generated 128 tokens 39.11 tok/s (length); experts from VRAM 72.4%, CPU experts 0.0 ms/token, router wait 0.0 ms/token, 1151 experts swapped into VRAM, 0 experts uploaded ahead for 0 uses, 0 left out, 57 of 59 guessed tokens right
```

**Files:** `run-mtp128k.ps1` (this section's harness: one run per block, long-or-normal lease, exit-code
capture, fresh profile copy, per-run env map), `summarize-mtp128k.ps1` (builds
`logs\mtp128k-summary.csv` from the `.result.json` + stderr logs), `logs\b128*`, `b128b`, `m2a`, `m2b`,
`m3a`, `m3b`, `m4a`, `m2_256`, `fz_b128`, `fz_m2`, `p32kc_b`, `p32kc_m`, `k4smoke` — each with the
verbatim `.stderr.log`/`.stdout.log`, the generated `.ids`, the written-back `.prof`, the `.result.json`
(with `rc`) and the 3-second `.sampler.csv`. `EXPERIMENTS_RDNA1.md`, `vault\*` and git were not touched.


## 15. 2026-12-15 21:41 -> 23:04: PolyStrata v0.2.20-poly.15 official RDNA1 - smoke, 128k recipe, #672 A/B, stopped before 256k

Owner of this section: `strata-recipe`. **The owner stopped the work at 23:04** while the new-build half of the #672 A/B was still mid-prompt. No run was started after that. At the stop `Get-Process strata-poly` was 0 and `D:\\Ai_Progs\\Zluda\\.rocmlibs\\gpu.lock` was already absent (the interrupted block's harness saw `LOCK CHANGED/lost: 'FREE'`; it did not release a lock it no longer held). `D:\\Ai_Progs\\polystrata` was not modified, nothing was committed, and `EXPERIMENTS_RDNA1.md` / `vault\\*` were not touched. The 4k clean two-run block and the `STRATA_QSA_TILED=0` comparison requested at the end were not run; the 256k item was cancelled by the owner and not touched at all. Those are marked incomplete below.

### 15.1 Engine acquired, flags and build checks

Downloaded and SHA-256 verified before unpacking:

* asset `strata-poly-windows-x64-hip-rdna1-deecbf6bd284aef4.zip` from release tag **`v0.2.20-poly.15`**;
* **141,182,631 bytes**, SHA-256 **`b376e44b5591b7c5fd09ccf74029c296102db226698fccde3cde5dd5150942a2`** - both match the release;
* unpacked to `D:\\Ai_Progs\\polystrata-official\\`; `D:\\Ai_Progs\\polystrata\\` left untouched and still runnable;
* release metadata (GitHub API): tag `v0.2.20-poly.15`, published `2026-12-15T12:53:11Z`. The binary has no `--version` option (`--version` returns rc=2, "unknown option"); its `BUILD.json` says base `version: 0.1.66`, `src: deecbf6bd284aef4`, `backend: hip`, `archs: gfx1010/gfx1012`, `rocm: 10.2.0a20260930`.

`--help` (317 lines, saved as `logs\\poly15-help.txt`) now has the two missing flags:

* `--kv-block-cache [N]` - "Qwen4, --kv fp16, q8_0, q4_0 or nvfp4, CUDA or HIP: keep the attention cache in pinned RAM behind a VRAM cache of N 4-cell blocks a layer ... A prompt is read with the whole cache in VRAM and the cache is cut when it ends ... Not with --kv-resident or --basinkv";
* `--kv-block-stage-above N` - "with --kv-block-cache: cut the cache only when a prompt ends at N tokens or more (default 1024; 0 = never stage ...)".

`STRATA_QSA_TILED` is present in the binary. `docs/SETTINGS.md` and `docs/models/qwen4.md` fetched at the release tag, and PR #563, say the tiled QSA kernels are **on by default**; `STRATA_QSA_TILED=0` restores the old kernels. The local ON-vs-OFF measurement was not done (stop), so the vendor's +27.4 % prompt-read claim is **not independently reproduced here**.

**`--vram-pool` now runs on this gfx1010.** The old §13 verdict `VMM: no` does not apply to poly.15: both pool probes exited rc=0 and the startup printed `strata-poly: VRAM pool: 2192 MiB claimed for the run ...` (logs `vmm15b`, `vmm15c`; the second claimed 2146 MiB). The recipe therefore includes `--vram-pool`; it was not silently dropped.

**One recipe deviation is forced by the new engine.** poly.15 refuses `--kv` together with `--basinkv`:

```
strata-poly: --basinkv uses its own hot slab + quantized host tier; omit --kv (use --basinkv-hot-quant fp16|q8_0 and --basinkv-kv-quant int8|wht_int4)
```

All BasinKV rows below therefore omit `--kv q8_0`; default-KV and block-cache rows keep it. The only other difference from the quoted recipe is that `--vram-pool` is kept because VMM works here.

### 15.2 Smoke on the new build (4k, 128 new tokens)

Common model+profile only; `--no-draft --lookup 0 --basinkv` (except the dense diagnostic row).

| run | extra KV | load s | pp tok/s | tg tok/s | experts from VRAM | VRAM ded/shared MiB | rc | wall s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `smoke15a` | `--basinkv` | 24.4 | 10.7 | 17.86 | 50.5 % | 6716 / 1087 | 0 | 85.2 |
| `smoke15b` | `--basinkv` | 6.6 | 191.2 | 29.60 | 50.4 % | 6695 / 1087 | 0 | 15.1 |
| `smoke15c` | `--basinkv` | 4.3 | 242.1 | 32.09 | 49.1 % | 6657 / 1007 | 0 | 15.1 |
| `smoke15d` | dense (`--no-draft --lookup 0`) | 4.6 | 244.5 | 35.32 | 42.3 % | 6635 / 1006 | 0 | 15.1 |

`smoke15a` is the **cold-page-cache first run** (24.4 s load, CPU experts 64.2 ms/token) and is not a baseline row. The two warm BasinKV runs, 29.60 and 32.09 tok/s, match the old build's §13 4k BasinKV row (29.05 tok/s) - the new build loads and decodes sanely. The 37.6 tok/s headline is the **dense** greedy row (§12), not BasinKV; the one dense diagnostic here gave 35.32 tok/s (pp 244.5), below the §12 4k greedy range 35.94-39.07 but only one run. **The clean two-run dense 4k block (`--no-draft --lookup 0`, no warm-up) was not run** because of the stop order.

### 15.3 Their recipe at 128k (ctx 131072, 110,000-token prompt, max-new 128)

Common: `--max-context 131072 --tokens @prompt_110k_ids.txt --max-new 128 --expert-profile <fresh copy>`, `ROCBLAS_TENSILE_LIBPATH=F:\\rocm\\tensile-tuned`, fresh profile per run, two runs per configuration. Exact full commands are in `logs\\<tag>.log` and the per-run stderr files.

* default: `--no-draft --lookup 0 --kv q8_0 --threads 8 --vram-reserve-mib 384 --vram-pool --ram-experts-mib -1 --stage-next 1`
* block-cache: `--no-draft --lookup 0 --kv-block-cache --kv-block-stage-above 1024 --kv q8_0 --threads 8 --vram-reserve-mib 384 --vram-pool --ram-experts-mib -1 --stage-next 1`
* BasinKV: `--basinkv --no-draft --lookup 0 --threads 8 --vram-reserve-mib 384 --vram-pool --ram-experts-mib -1 --stage-next 1` (no `--kv`; refused with `--basinkv`)

| config | run | pp tok/s | tg tok/s | experts from VRAM | VRAM ded/shared MiB | rc | wall s | load s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| default KV q8_0 | `d128_15a` | 468.5 | 28.08 | 40.2 % | 6793 / 3724 | 0 | 265.5 | 21.8 |
| default KV q8_0 | `d128_15b` | 449.6 | 28.78 | 40.2 % | 6800 / 3724 | 0 | 265.4 | 13.0 |
| `--kv-block-cache` | `k128_15a` | 454.5 | 27.85 | 73.1 % | 6957 / 5094 | 0 | 265.4 | 14.6 |
| `--kv-block-cache` | `k128_15b` | 470.9 | 32.28 | 73.6 % | 6823 / 5094 | 0 | 260.5 | 15.9 |
| `--basinkv` | `b128_15a` | 178.8 | 31.00 | 88.4 % | 6835 / 5007 | 0 | 631.1 | 5.2 |
| `--basinkv` | `b128_15b` | 210.6 | 38.35 | 88.3 % | 6892 / 5007 | 0 | 541.1 | 12.8 |

Means and two-run spread:

| config | pp mean / spread | tg mean / spread | vendor target (160K) |
|---|---:|---:|---|
| default KV q8_0 | **459.1** / 4.1 % | **28.43** / 2.4 % | pp 475 / tg 27.9 |
| `--kv-block-cache` | **462.7** / 3.5 % | **30.07** / 14.7 % | pp 493 / tg 33.2 |
| `--basinkv` | **194.7** / 16.4 % | **34.68** / 21.2 % | pp 162 / tg 34.9 |

The `--kv-block-cache` cut line at 110,000 tokens is in `k128_15a` stderr: `the attention cache is cut to its 4096-row ring and the block cache at 110000 tokens (690 ms): 0.90 GiB given back, the expert cache 546 -> 1302 experts`; the block cache reported 59.0 blocks missed a call of up to 512 selected, 0 through the bypass. Its expert residency (73 %) sits between default (40 %) and BasinKV (88 %).

**Reading it.**

* **The vendor's 475-493 tok/s prompt read is reproducible at this 110k length on the default and block-cache paths**: 449.6-468.5 (mean 459.1) and 454.5-470.9 (mean 462.7), against targets 475 and 493 at 160K. BasinKV stays in its own regime: 178.8-210.6 (mean 194.7), against 162 at 160K.
* **`--kv-block-cache` does NOT beat `--basinkv` here.** On decode: block-cache mean 30.07 (27.85/32.28) vs BasinKV mean 34.68 (31.00/38.35), i.e. **-13 % for block-cache**; block-cache beats the default path by only +5.8 % on the mean and its two runs overlap the default. On prompt read block-cache is much faster (462.7 vs 194.7, +138 %). The vendor's 33.2 tok/s block-cache decode target was not reached (best run 32.28); baseline decode targets were reached (default 28.4 vs 27.9, BasinKV 34.7 vs 34.9). Vendor rows used 1,024 generated tokens; ours used 128, which can only understate decode where the expert cache is still filling - this caveat is noted, not used to change the ordering.
* **Best configuration at 128k** depends on the objective: **BasinKV for decode** (mean 34.7, but ~195 tok/s prompt read), **block-cache for prefill** (mean 462.7, decode mean 30.1). If the job is 110k prefill followed by a short answer, block-cache is the better total; if decode speed is the metric, BasinKV remains the winner.
* The MTP test on block-cache (original step 4) was **not run**: the stated condition was "if block-cache wins", and it did not win against BasinKV.

### 15.4 The #672 A/B (old poly.13 vs new poly.15) - one half cut off

Same command on both builds, no recipe flags: `--model ... --shard ... --max-context 131072 --tokens @prompt_110k_ids.txt --max-new 128 --expert-profile <fresh copy> --basinkv --no-draft --lookup 0`.

| build | tag | pp tok/s | tg tok/s | rc | wall s | startup / report |
|---|---|---:|---:|---:|---:|---|
| old `D:\\Ai_Progs\\polystrata` (poly.13) | `old128_15a` | **140.7** | 40.34 | 0 | 806.4 | started with `strata-poly: STRATA_POLY_WIN_DIRECT: enabling --ple-direct to preserve host RAM for cache-less cold-expert mirror`; report complete |
| new `D:\\Ai_Progs\\polystrata-official` (poly.15) | `new128plain_15a` | - | - | **-1** | 395.6 | **INVALID / interrupted**: stderr stops at `loaded in 5.0 s`, no `prompt ...` report; lock was `FREE` at the end; stopped during the prompt by the owner's stop order |

The old run reproduces the old §13 prefill tax (140.7 vs 143.0). The new build **does not print the auto-PLE line** (all its startup logs lack it), which is the #672 opt-in change. Its binary still contains `STRATA_POLY_AUTO_PLE_DIRECT`, but the default path did not enable `--ple-direct`. The new-build half of the exact same-command pair cannot be quoted; no number from `new128plain_15a` is used.

What the completed runs do say: the new build's **default-KV q8_0 recipe** reads 110k at 449.6-468.5 tok/s, reaching the vendor's 475 target, while its **BasinKV recipe** reads at 178.8-210.6 tok/s. So **the old 143 tok/s was not solely the #672 bug**: #672 is present and removed the auto `--ple-direct` start-up path, and the default path now reaches the vendor figure, but BasinKV's own prompt-read tax remains the larger part of the gap (still 2.2-2.6x slower than default on this machine). A pure same-command attribution is left **incomplete** because the new-side plain A/B was stopped; the default-KV comparison also changes `--kv q8_0`, `--vram-pool` and `--stage-next` relative to old §13, so it is not a pure #672 measurement either.

### 15.5 What was not measured / cancelled

* **256k (`--max-context 262144`)**: cancelled by the owner before any load probe or run. No load-only probes, no runs.
* **`--kv-block-cache` + `--mtp-window 2` at 128k**: not run; block-cache did not beat BasinKV decode, so the condition for step 4 was not met.
* **`STRATA_QSA_TILED` ON-vs-OFF measurement**: not run. Default-on was confirmed from the release docs and PR #563; no local delta.
* **Clean 4k dense two-run block**: not run; only one dense diagnostic (`smoke15d`, 35.32 tok/s).
* **Clean old-vs-new #672 same-command pair**: old valid, new interrupted.

### 15.6 Method record: locks, environment, files

All locks were acquired atomically through `lib.ps1` and released after their block unless noted. Lock lines in order: `strata-recipe 21:51:58 12` (smoke15a), `21:54:36 12` (smoke15b), `21:55:41 12` (smoke15c), `21:56:46 12` (smoke15d), `21:57:27 12` (vmm15a, rejected flag combination, rc=1), `21:58:32 12` (vmm15b), `21:59:08 12` (vmm15c), `strata-recipe long 22:00:39 30` (b128_15a), `22:11:48 12` (d128_15a), `22:16:54 12` (d128_15b), `strata-recipe long 22:22:00 30` (b128_15b), `22:31:34 12` (k128_15a), `22:37:13 12` (k128_15b), `strata-recipe long 22:43:27 30` (old128_15a), `strata-recipe long 22:57:26 30` (new128plain_15a; at the stop the lock file was already gone and the harness reported `LOCK NOT RELEASED (content: FREE)`). At the stop there were 0 `strata-poly` processes and no lock file.

Environment: `ROCBLAS_TENSILE_LIBPATH=F:\\rocm\\tensile-tuned` on every 128k run and on the production 4k runs; one diagnostic smoke (`smoke15b`) omitted it and is not used as a comparison row. The first smoke was cold-page-cache (24.4 s load, pp 10.7, tg 17.86) and is not a baseline row; all later loads were 4-22 s. Background CPU maxima over the 128k blocks were 9.0-14.5 %, means 6.7-7.9 % (sampler, 3 s). VRAM dedicated/shared peaks are in the tables. All valid runs printed a complete report line and exited rc=0; `new128plain_15a` is the only interrupted run (rc=-1) and `vmm15a` is the deliberate invalid `--kv`+`--basinkv` probe (rc=1).

Files: `bench\\qwen4_engines\\run-poly15.ps1` (one run per block), `run-poly15-smoke.ps1` (two-run 4k block, written but not executed because of the stop), `logs\\poly15-help.txt`, `logs\\poly15-docs_models_qwen4.md`, `logs\\poly15-docs_SETTINGS.md`; run logs `logs\\smoke15a*`, `smoke15b*`, `smoke15c*`, `smoke15d*`, `vmm15a*`, `vmm15b*`, `vmm15c*`, `b128_15a*`, `b128_15b*`, `d128_15a*`, `d128_15b*`, `k128_15a*`, `k128_15b*`, `old128_15a*`, `new128plain_15a*` - each with stderr/stdout, fresh `.prof`, `.result.json` (including `rc`), and the 3-second `.sampler.csv`. The 256k configs exist only as unused table entries in the harness; none was run.

## 16. 2026-12-20: PolyStrata v0.2.20-poly.15 programme completed — 28 runs, 24 × rc=0, 4 freeze refusals

Owner of this section: `strata-recipe`. Session **12:52 → 15:00** on the same card (RX 5700 XT, 8 GB; Windows, 16 logical CPUs, 31.9 GiB RAM, 21–25 GiB free). New build `D:\Ai_Progs\polystrata-official\strata-poly.exe` (v0.2.20-poly.15) on every row unless the row says old (`D:\Ai_Progs\polystrata`, v0.2.20-poly.13). Every run: a fresh copy of `profiles\qwen4exp-40x256.prof`, `ROCBLAS_TENSILE_LIBPATH=F:\rocm\tensile-tuned`, all inherited `STRATA_*` cleaned, one engine process per block, exit code captured through `$p.Handle`, 3-second VRAM/CPU sampler. **28 engine runs: 24 exited rc=0 and carry a complete report line; the 4 P6 freeze attempts exited rc=1 before the prompt.** Background CPU maxima 4.3–13.0 %, means 4.9–7.4 %; no block crossed the 30 % contamination rule. The engine's own card line was stable: `other programs hold 807–811 MiB of card 0` (vs 1594 in §14 and 627 in §13), so §16 and §15 are one window; §13 is not.

**One-line answers.** P1: poly.15 is **not** 20 % slower at 4k — warm BasinKV 33.2–34.6 tok/s (old 35.5–35.7, −4.8 %), dense 36.0–36.2 (old dense headline 37.6). P2: same-command #672 A/B — new **pp 182.8–210.5 vs old 140.7 (+39.8 %)**; old "BasinKV costs −41.6 % prefill" is withdrawn. P3: `STRATA_QSA_TILED` on is worth **+11.3 % (default path) / +14.1 % (block-cache)** prompt speed locally; keep it on. P4: **block-cache + MTP-2 is the new 128k best: pp 452.8–455.6, tg 49.32–50.60, acceptance 95/100 and 94/94** — +66 % over block-cache alone, +44 % over BasinKV. P5: **256k loads and runs; the full 250,000-token window was measured for the first time: pp 357.7, tg 41.68, 80/84 accepted, 81.1 % experts, rc=0, 12.2 min.** P6: the frozen block-cache pair **cannot start on 8 GB** (rc=1, "not enough VRAM to grow the attention cache to 69632 rows"); identity at 128k for the winning config remains unproven.

### 16.1 P1 — the 4k question: no sizeable short-context cost

4k, prompt `prompt_ids.txt` (517 tokens), 128 new, ctx 4096. `smoke` = `--basinkv --no-draft --lookup 0`; `smoke_dense` = `--no-draft --lookup 0`.

| config | build | run | pp tok/s | tg tok/s | experts from VRAM | VRAM ded/shared MiB | load s | wall s | rc |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| BasinKV | new | `p1new_a` (cold) | 23.3 | 30.72 | 60.3 % | 6665 / 616 | 30.3 | 60.2 | 0 |
| BasinKV | new | `p1new_b` | 248.3 | 34.62 | 47.6 % | 6639 / 586 | 4.8 | 15.0 | 0 |
| BasinKV | new | `p1new_c` | 251.0 | 33.20 | 50.1 % | 6642 / 586 | 4.9 | 15.1 | 0 |
| BasinKV | old | `p1old_a` | 187.4 | 35.69 | 46.0 % | 6990 / 659 | 6.9 | 15.2 | 0 |
| BasinKV | old | `p1old_b` | 207.3 | 35.54 | 47.8 % | 6897 / 585 | 4.7 | 15.0 | 0 |
| dense | new | `p1dense_a` | 260.7 | 36.17 | 48.9 % | 6640 / 584 | 5.0 | 15.0 | 0 |
| dense | new | `p1dense_b` | 255.9 | 36.02 | 47.8 % | 6640 / 584 | 4.8 | 15.0 | 0 |

`p1new_a` is the page-cache cold first run (30.3 s load, CPU experts 31.5 ms/token against 3.4–3.5 on the warm runs) and is not a baseline row, exactly like `smoke15a`. The three clean comparisons:

* **new BasinKV (warm) mean 33.91 tg** (34.62 / 33.20, 4.1 % spread), pp mean 249.65 — against **old BasinKV 35.62** (35.69 / 35.54, 0.4 %), pp mean 197.35: decode **−4.8 %**, prefill **+26.5 %**.
* **new dense mean 36.10 tg** (36.17 / 36.02, 0.4 %), pp mean 258.3 — against §12's old dense headline 37.6 (range 35.94–39.07): at the bottom of that range, ≈4 % under its mean.
* Verdict: the §15 scare "29.6–35.3 at 4k vs 37.6 on poly.13" was the cold first run (30.72, 31.5 ms/token CPU experts) plus a BasinKV-vs-dense mix; the 37.6 was old and **dense**, not a like-for-like BasinKV row. A clean same-command block puts poly.15 within ~5 % of poly.13 at 4k — no rollback case.

### 16.2 P2 — #672 A/B completed: +39.8 % prefill, decode unchanged

Same command on both builds, no recipe flags: `--basinkv --no-draft --lookup 0`, ctx 131072, 110,000-token prompt, 128 new, fresh profile.

| build | tag | pp tok/s | tg tok/s | experts from VRAM | VRAM ded/shared MiB | load s | wall s | rc |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| new poly.15 | `p2new_a` | 182.8 | 39.09 | 89.6 % | 6942 / 3920 | 5.1 | 616.0 | 0 |
| new poly.15 | `p2new_b` | 210.5 | 39.47 | 89.6 % | 6876 / 3920 | 13.0 | 540.9 | 0 |
| old poly.13 | `old128_15a` (measured 15.12) | **140.7** | 40.34 | 88.5 % | 7198 / 4344 | 15.9 | 806.4 | 0 |

* **pp: new 196.65 mean (182.8–210.5, 14.1 % spread) vs old 140.7 → +39.8 %.** Decode: new 39.28 mean (39.09 / 39.47) vs old 40.34 → **−2.6 %**, inside run noise. The new build does not print the old auto line `STRATA_POLY_WIN_DIRECT: enabling --ple-direct ...`; the old one does.
* The old half is the **15.12** run, not a new-window rerun (the instruction allowed using it). It is the same command and prompt; a +40 % prefill difference is far outside the ~1–2 % prefill spread in the other rows, and the machine state today (807 MiB held by other programs) is *closer* to §13 than to §14's 1594 MiB, so the direction is not a window artefact. A same-window old control would need a 30-minute lease (old prefill alone is 782 s); it was not run.
* **Withdrawn:** "`--basinkv` costs −41.6 % prefill" (§13.7) as a build-independent BasinKV property. That comparison put **f16 dense 245.0** against **BasinKV 143.0** on poly.13, a build where #672 auto-enabled `--ple-direct` on the very prefill path. On poly.15 the same-command plain BasinKV reads at **196.7**, the default q8_0 recipe at **459.1** (§15): the remaining BasinKV prompt tax against the default recipe is ≈**57 %** (196.7 vs 459.1), and it is a BasinKV-vs-q8_0 trade, not the old 41.6 %. The old 143 was ~30 % below the new same-command 197 because of #672.

### 16.3 P3 — `STRATA_QSA_TILED` on vs off: +11.3 % / +14.1 % prompt speed locally

ctx 131072, 110,000-token prompt, 128 new. On rows are §15's (same build, same recipe); off rows are today's, with `STRATA_QSA_TILED=0`.

| config | env | run | pp tok/s | tg tok/s | experts from VRAM | VRAM ded/shared MiB | load s | wall s | rc |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| default q8_0 | on (15.12) | `d128_15a` / `d128_15b` | 468.5 / 449.6 | 28.08 / 28.78 | 40.2 % | 6793–6800 / 3724 | 21.8 / 13.0 | 265.5 / 265.4 | 0 / 0 |
| default q8_0 | **off** | `p3d128q0_a` / `p3d128q0_b` | 411.6 / 413.7 | 32.42 / 33.27 | 59.9 / 63.1 % | 6846 / 3302, 6825 / 3302 | 13.7 / 11.0 | 290.5 / 285.5 | 0 / 0 |
| block-cache | on (15.12) | `k128_15a` / `k128_15b` | 454.5 / 470.9 | 27.85 / 32.28 | 73.1 / 73.6 % | 6957–6823 / 5094 | 14.6 / 15.9 | 265.4 / 260.5 | 0 / 0 |
| block-cache | **off** | `p3k128q0_a` / `p3k128q0_b` | 406.5 / 404.2 | 35.65 / 32.22 | 78.2 % | 6850 / 4673, 6823 / 4673 | 10.6 / 13.7 | 290.4 / 295.5 | 0 / 0 |

* Off means 412.65 (default) and 405.35 (block-cache); on means 459.1 and 462.7. **On vs off: +11.3 % default, +14.1 % block-cache** (off is −10.1 % / −12.4 %). Both off pairs are tight (0.5 % and 0.6 %).
* The vendor measured +27.4 % at 157,755 prompt tokens on UD-IQ4_XS; ours is 110,000 tokens on UD-Q2_K_XL. The QSA work grows with prompt length, so a smaller gain at the shorter prompt is the expected direction; this is the first local confirmation of the sign and magnitude.
* The two off pairs also show higher tg (32.4–35.7 vs 27.9–32.3). QSA tiling targets prompt reading, not decode, and the on runs are from a different window; no decode claim is made. **Keep the default (on).**

### 16.4 P4 — `--kv-block-cache` + `--mtp-window 2` at 128k: the new best, 49.3–50.6 tok/s

ctx 131072, 110,000-token prompt, 128 new, recipe flags, `--lookup 0`, `--mtp-window 2`; `mtp_line` = `MTP window 2 (cumulative confidence threshold 0.52)`.

| run | pp tok/s | tg tok/s | acceptance | experts from VRAM | VRAM ded/shared MiB | load s | wall s | rc |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `p4km128_a` | 455.6 | **49.32** | **95/100 = 95.0 %** | 74.2 % | 6756 / 4809 | 17.8 | 265.4 | 0 |
| `p4km128_b` | 452.8 | **50.60** | **94/94 = 100 %** | 74.5 % | 6756 / 4809 | 15.4 | 265.4 | 0 |
| `k128_15a` / `_15b` (same path, no draft) | 454.5 / 470.9 | 27.85 / 32.28 | — | 73.1 / 73.6 % | 6957–6823 / 5094 | — | 265.4 / 260.5 | 0 / 0 |
| `b128_15a` / `_15b` (BasinKV, no draft) | 178.8 / 210.6 | 31.00 / 38.35 | — | 88.3 / 88.4 % | 6835–6892 / 5007 | — | 631.1 / 541.1 | 0 / 0 |

* **km128: pp 454.2 mean (0.6 % spread), tg 49.96 mean (49.32 / 50.60, 2.6 % spread), acceptance 95.0 % and 100 %.** The 128 new tokens produced 100 and 94 guessed tokens; 95 and 94 right.
* **+66 % over block-cache without drafting** (49.96 vs 30.07) and **+44 % over BasinKV without drafting** (49.96 vs 34.68). Prefill is untouched (454 vs 455–463). The fact that §14's +15 % was measured on BasinKV/poly.13 and here the same MTP-2 gives +66 % on block-cache/poly.15 means the verify-block cost is path-dependent; the mechanism was not profiled in this session.
* This is now the best 128k configuration. The old step-4 condition ("if block-cache wins") was applied to plain decode only: block-cache alone did not beat BasinKV, but the combination does, by a wide margin. No new-build BasinKV+MTP-2 row exists; the 39.0 from §14 is poly.13 and is not comparable.

### 16.5 P5 — 256k: both modes load and run; the full 250k window is measured for the first time

**Load probes** (ctx 262144, 517-token prompt, 1 new token):

| run | mode | load s | wall s | rc | startup evidence |
|---|---|---:|---:|---:|---|
| `p5load256b` | `--basinkv` + recipe | 17.1 | 35.1 | **0** | BasinKV: 10 layers, resident 2048, host int8, GPU 204.1 MiB (hot 40 + idx 162.5 + meta 1.6), pinned RAM 2600.0 MiB |
| `p5load256k` | `--kv-block-cache` + recipe | 6.0 | 10.0 | **0** | host-KV block cache: 4096 blocks + 512 bypass a layer, 4096 rows resident |

Both load, so all three 256k runs were attempted.

**110,000-token prompt at ctx 262144** (128 new):

| config | run | pp tok/s | tg tok/s | acceptance | experts from VRAM | VRAM ded/shared MiB | load s | wall s | rc |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| BasinKV | `p5b256_a` | 207.4 | 36.41 | — | 89.8 % | 6900 / 5865 | 5.8 | 546.0 | 0 |
| BasinKV | `p5b256_b` | 209.0 | 35.77 | — | 89.8 % | 6818 / 5865 | 22.5 | 555.9 | 0 |
| block-cache | `p5k256_a` | 456.3 | 27.60 | — | 74.4 % | 6829 / 6033 | 22.3 | 275.4 | 0 |
| block-cache | `p5k256_b` | 454.5 | 27.59 | — | 74.4 % | 6829 / 6033 | 18.2 | 270.4 | 0 |
| block-cache + MTP-2 | `p5km256_a` | 440.5 | 31.16 | 86/99 = 86.9 % | 74.8 % | 6829 / 6305 | 18.4 | 280.4 | 0 |
| block-cache + MTP-2 | `p5km256_b` | 445.0 | 36.43 | 75/94 = 79.8 % | 78.8 % | 6825 / 6305 | 17.4 | 275.5 | 0 |

Means: BasinKV pp 208.2 / tg 36.09; block-cache pp 455.4 / tg 27.60; block-cache+MTP-2 pp 442.75 / tg 33.80 (spread 15.6 %, acceptance 80–87 %).

**Full window** (ctx 262144, 250,000-token prompt, block-cache + MTP-2, one run, **30-minute long lease**):

| run | prompt | pp tok/s | tg tok/s | acceptance | experts from VRAM | VRAM ded/shared MiB | load s | wall s | rc |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| `p5full256` | 250,000 | **357.7** | **41.68** | **80/84 = 95.2 %** | 81.1 % | 7111 / 6305 | 17.6 | 726.2 | 0 |

* Prompt built by `python makelongctx.py 250000 prompt_250k_ids.txt`: 250,000 ids, 1,296,175 bytes, 3,374 unique SHA-checked paragraphs, no repeated paragraph/sentence, seeded RNG; `--lookup 0` stays meaningful. Lock line `strata-recipe long 14:33:08 30`, held 12.2 min (prefill 250,000 / 357.7 = **698.9 s = 11.65 min**, total block 12.2 min), released; no renewal. The engine line `a prompt read's QSA layers past the VRAM ring gather their cells on the card (272 MiB lent for 262144 cells)` appears for this prompt.
* Reading: at 256k context the **prompt** speed is unchanged from 128k in each mode (pp within 1 %), but the **MTP decode** drops sharply: km 49.96 at 128k → 33.80 at 256k, acceptance 95–100 % → 80–87 %. Plain block-cache also drops (30.07 → 27.60); BasinKV is flat (34.68 → 36.09) at 89.8 %. The full 250k window is 95.4 % of the 262,144 context; it works, with pp 357.7 (the quadratic QSA cost) and tg 41.68 at 81.1 % experts.
* Caveats: the 250k row is **one run** (the budget allowed only one long block), and it is random prose, not a quality test (no NIAH). The km256 decode drop has no profile behind it; only the observation.

### 16.6 P6 — freeze-expert identity at 128k: the block-cache path cannot start frozen on this 8 GB card

All four attempts: ctx 131072, 110,000-token prompt, `STRATA_FREEZE_EXPERTS=1`, block-cache arms, `--lookup 0`. **Every one exited rc=1 before the prompt**, no report line:

| run | arm | recipe / reserve | loaded | rc | exact last line |
|---|---|---|---:|---:|---|
| `p6fzk_a` | no draft | recipe, reserve 384 | 2103/10240 | 1 | `not enough VRAM to grow the attention cache to 69632 rows (680 MiB more; the pool holds 164 MiB, the expert cache 2654 MiB, the attention rows 180 MiB); existing rows are preserved` |
| `p6fzkmr_a` | MTP-2 | recipe, reserve 496 | 1938/10496 | 1 | `... (748 MiB more; the pool holds 228 MiB, the expert cache 2448 MiB, the attention rows 198 MiB); ...` |
| `p6fzk_np` | no draft | no recipe, no pool | 2052/10240 | 1 | `... (680 MiB more; the pool holds 0 MiB, the expert cache 2588 MiB, the attention rows 127 MiB); ...` |
| `p6fzkm_np` | MTP-2 | no recipe, no pool | 1974/10496 | 1 | `... (748 MiB more; the pool holds 0 MiB, the expert cache 2494 MiB, the attention rows 140 MiB); ...` |

* The engine confirms the freeze and then cannot take the ~680–748 MiB it needs from the expert cache: `the experts' split is frozen for the engine's whole run (STRATA_FREEZE_EXPERTS): greedy answers are a function of the request alone, and the only cache change after load is the serve VRAM resize`. Without the freeze the same block-cache block cuts at 110,000 tokens and gives 0.99 GiB back to the expert cache (km128: `0.99 GiB given back, the expert cache 802 -> 1628 experts`); that is exactly the growth the freeze forbids. The no-pool variants fail the same way, so the pool is not the cause.
* The reserve-496 arm was an attempt to match expert-slot counts between the no-draft (2103/10240 total at load) and MTP-2 (1938/10496) arms; the run never reached decode, so no slot match was established and **no output comparison exists**.
* **Verdict: identity at 128k under `STRATA_FREEZE_EXPERTS=1` is still not demonstrated for the winning config, now for a concrete reason — the config does not start frozen at 110k on 8 GB.** The §14 poly.13/BasinKV frozen pair (token-10 fork, tracking 1438 vs 1351 slots rather than the draft flag) stands unchanged. A larger card, or a frozen split that leaves ~700–750 MiB outside the expert cache (a much larger `--vram-reserve-mib`, or no block cache), would be needed to run the pair; the slot-matched frozen pair requested by the owner was not achievable here.

### 16.7 What remains

1. **128k identity under freeze** for the block-cache best config — blocked on 8 GB (rc=1 above). Not refuted, not proven. The same question for BasinKV is still where §14 left it.
2. **poly.15 BasinKV + MTP-2 at 128k/256k** — not measured in this session (only old-build §14 39.0). One run would place it against km128's 49.96.
3. **Full window 250k** — one run only; a second run would give a spread. No NIAH/quality check at 250k.
4. **km256 decode drop** (49.96 → 33.80 at the same recipe, acceptance 95–100 → 80–87 %) — observed, not explained; profile the verify block / block-cache at ctx 262144 if 256k is a target.
5. **P2 same-window old control** — the old row is 15.12; a 30-minute old block would remove the window caveat.

### 16.8 Method record: files, locks, environment

* **Harness:** backup `run-poly15.ps1.bak-p5p6`; six table entries added (`f256`, `fzk128`, `fzkm128`, `fzkm128r`, `fzk128np`, `fzkm128np`) — nothing else in the script was changed. `run-poly15.ps1` calls with `-Normal` for 12-minute blocks, `-LeaseMinutes 30` only for `p5full256`. The first six P1 blocks were run before `-Normal` was passed, so they wrote the harness's `long` marker with a **12-minute TTL** (`strata-recipe long HH:MM:SS 12`); the lock logic honours the 12 (it is not a 30-minute lease), they were released normally, and `-Normal` was used from `p1new_c` onward, giving `strata-recipe HH:MM:SS 12`. All 28 locks were taken atomically via `lib.ps1`, released at block end; the one long block line was `strata-recipe long 14:33:08 30`; no stale claim, no renewal in place, `contam` empty in every result JSON.
* **Files (local, gitignored):** `logs\<tag>.log`, `.result.json`, `.sampler.csv`, and `logs\<tag>\<tag>.<run>.{stderr,stdout}.log` plus the fresh `.prof` for every run — tags `p1new_a/b/c`, `p1old_a/b`, `p1dense_a/b`, `p2new_a/b`, `p3d128q0_a/b`, `p3k128q0_a/b`, `p4km128_a/b`, `p5load256b/k`, `p5b256_a/b`, `p5k256_a/b`, `p5km256_a/b`, `p5full256`, `p6fzk_a`, `p6fzkmr_a`, `p6fzk_np`, `p6fzkm_np`.
* **Prompt:** `prompt_250k_ids.txt` / `prompt_250k.txt` (committed with §16; `prompt_110k_ids.txt` is tracked and was reused). `makelongctx.py` was invoked with `250000` and the output path; it takes two positional arguments (there is no `--help`).
* **Provenance:** `D:\Ai_Progs\polystrata`, `D:\Ai_Progs\polystrata-official`, `D:\Ai_Progs\rocm-sdk` were not modified; `EXPERIMENTS_RDNA1.md` and `vault\*` were not touched. `TODO_NEXT.md` §1 was updated to this state. Nothing was committed before the end of the session; the final commit contains this section and the prompt.
* **Verification:** every valid row's report line and exit code are in its `.result.json`; the old row (`old128_15a`) is from §15. Background CPU and VRAM peaks are the sampler's 3-second peaks; `bg_max` never exceeded 13.0 %.
