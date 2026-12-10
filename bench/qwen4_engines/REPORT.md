# Qwen4-35B-A3B on four engines — RX 5700 XT 8 GB (gfx1010), ctx 4096 and 32768

Owner of this report: `qwen4-engines`. Session 2026-12-10 21:50 → 22:55 (Europe/Moscow).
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
| **llama.cpp Vulkan** | 32768 | 8.6 | 190.7 | 14.5 | — | 1.39 | single run, **contaminated** (see §5) |
| **llama.cpp HIP** | 32768 | — | — | — | — | — | **not measured** (time ran out) |
| **colibri** (qwen38 engine) | 4096 | 116.3 | — | — | — | — | **no GPU number obtained** — see §7 |
| **PolyStrata** (RDNA1 HIP) | 4096 | — | — | — | — | — | **not run** — see §7 |

Winner on decode at 4k: **tie at ~20 tok/s** (Vulkan 20.1, HIP 20.0 best case) — Vulkan is the only
one that reproduces it run after run on this box.
Winner on prefill: **Vulkan**, and by a large margin in every window (250 vs 69–217) — but see §6,
the two builds were invoked with the same expert split, so the gap is a real backend difference,
not a configuration difference.

MTP-3 verdict: **it hurt on both llama.cpp builds** (Vulkan 20.1 → 14.3, HIP 20.0 → 9.8–11.0).
It is not a throughput win on this card at this context; it is a loss that grows with acceptance
being high enough to pay for the verify pass but not high enough to pay for itself.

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

**Not measured (time ran out at 22:55):**
* **llama.cpp HIP at 32k** — neither `-ctk q4_0 -ctv q4_0 -ncmoe 28` nor `-ncmoe 30`. This is the
  single most important missing row: the external numbers below say HIP wins 32k by 2×, and that is
  the claim this session was supposed to confirm.
* **MTP-3 at 32k** on either llama.cpp build.
* **PolyStrata, entirely.** Container and command are ready (§3.4); not a single run was started.
  Nothing is known about its load time, pp, tg or whether `--mtp-window 3` drafts at all.
* **colibri with the corrected endpoint** — see below.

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

---

## 9. Files

* `lib.ps1` — lock acquire/release with write-verify and stale detection, 4-probe CPU gate,
  3 s VRAM/CPU sampler, SSE/token-timestamp HTTP client (Windows PowerShell 5.1: `HttpWebRequest`,
  not `System.Net.Http`).
* `run-llamasrv.ps1` — one lock block of llama.cpp runs; run keys `v4 v4m v32 v32q v32qfa0 v32qm
  h4 h4m h32qf16 h32q h32q30 h32q30m h32qfa0`; unique verified-free port per run; readiness from the
  `listening on :port` log line; refuses to measure if the lock was overwritten or a foreign GPU
  process appears.
* `run-poly.ps1` — PolyStrata block (one-shot `--tokens`), parses its own `loaded in` /
  `prompt … tok/s, generated … tok/s` report lines. Not executed.
* `run-colibri.ps1` — colibri block: `coli serve` + `POST /v1/completions`, model id read from
  `/v1/models`, no warm-up request (prefix cache), `COLI_PREFIX_STORE=0`.
* `probe-colibri.ps1` — route/shape probe used to find the 404 cause.
* `prompt.txt`, `prompt_ids.txt`, `logs\tokenize.txt` — the 517-token prompt and its token ids.
* `logs\<tag>.log` — per-block log (lock line, CPU gate history, every command line, every engine
  report line, per-run VRAM window, background CPU).
* `logs\<tag>.sampler.csv` — 3 s sampler: dedicated MiB, shared MiB, free RAM, pagefile, process
  working set, CPU %, other CPU %.
* `logs\<tag>\<tag>.<run>.stderr.log` — the raw engine logs the numbers were read from.
