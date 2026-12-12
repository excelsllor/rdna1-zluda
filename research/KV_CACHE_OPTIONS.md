# KV-cache optimisation that is **not** quantisation — inventory, literature, gfx1010 filter, experiment plan

Target: **Qwen4-35B-A3B** (`qwen4exp`), RX 5700 XT 8 GB, **gfx1010**, 421 GB/s measured DRAM peak.
Engine of record: **PolyStrata** `strata-poly.exe` (RDNA1 HIP build, `v0.2.20-poly.13`).
Read-only study: no GPU was run, nothing was downloaded, nothing was built, no git commit, `EXPERIMENTS_RDNA1.md`
and `vault\*` untouched.

Owner: `kv-options` (subagent of `lead`). Date 2026-12-12.

**Evidence tags used throughout**

| tag | meaning |
|---|---|
| **[M]** | measured on this machine, in our own reports — cited by file and section |
| **[L]** | read from the loader / `--help` / GGUF metadata on this box — a fact about our artefacts |
| **[V]** | vendor claim from PolyStrata's repo docs (`raw.githubusercontent.com/simplexai-labs/PolyStrata/main/docs/…`) — **not** our measurement |
| **[A]** | quoted from a paper's **abstract**, fetched this session via `export.arxiv.org/api` |
| **[R]** | from the paper's **body**, recalled, **not** re-fetched — lowest confidence, flagged so it can be checked |
| **[C]** | my arithmetic from the numbers above; the work is shown so it can be audited |

---

## 0. The verdict in one page

1. **On this card, KV is a VRAM problem, not a bandwidth problem.** With the QSA indexer doing its job, attention
   costs about **0.3 ms of a 19.4 ms decode step at 128k (≈1.5 %)**. Dense attention over the full 128k would cost
   6.4 ms (33 %) — but neither engine will do that, because both already apply the model's own 2,051-cell budget
   (§1.4). **Every method whose only benefit is "read fewer KV cells" can win at most ~1.5 % here.** That single
   arithmetic fact eliminates most of the literature for us, and it is the spine of §3.
2. **What is left is bytes resident in VRAM**, and there the model has already spent the big architectural levers:
   30 of its 40 trunk layers have **no growing KV at all** (linear/GDN attention, 63 MiB constant), and the 10 that
   do use **GQA 16→2 heads**. We start 4× ahead of a dense model and 8× ahead of MHA.
3. **PolyStrata's `--basinkv` is exactly the missing piece, and it is also unvalidated on gfx1010.** It keeps a
   **62–122 MiB** hot slab at 128k (vs 3,200 MiB dense) and the rest in pinned RAM **[V]**. Vendor evidence on an
   NVIDIA card under an 8 GB-class VRAM cap: 128k decode **46.10 → 72.21 tok/s (+57 %)** and prefill **3,215 →
   1,972 tok/s (−39 %)** **[V]**. The HIP path compiles and is community-verified on **gfx1201**, but the vendor's own
   page says "**not yet tested on hardware**: physical AMD GPU execution under HIP" **[V]**.
4. **`--kv-resident` (exact streaming, no sparsity) is dead on arithmetic alone**: it streams the whole cold KV every
   token, i.e. 3,200 MiB/token at 128k; the vendor measures 39.28 → **5.89 tok/s** at 128k on Qwen3.6 **[V]**, and
   the same arithmetic on our card gives ~6 tok/s. Note this is a *measurement of the PCIe wall*, and it is the number
   that makes sparse offload mandatory rather than optional.
5. **Ranked shortlist** (§3.3): ① `--basinkv` (quest index, int8, **without** `--basinkv-qsa`) at ≥128k;
   ② `STRATA_KV_PREFETCH=1` + `--prompt-batch` against the prefill tax ① creates; ③ `--basinkv-qsa`, conditional on
   it beating ① on quality *and* surviving its own 640 MiB resident-indexer cost. Everything else is ruled out in §3.4
   with a reason, not a shrug.
6. **Single most informative cheap experiment**: the **128k A/B in PolyStrata, dense vs `--basinkv`, interleaved in
   one lock block** (§4, E1), preceded by a 60-second 4k smoke test of the flag. It answers fit, decode, prefill tax
   and the expert-cache exchange rate in one lease.
7. **Quality**: `--basinkv` is **not** lossless — it is approximate re-selection of which ~2,176 cells get attended
   (§5.1). It is, however, *approximately the budget the model was trained with*, which is why the vendor's NIAH is
   100 % and why uniform whole-document aggregation is the documented failure mode **[V]**. §5.2 gives the cheap
   instrument that can actually see a 1–3 % effect — and says plainly that `llama-perplexity` cannot.

---

## 1. Inventory: what already exists in our stack

### 1.1 The model's real KV geometry — read from the GGUF, not assumed

Source: `bench\qwen4_audit\meta_shard1.txt` **[L]**, `bench\qwen4_audit\REPORT.md` §2.1 **[L]**, and the loader's own
lines in `bench\qwen4_longctx\REPORT.md` §2.1 **[M]**.

| key | value | consequence |
|---|---|---|
| `block_count` | 41 (40 trunk + 1 MTP) | — |
| `attention.recurrent_layers` | `True` everywhere **except 3, 7, 11, … 39** | **30 of 40 layers have O(1) state**, not a growing KV |
| `full_attention_interval` | 4 | 10 full-attention (QSA) layers |
| `attention.head_count` / `head_count_kv` | 16 / **2** | GQA **8:1** — already spent |
| `attention.key_length` / `value_length` | 256 / 256 | 2 heads × 256 × 2 B × (K+V) = **2 KiB/layer/token** |
| `attention.indexer.head_count` / `key_length` | 4 / 128 | indexer |
| `attention.indexer.top_k` | **2048** | the attention budget |
| `attention.compress_ratios` | 4 on layers 3,7,…,39 (and 40), else 0 | `indexer_kpool = 4` |
| `ssm.state_size` / `group_count` / `inner_size` / `conv_kernel` | 128 / 16 / 4096 / 4 | the 30 linear layers' constant state |

Per-token cost, reconciled against the loader to the megabyte:

```
dense attention KV : 10 layers x 2 KV heads x 256 dim x 2 (K,V) x 2 B = 20.00 KiB/token
QSA indexer KV     : 10 layers x (128 raw + 128 pooled) x 2 B         =  5.00 KiB/token
                                                                        ------------
                                                                        25.00 KiB/token
```

`indexer_kpool_row = 2` — "raw key | pooled key", `src\models\qwen4exp.cpp:81`, with the layout explained at
`src\llama-memory-hybrid-idx.cpp:55,588` — is what makes the indexer exactly 5 KiB, and the row arithmetic
reproduces the loader's `-c 32768 → 160.00 MiB` indexer cache **[M]**.

| context | dense KV | indexer | total | share of the 1,060 MiB the card has left after weights **[M]** |
|---:|---:|---:|---:|---:|
| 4,096 | 80 MiB | 20 MiB | 100 MiB | 9 % |
| 32,768 | 640 MiB | 160 MiB | **800 MiB** | 75 % |
| 131,072 | 2,560 MiB | 640 MiB | **3,200 MiB** | 302 % — does not fit |
| 262,144 | 5,120 MiB | 1,280 MiB | **6,400 MiB** | 604 % |

**The binding point is ≈42,000 tokens** (`1,060 MiB ÷ 25.00 KiB`) **[M]** `bench\qwen4_longctx\REPORT.md` §7.1. That
is the number this whole document is trying to move.

### 1.2 PolyStrata's knobs, read from its own `--help` and docs

Help text: `bench\qwen4_engines\logs\poly-help.txt` (241 lines) **[L]**. Docs: `docs/` on
`simplexai-labs/PolyStrata@main` **[V]**.

**KV-relevant flags, verbatim from the help [L]:**

| flag | what the help says | in scope? |
|---|---|---|
| `--max-context N` | "tokens the attention caches hold (default 8192)" | yes — the budget knob |
| `--kv fmt` | "the K and V attention caches' **format** … fp16 (default) … q8_0 … q4_0 … fp8" | **out of scope — this is quantisation** |
| `--kv-whole` | "give the attention caches VRAM for the whole context at load (default: as the conversation grows, the expert cache having the rest until then)" | yes — VRAM timing |
| `--kv-resident N` | "attention-cache cells kept resident in VRAM, **streaming the rest from host RAM** (default: 0 = all of them in VRAM; with `--kv-whole`, fully resident)" | yes — the *exact* offload |
| `--basinkv` (alias `--kv-sparse`) | "opt-in **BasinKV sparse KV offload + lookahead prefetch** (qwen35moe / clover_moe / qwen4exp / inkling2, CUDA/**HIP**). Keeps a fixed FP16 hot slab in VRAM and offloads full history to pinned RAM with GPU block summary index" | **yes — the centrepiece** |
| `--basinkv-resident N` | "hot-slab tokens per layer, multiple of 256 ≥ 256 (**default 2048**)" | yes |
| `--basinkv-cap N` | "max cold blocks admitted per KV head per step, 1..64 (**default 8**)" | yes |
| `--basinkv-index quest\|sphere` | "GPU block index: **quest** (INT8 shrunk-box, default) or sphere (INT4 WHT)" | yes |
| `--basinkv-kv-quant int8\|wht_int4` | "host KV storage format" | yes (host-side, not VRAM) |
| `--basinkv-qsa` | "pick BasinKV's blocks with **the model's own QSA indexer** instead of the quest/sphere index (qwen4exp; keeps trunk indexers resident; **eager decode, no CUDA graph**)" | **yes — §1.4** |
| `--vram-pool` | "claim the card's VRAM once at load … move it between the expert cache and the attention caches as the context grows and shrinks, in 2 MiB pieces (**needs VMM**)" | **no — this card reports `VMM: no`** **[M]** `bench\qwen4_longctx\REPORT.md` header |
| `--prompt-batch N` | "prompt tokens read at a time (default 1024); about 1.4 MiB of VRAM each" | yes — prefill |
| `--window N` | "the most tokens that go through the model at once while an answer is written" — the **speculative verify block**, default 8 | **not a KV window** |

**Two corrections to the task brief, both load-bearing:**

1. **`--window` is not an attention window.** It is the speculative-verification block width, and `--mtp-window`
   is the draft depth **[L]** (`poly-help.txt:42-45,73-74`), confirmed on the engine's own report line **[M]**
   `REPORT.md` §12.1. **PolyStrata exposes no sliding-window-attention flag at all** — I read all 241 help lines;
   there is no `--swa`, no `--sliding`, no window-per-layer. Any plan that assumed it had one is wrong.
2. **`--kv` is quantisation** (a format list), not "KV options". It is out of scope by the brief, and the brief's
   `--kv fmt` and the owner's q4_0 result are the same lever.

### 1.3 What `--basinkv` actually does

From `docs/BASINKV.md` **[V]**, which is unusually concrete, plus the help text:

* **Hot slab.** A fixed FP16 working set in VRAM, `--basinkv-resident` tokens per full-attention layer
  (default **2,048**). Block size **B = 16 tokens**; the default 2,048 splits as **4 sink + 112 sparse + 12 local
  blocks**, plus the open tail. So the slab already holds 1,792 *dynamically chosen* cells, not just recent ones.
* **Cold tier.** Full history in **pinned** host RAM, `int8` (default, per-token symmetric) or `wht_int4`
  (randomised Walsh–Hadamard + INT4, ~2× smaller).
* **Index.** A GPU-resident block summary: `quest` = outward-rounded INT8 min/max bounds, **2·D + 8 B/block**;
  `sphere` = WHT-rotated INT4 centroid + radii, `D/2 + 8 B/block`. Blocks are scored every step and the top ones
  **prefetched asynchronously over PCIe before the next token needs them** (1-hop successor co-fetch:
  `score'[b+1] = max(score[b+1], nextafter(score[b], -inf))`).
* **Short-context parity.** Below `pos < basinkv_resident` the slab fills linearly and the engine says outputs are
  **bit-identical** to dense FP16 → 7/7 and 32/32 token identity in the vendor's own tests **[V]**.
* **Prefill.** Prompts longer than the slab run "exact chunked online-softmax attention over materialized host KV"
  and **prime the sparse set with the last prompt query**.
* **What it cannot do.** "Quality boundary: … uniform whole-document aggregation tasks … can degrade; increase
  `--basinkv-resident` (e.g. 4096) or use `--kv-resident` when exact full-document aggregation is required" **[V]**.
  And: "**not combined with `--kv-resident` or `--kv`**" **[V]**.

**The three vendor numbers that matter to an 8 GB card [V]** (Qwen4-35B-A3B, RTX 4090 D 24 GB, `UD-IQ2_XS`):

| configuration | KV in VRAM | decode tok/s | prompt tok/s | peak VRAM |
|---|---:|---:|---:|---:|
| 128k, native FP16 | 3,200 MiB-class | 117.64 | 4,392.9 | 15,987 MiB |
| 128k, `--basinkv quest+int8` | **122.2 MiB** (+1,300 MiB RAM) | 121.6–122.0 | 2,449–2,482 | 13,389 MiB |
| 256k, `--basinkv quest+int8` | **204.1 MiB** (+2,600 MiB RAM) | 110.26 | 1,443.0 | 13,463 MiB |
| **128k, native FP16, capped to 7.5 GiB** | 3,200 MiB-class | **46.10** | 3,215.0 | 7,781 MiB |
| **128k, `--basinkv quest+int8`, capped to 7.5 GiB** | **122.2 MiB** | **72.21 (+57 %)** | 1,972.5 (−39 %) | 7,851 MiB |

The bottom two rows are the ones to read: **under a VRAM cap, dense KV costs you 61 % of your decode** because it
evicts the expert cache, and `--basinkv` gives back more than half of that. That is precisely our 8 GB situation.
The price is **~40 % of prefill at 128k**, because every prompt token must be written through to pinned RAM.

### 1.4 Is the QSA indexer already a sparse-attention mechanism we pay for but do not exploit?

**In both engines it is already exploited for reads. What is not exploited is storage.** This is the single most
important finding of the inventory, and it reorders the entire literature.

The mechanism **[L]** (`src\models\qwen4exp.cpp:811-945`, `llama-memory-hybrid-idx.cpp:488,619,780`):

* QSA pools indexer keys in blocks of `compress_ratio = 4` cells (`indexer_kpool`), scores pooled blocks with the
  model's own 4-head lightning indexer, and keeps the top `top_k / kpool = 512` blocks — **n_sel = 4·512 + 3 = 2,051
  cells per layer per row**.
* `llama-graph.cpp:1276`: "kv_rows and the mask stay unallocated if all attention layers have their own (e.g. qwen4exp
  QSA)" — the selection is per layer.
* `llama-memory-hybrid-idx.cpp:488`: "graph reservation walks a full context, and **qwen4exp builds the sparse
  attention only when this is set**" — i.e. the sparse path is real, not vestigial.
* PolyStrata agrees from the other side: `docs/QSAROWS.md` **[V]** describes `qsa_block_scores` at **32,769 blocks**
  at 131k, "top-k, attention over each row's selection, indexer append", and says the engine's decode **already**
  runs it (a micro-bench exists to make it cheaper).

**So the read is already bounded:** at 128k the model attends ≤2,051 of 131,072 cells per layer = **1.56 %**, and
`ggml_top_k` makes it exact.

**What we still pay for in full is the storage**: 131,072 cells per layer × 2,048 B, i.e. 3,200 MiB, to serve 1.56 %
of them per token.

**[C] The arithmetic that follows, and that ranks everything else:**

```
budget at 51.46 tok/s (MTP-2)        19.43 ms/token
attention with QSA at 128k:
  selected cells  10 x 2051 x 2048 B = 42.0 MB     0.100 ms
  indexer scoring 10 x 32768 x 256 B = 80.0 MB     0.190 ms
                                            total  0.290 ms = 1.5 % of the step
attention WITHOUT QSA (dense) at 128k:
  10 x 131072 x 2048 B = 2.68 GB                   6.37 ms = 33 % of the step
```

Cross-check against the measurements: llama.cpp's `tg(4k)/tg(32k)` is **1.01** and only **1.11** with the window
actually filled to 27,972 tokens **[M]** `REPORT.md` §2.1; PolyStrata is 37.6 → 38.65 with *no* fall at all **[M]**
§12.2. If attention reads dominated, 128k could not be free — and with QSA it is not: 1.5 % of the step.

**Three corollaries**

* **A method that only reduces attention reads is worth ≤1.5 % here.** Quest, SparQ, InfLLM, MInference,
  StreamingLLM-as-a-speed-trick, H2O-as-a-speed-trick: all sit under that ceiling.
* **A method that reduces bytes resident in VRAM is worth the expert cache it buys back** — the exchange rate is
  measured, not guessed: **575 MiB of KV = +7 % decode** at 32k in llama.cpp **[M]** `bench\qwen4_longctx\REPORT.md`
  §5, and in PolyStrata every freed MiB becomes an expert slot directly (1,912 experts in 2.4 GiB ≈ **1.29 MiB per
  expert** **[M]** `REPORT.md` §10.2).
* **The model already did the architectural work**: 30/40 layers O(1), GQA 8:1, and a learned 2,051-cell budget.
  Post-hoc methods are competing with a *trained* selector, and they are competing for the last 1.5 %.

### 1.5 llama.cpp: the non-quantising options, and what each is actually for

Read from `common\arg.cpp` in `D:\Ai_Progs\llama.cpp` @ `5a09582` **[L]**:

| flag | line | what it does | for our problem |
|---|---:|---|---|
| `-nkvo, --no-kv-offload` | 2399 | "whether to enable KV cache offloading (default: enabled)" → **KV stays in host RAM** and is copied per layer | **a memory win with a fatal bandwidth bill** — see below |
| `--swa-full` | 1673 | "use full-size SWA cache (default: false)" | **no-op here** — qwen4exp has no SWA layers; only 10 QSA + 30 recurrent |
| `-kvu, --kv-unified` | 1708 | "single unified KV buffer shared across all sequence slots (default: enabled if number of slots is auto)" | **no-op at `-np 1`** — nothing to share |
| `--cache-reuse N` | 3639 | "min chunk size to attempt reusing from the cache via KV shifting, requires prompt caching" | **prefill-only win**, not a KV-size win; exact |
| `--context-shift` / `--no-context-shift` | 1724 | shift the window when generation overruns `-c` | exact, but it *is* eviction of the front — lossy for anything that looked there |
| `-ctk/-ctv` | 2421/2434 | KV **type** | out of scope (quantisation) |
| `-fa` | 1738 | `[on\|off\|auto]` | quantised V needs it (`quantized V cache requires flash_attn` **[M]** §2.1) |

**[C] Why `-nkvo` cannot be the answer.** It streams the *whole* cold KV per token:

```
at 32k :  800 MiB/token  -> at a generous 20 GB/s over PCIe 4.0 x16 = 40 ms  = 25 tok/s ceiling
at 128k: 3,200 MiB/token -> 160 ms                                            =  6 tok/s
```

The vendor measures the same wall for the equivalent exact mode (`--kv-resident 2048` at 128k: **39.28 → 5.89
tok/s**) **[V]**. So `-nkvo` is not a candidate — but it *is* the cheapest way to **measure our real PCIe-to-pinned
rate**, which every offload model in this document needs as an input (§4, E2). Use it as an instrument, not a
solution.

The honest summary for llama.cpp: **it has no non-quantising KV *size* lever that is also a speed lever.** Its
long-context story is `-ctk q4_0` (out of scope), prompt caching (prefill), and nothing else.

---

## 2. The literature, organised by mechanism

Not by paper. For each family: **assumption → inference cost → what it claims → needs training / custom kernel /
fixed architecture**. Numbers marked **[A]** are from the abstract I fetched; **[R]** are from memory and should be
checked before anyone leans on them.

### 2.1 Eviction / heavy hitters

The family premise: a small, *input-dependent* subset of past tokens carries most of the attention mass, so drop the
rest and keep the budget fixed. Cost at inference: **one score per cached token per step** (cheap) and an
**irreversible** loss of everything dropped.

| method | arXiv | claim **[A]** | needs |
|---|---|---|---|
| **StreamingLLM** | 2309.17453 | keep the first *k* tokens ("attention sinks") + a recent window; Llama-2/MPT/Falcon/Pythia stable to 4M tokens with no fine-tuning; "up to 22.2× speedup" vs sliding-window **recomputation** | no training (a sink-token pre-training variant is optional); no custom kernel |
| **H2O** | 2306.14048 | heavy-hitter oracle, retain recent + H₂; 20 % heavy hitters; "up to 29× throughput over DeepSpeed Zero-Inference / HF Accelerate, 3× over FlexGen"; same batch "latency up to 1.9×" | no training; kernel support for the gather |
| **SnapKV** | 2404.14469 | choose per-head clustered important positions using an "observation window" at the end of the prompt; 16K inputs: "3.6× generation speed, 8.2× memory efficiency"; 380K context on one A100-80GB | no training; needs a prefill-time scoring pass |
| **Scissorhands** | 2305.17118 | "persistence of importance": a token important once stays important; fixed budget, "up to 5× memory reduction without compromising quality", 20× with 4-bit | no training |
| **TOVA** | 2401.06104 | casts the decoder as a bounded multi-state RNN; keep the top-attention token each step; "nearly on par with the full model using in some cases 1/8 of the cache, 4.8× higher throughput" | no training; no kernel |

**What it assumes, and why that assumption is already spent on Qwen4.** All five assume the model has *no* learned
notion of which cells matter — that a heuristic must invent one. Qwen4 has a **trained** indexer that picks 2,051
cells per layer (`indexer.top_k = 2048`, `kpool = 4`) **[L]**. Substituting H2O's accumulated-attention heuristic for
a selector the model was trained against is not a compression of the same object; it is a *different* object, and §5
explains why it should be worse. The one legitimate use of this literature here is as a **vocabulary**, not as a
patch: "sink + local + sparse" is exactly BasinKV's `4 sink + 112 sparse + 12 local` block layout **[V]**.

### 2.2 Query-aware sparsity (the closest family to what we already run)

The premise: *which* cells matter depends on the current query, so score pages per step and load only the top ones.
Cost: **a cheap block-level score pass per layer per step** — precisely what `qsa_block_scores` already is.

| method | arXiv | claim **[A]** | needs |
|---|---|---|---|
| **Quest** | 2406.10774 | per-page min/max key bounds + query estimate; "up to **2.23× self-attention speedup**, 7.03× lower inference latency", negligible accuracy loss | no training; a paged-KV kernel (Triton) |
| **SparQ Attention** | **2312.04985** (not 2408.16767, which is ReconX) | "**up to 8× savings in attention data transfers**" by selectively fetching cache history, on Llama 2/3, Mistral, Gemma, Pythia | no training; needs a top-k approximation + a gather kernel |
| **InfLLM** | 2402.04617 | distant context in "memory units", look up token-relevant units; training-free; pre-trained-on-4k models match long-context-trained baselines; holds to 1,024K | no training; custom kernels |
| **MInference 1.0** | 2407.02490 | three sparse patterns (A-shape, Vertical-Slash, Block-Sparse) chosen per head offline; "**up to 10× prefill latency reduction** on an A100", no fine-tuning | no training; **requires bespoke sparse-attention GPU kernels** |

**For us:** Quest is *already implemented* — it is the `quest` option of `--basinkv-index` **[L]**, with `alpha` (the
shrunk-box radius weight) exposed, auto-set to 0.25 for `head_dim ≥ 256`, i.e. exactly our 256 **[V]**. SparQ's
8× is an *attention-data-transfer* saving; §1.4 says attention data transfer is 1.5 % of our step, so 8× off it is
worth ~1.3 %. MInference targets prefill on dense attention; our prefill is already linear in *n* because QSA selects
2,051 cells per row, so its A-shape/Vertical-Slash patterns have nothing left to exploit — and its kernels do not
exist for HIP/gfx1010.

### 2.3 Layer-wise and head-wise budgets

The premise: importance is not uniform across depth or heads, so a uniform budget is wasteful.

| method | arXiv | claim **[A]** | needs |
|---|---|---|---|
| **PyramidKV** | 2406.02069 | "pyramidal information funneling": more cache in lower layers, less in higher; LongBench with "12 % of the KV cache"; 128 entries → Llama-3-70B 100.0 on NIAH | no training; per-layer budget plumbing |
| **PyramidInfer** | 2405.12532 | crucial KV count falls layer by layer; "2.2× throughput vs Accelerate, >54 % KV memory reduction" | no training |
| **Ada-KV** | 2407.11550 | first **head-wise** adaptive budget, plug-in on top of eviction methods; theoretical loss upper bound; 13 Ruler + 16 LongBench datasets | no training; needs an eviction method underneath |
| **DuoAttention** | 2410.10819 | "retrieval heads" need full KV, "streaming heads" only sinks+recent; **2.55× memory (MHA) / 1.67× (GQA)**, decode 2.18×/1.50×, prefill 1.73×/1.63×; with quantisation 3.3M context on one A100 | **needs an optimisation pass on synthetic data** to find the retrieval heads; custom kernels |

**For us, the geometry defeats this family twice over:**

* **Head-wise** has almost nothing to work with: `head_count_kv = 2` **[L]**. DuoAttention's 1.67× for GQA comes
  from models with 8 KV heads; with 2 you get a *binary* choice per layer, which is `--basinkv-resident` per layer at
  best.
* **Layer-wise** has 10 KV layers, 30 already O(1). PyramidKV's 12 % figure is measured against 32 dense layers; our
  equivalent is already 10/40 with a 1.56 % read budget.

DuoAttention is nevertheless the most *interesting* paper in this family for us, because it says retrieval heads are a
minority — and our model is a hardware instantiation of that idea: 30 of 40 layers are "streaming" by architecture.
That is worth one sentence in any write-up, not an experiment.

### 2.4 Structural offload: KV on CPU/disk with prefetch, paging, chunked prefill

The premise: VRAM is the scarce resource; put cold KV somewhere cheaper and hide the fetch.

| work | arXiv / source | claim **[A]/[V]** | needs |
|---|---|---|---|
| **CachedAttention** | 2403.19708 | hierarchical KV cache across memory/storage for multi-turn; layer-wise pre-loading + async save; "TTFT −87 %, prefill throughput up to 7.8×, end-to-end cost −70 %" | multi-turn serving; not a single-shot long prompt |
| **InfiniGen** | 2406.19707 | speculate the next layer's important tokens from the current layer's inputs, prefetch only those; "up to **3.00×** over prior KV management" on offloading systems | needs a rehearsal pass and a custom kernel |
| **FlexGen** | 2303.06865 | LP-solved placement of weights+KV across GPU/CPU/disk; OPT-175B on one 16 GB GPU at 1 tok/s with **batch 144** | **batch ≫ 1** — the whole point is amortising I/O |
| **PagedAttention / vLLM** | 2309.06180 | paging kills KV fragmentation; "2–4× throughput at the same latency" | **batch > 1**, many sequences |
| **Sarathi-Serve** | 2403.02310 | chunked prefill + stall-free scheduling; 2.6× (Mistral-7B) / 3.7× (Yi-34B) / 5.6× (Falcon-180B) serving capacity | **batch > 1** |
| **PolyStrata `--basinkv`** | `docs/BASINKV.md` **[V]** | 128k in **122 MiB** VRAM; +57 % decode under a 7.5 GiB cap; −39 % prefill at 128k; NIAH 100 % 8K–256K | **flag only** (no code) |
| **PolyStrata `--kv-resident`** | `docs/BASINKV.md` **[V]** | exact, streams everything: 128k = **5.89 tok/s** vs 39.28 | flag only, but unusable |
| **`STRATA_KV_PREFETCH=1`** | `docs/KV_PREFETCH.md` **[V]** | overlap the next layer's KV upload with the current layer's compute: **prefill −5.3 % at 32K, −4.1 % at 64K**, no decode change, PCIe 3.0 | env var; **HIP unvalidated** |

**This is the only family that attacks the real constraint.** Note the split within it: everything that needs
**batch > 1** (FlexGen, PagedAttention, Sarathi, CachedAttention's amortisation) is inapplicable at `-np 1`, which is
our entire use case. What survives is single-sequence offload with **sparsity** — and that is exactly one
implementation, `--basinkv`.

### 2.5 Architectural

| lever | arXiv | claim **[A]** | post-hoc on Qwen4? |
|---|---|---|---|
| **MLA** (latent KV) | 2405.04434 (DeepSeek-V2) | compress KV into a latent vector: "**−93.3 % KV cache**, 5.76× max generation throughput" | **no** — changes the attention block and its weights; needs pre-training |
| **GQA** | 2305.13245 | uptrain MHA→GQA at 5 % of pre-training compute; quality near MHA at MQA speed | **already used**: 16 query / 2 KV heads = 8:1 **[L]** |
| **CLA** (cross-layer attention) | 2405.12981 | share KV heads between adjacent layers: "**another 2×** KV reduction, nearly MQA accuracy" | **no** — trained from scratch in the paper (1B/3B) |
| **MLKV** | 2406.09297 | share KV across layers: "down to 6× smaller than MQA" | **no** — uptrained Pythia |
| **YOCO** | 2405.05254 | decoder-decoder, cache KV once in a self-decoder, cross-decode: "orders of magnitude" memory/prefill gains, 1M context | **no** — different architecture |
| **hybrid linear attention** | — | 30 of 40 layers are GDN/linear with a constant 63 MiB state **[L]/[M]** | **already in the weights** — this is the biggest single saving and it is already ours |

**The honest statement:** the architectural family is where the 10× lives, and **every member of it needs training**.
Qwen4 has already banked the two cheapest ones (GQA, and a 75 %-linear trunk). What is left post-hoc is not
architecture; it is memory hierarchy.

---

## 3. The honest filter for gfx1010

### 3.1 What this card changes about the usual calculus

| property | value | consequence for KV work |
|---|---|---|
| VRAM | 8,176 MiB, ~1,256 MiB desktop, 5,277 MiB weights **[M]** | KV competes with the **expert cache**, 1.29 MiB/expert **[M]** |
| DRAM peak | **421 GB/s** measured **[M]** | attention reads are cheap *relative to* expert matvecs, which run at 51–56 % of peak **[M]** |
| matrix/dot instructions | **no tensor cores, no `v_dot`** per the owner's established measurement | no FlashAttention-class sparse kernel; every kernel is hand-written HIP |
| VMM | **no** (`gfx1010:xnack- (0x1010), VMM: no`) **[M]** | `--vram-pool` unavailable; VRAM cannot be re-balanced mid-run |
| decode shape | 51.46 tok/s with MTP-2, 38.65 plain, at 32k **[M]** | step budget **19.4 ms** — the denominator for every "% of step" claim |
| batch | **1** | kills FlexGen / PagedAttention / Sarathi / CachedAttention's amortisation |
| warp size | 32; no `__syncwarp` on old HIP — version-gated **[V]** `OLDER_GPUS.md` | the HIP port of any CUDA kernel is not a recompile |

One caveat on the "no dot instructions" premise, offered as a **discrepancy to resolve, not a correction**:
PolyStrata's own RDNA1 build notes say gfx1010 takes "the native signed dot4 (`v_dot4_i32_i8`) where the compiler has
`__builtin_amdgcn_sdot4`", with `-DSTRATA_GFX1012_SDWA_DOT` / `-DSTRATA_GFX1012_PORTABLE_DOT` as alternates **[V]**
`OLDER_GPUS.md` §AMD. If integer-dot4 is in fact available, an INT8 block-scoring kernel (Quest's shrunk box,
BasinKV's index) is materially cheaper than the owner's premise implies — and that is good news for option ①, not
bad. It does **not** imply fp16 dot2 or any matrix instruction.

### 3.2 The two ceilings, computed

```
CEILING A -- "fewer attention reads"
  attention with QSA at 128k = 0.29 ms of a 19.43 ms step = 1.5 %
  -> the entire query-aware-sparsity + eviction-for-speed literature can win at most 1.5 % here.
  -> and it can only win it by beating the model's own trained 2,051-cell selector, which is the
     stronger selector by construction.

CEILING B -- "fewer bytes resident in VRAM"
  dense KV at 128k = 3,200 MiB;  the card has ~1,060 MiB left for KV at the 42k point  [M]
  -> 128k dense does not fit, full stop; and PolyStrata has no --vram-pool (no VMM) to paper over it.
  -> basinKV at 128k = 62-122 MiB hot slab + 42 MiB quest index  [V]/[C]
     freed = 3,200 - 164 = 3,036 MiB  /  1.29 MiB per expert  =  ~2,350 expert slots
     against ~700-900 slots if the 3,200 MiB came out of the expert cache instead.
  -> that is the whole game, and it is one flag.
```

### 3.3 Ranked shortlist — benefit ÷ effort, with the filter applied

| rank | option | expected benefit here | effort | risk | why it is where it is |
|---:|---|---|---|---|---|
| **1** | **`--basinkv` (quest + int8), no `--basinkv-qsa`** at ≥128k in PolyStrata | **3.2 GiB → ~164 MiB of KV VRAM at 128k**; +57 % decode under an 8 GB-class cap in the vendor's own measurement **[V]**; restores the expert cache to 32k levels | **zero code**, one flag pair | **untested on gfx1010**; −39 % prefill at 128k **[V]**; lossy (aggregation) | only option that moves the binding constraint, and it moves it by 20×. Keeps CUDA graphs. If the HIP path is broken we learn that in 60 seconds. |
| **2** | **`STRATA_KV_PREFETCH=1` + `--prompt-batch` sweep** | attacks ①'s one real cost, the prefill tax; −4 to −5 % prefill at 32–64K on PCIe 3.0 **[V]** | env var + one flag | HIP unvalidated; small effect | it is the only lever aimed at the cost ① creates, and it is cheaper than ① itself |
| **3** | **`--basinkv --basinkv-qsa`** | *better selection* (the model's own indexer) at the same budget; vendor ships it for qwen4exp specifically | zero code | **keeps trunk indexers resident = 640 MiB at 128k** — 25 % of the VRAM we just saved — **and forces eager decode (no graphs)** **[L]** | ranked below ① on purpose: on an 8 GB card its index cost is real and its graph cost is real. Only worth it if ① measures *worse quality* than we can tolerate. |
| **4** | **`--basinkv-resident 3072/4096`** | the documented quality escape hatch for aggregation tasks **[V]**; costs 124–244 MiB | zero code | more VRAM | not a separate option — it is ①'s quality knob, and it belongs in the sweep (E5) |
| **5** | **indexer-cache halving** (store raw keys only, recompute the pooled key) | **lossless**, 640 → 320 MiB at 128k (160 → 80 at 32k); = 250 more expert slots at 128k | a contained kernel patch (`kpool_row = 2` → 1, pooling at score time) | 4× the QSA scoring bandwidth (80 → 320 MiB/token, +0.6 ms) | the only *lossless* post-hoc storage reduction I found. Below ① because ① already frees 20× more. |
| **6** | `-nkvo` / `--kv-resident` | none as a solution | zero | — | kept only as **the PCIe instrument** (E2) |
| — | everything in §2.1, §2.2 (except as already implemented), §2.3, §2.5 | ≤1.5 % or needs training | — | — | §3.4 |

### 3.4 Ruled out, plainly — and why

| ruled out | reason (not a shrug) |
|---|---|
| **StreamingLLM, H2O, SnapKV, Scissorhands, TOVA** | They exist to *invent* a selection signal. Qwen4 **has** a trained one (`indexer.top_k = 2048`) that is already applied every step **[L]**. Replacing a learned selector with accumulated attention is not a compression of the same object; it is a different, worse object. And their *speed* benefit is capped at 1.5 % by Ceiling A, while `--basinkv` gets the *memory* benefit with reversibility (cold tier) that eviction does not have. **All are lossy and none is cheaper than a flag.** |
| **Quest, InfLLM, SparQ, MInference — as new implementations** | Quest **is** `--basinkv-index quest` **[L]**; reimplementing it would be reimplementing a flag. InfLLM/SparQ are attention-transfer plays against Ceiling A. MInference is prefill-only, needs bespoke sparse kernels that **do not exist for HIP/gfx1010**, and its premise (dense O(n²) prefill) is false here because QSA selects 2,051 cells per row. |
| **PyramidKV, PyramidInfer, Ada-KV, DuoAttention** | Geometry defeats them: **2 KV heads** makes head-wise budgets binary; **10 KV layers, 30 already O(1)** makes layer-wise pyramids nearly moot. DuoAttention additionally needs an offline optimisation pass and custom kernels. Their published wins (12 % of cache, 2.55×) are measured against dense-MHA baselines we are 4–8× ahead of. |
| **MLA, CLA, MLKV, YOCO, cross-layer sharing** | **All need training or a different checkpoint.** DeepSeek-V2's −93.3 % is a pre-training decision. Nothing here is a patch. Qwen4 already banked GQA and a 75 %-linear trunk. |
| **PagedAttention / vLLM, FlexGen, Sarathi-Serve chunked prefill, CachedAttention** | **All pay off at batch > 1.** We run `-np 1`; a single contiguous sequence with 2 KV heads has no fragmentation to recover and no I/O to amortise across requests. PolyStrata already chunks the prompt (`--prompt-batch 1024`) **[L]**. |
| **Anything needing FlashAttention-style sparse kernels** | We have no tensor cores and no `v_dot`; every kernel is hand-written HIP; the HIP port is version-gated on `__syncwarp` and dot builtins **[V]**. A Triton/CUDA sparse-attention kernel is not a port, it is a rewrite, and Ceiling A caps the payoff at 1.5 %. |
| **`--vram-pool`** | **Needs VMM; this card reports `VMM: no`** **[M]**. Unavailable, not merely untried. |
| **Lowering `indexer.top_k` in the GGUF** (e.g. 2048 → 1024) | Tempting and cheap, but it **reduces reads, not storage** — `n_ctx` still allocates every cell. Ceiling A applies: worth ≤1.5 %, and it is lossy without retraining (the loader validates `top_k % kpool == 0` **[L]** `qwen4_audit` §5.7). **Dismissed on arithmetic, not on taste.** |
| **`-nkvo`, `--kv-resident`** as solutions | 3,200 MiB/token at 128k = ~6 tok/s. Measured analogue: 5.89 tok/s **[V]**. Instrument only. |

---

## 4. The experiment plan, cheapest first

**Protocol for every GPU block** (unchanged from our own rules): CPU-quiet gate → atomic lock
`D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock` (12-minute lease, never renewed in place) → sampler → runs → release.
Harness: `bench\qwen4_engines\run-polysweep.ps1` (atomic `CreateNew` lock, 3 s sampler, per-run quiet gate, three
rejection signs) — it **throws on an unknown variant**, so each new variant needs a one-line case in `Get-Extra`
(line 42). Nothing outside `bench\qwen4_engines` is edited.

**One patch, needed for E1 onwards (~6 lines, `run-polysweep.ps1` line ~42):**

```powershell
if ($v -eq 'basin')    { return @('--no-draft','--lookup','0','--basinkv') }
if ($v -eq 'basinqsa') { return @('--no-draft','--lookup','0','--basinkv','--basinkv-qsa') }
if ($v -eq 'basin4k')  { return @('--no-draft','--lookup','0','--basinkv','--basinkv-resident','4096') }
if ($v -eq 'basinbi')  { return @('--no-draft','--lookup','0','--basinkv','--basinkv-index','sphere','--basinkv-kv-quant','wht_int4') }
```

`--no-draft --lookup 0` is **mandatory in every control** — `--lookup 0` alone is MTP-8 and 11 % *slower* than
greedy, and `--no-draft` alone is the n-gram predictor at +132 % **[M]** `REPORT.md` §12.1. Any row without both is
not a decode number.

---

### E0 — the denominator (do this first, or read it off the other agent's block)

**Question:** at 128k, what does PolyStrata actually do with dense f16 KV on this card?
**Why it is not optional:** every later number is a ratio to it, and the other agent is measuring 128k/256k right
now — if their block answers it, skip to E1 and save a lease.

```powershell
cd D:\Ai_Progs\Zluda\bench\qwen4_engines
.\run-polysweep.ps1 -Tag poly128-dense -Ctx 131072 -Variants nodraft -MaxNew 16 -TargetClean 2
```

**Metrics:** `prompt ... tok/s`, `generated ... tok/s`, `N of M routed experts in VRAM`, `CPU experts X ms/token`,
`router wait`, sampler peak dedicated / WDDM shared.
**Continue if:** it loads at all. **Abandon if:** it refuses or OOMs — which is itself the headline ("128k does not
fit with dense KV"), and E1 becomes the only path.
**Budget:** prefill at 128k is **unmeasured on this card** and is the plan's biggest unknown: at the 208 tok/s we see
for short prompts it is **10.5 min**, i.e. one whole lease, and a cold page cache makes it far worse (16.2 tok/s was
measured on a cold 517-token prompt **[M]** §10.2). Use `-MaxNew 16`, expect one run per block, and consider 64k
(`-Ctx 65536`) as the cheaper first point.

---

### E1 — **the one to run**: `--basinkv` at 128k, A/B in one block

**Question:** does the HIP BasinKV path work on gfx1010, and does it give back the expert cache?
**Precondition, 60 seconds, part of this experiment:** a 4k smoke test of the flag. If `--basinkv` does not load or
runs off the end of a buffer at 4k, everything below is moot and we have the answer for the price of one warm-up.

```powershell
# 1a. smoke + identity, ctx 4096, frozen expert split so the ids are comparable
.\run-polysweep.ps1 -Tag poly-basin-smoke -Ctx 4096 -Variants nodraft,basin,basinqsa -MaxNew 128 -FreezeExperts
# 1b. the real A/B, ctx 131072, interleaved by the harness
.\run-polysweep.ps1 -Tag poly128-basin -Ctx 131072 -Variants nodraft,basin -MaxNew 16 -TargetClean 2
```

**Metrics:** the four report-line numbers above, **plus** whether `--basinkv` prints its own line at all; and the
token-id identity of 1a (`logs\poly-basin-smoke\*.ids`, byte-compared — the `poly-lid` method **[M]** §12.4).
**Continue if:** (i) 1a gives **128/128 identical ids** under `STRATA_FREEZE_EXPERTS=1` (the vendor claims 7/7 and
32/32 **[V]** — we should be able to reproduce exactness), and (ii) 1b's decode at 128k is **within 15 % of the 32k
number (38.65)** while `experts from VRAM` stays above **35 %**. That combination means 128k became usable.
**Abandon if:** (i) fails — `--basinkv` changes 4k output, so it is not shippable at any context — or 1b's decode is
*worse* than dense, which would mean the prefetch is not hiding the gather on PCIe 4.0 x16.
**Budget:** 1a ≈ 2 min; 1b ≈ 2 leases (one run per lease at 128k).
**Prediction to falsify [C]:** dense 128k decode will land in the **25–33 tok/s** band (expert cache squeezed to
~700–900 slots, CPU experts 5–7 ms/token), and `--basinkv` will restore it to **36–40 tok/s** with ~2,300 slots.

---

### E2 — buy the PCIe constant (the input to every offload model)

**Question:** what is our *real* pinned-host read rate? Every number in §1.3 and §3.2 depends on it and we have never
measured it.
**Method, no new code:** `-nkvo` in llama.cpp is the exact-streaming case; its collapse *is* the measurement.

```powershell
# llama.cpp HIP, 32k, KV in host RAM: 800 MiB/token at the measured tok/s -> GB/s
llama-completion.exe -m <shard1> -ngl 99 -ncmoe 30 -fa 1 -lm mmap -c 32768 -nkvo -no-cnv -f prompt.txt -n 32 -lv 4
```
**Metric:** `tok/s` → `800 MiB × tok/s` = effective MiB/s. **Continue if:** the implied rate is ≥ 8 GB/s (then
`--basinkv`'s 5 MiB/token gather is 0.6 ms, i.e. free, and E1's prediction stands). **If it is < 4 GB/s**, sparse
offload is still fine (the gather is tiny) but *any* dense streaming is hopeless, which sharpens §3.4.
**Budget:** one 5-minute block. **This is the cheapest experiment in the plan after E1a.**

---

### E3 — prefill tax: `STRATA_KV_PREFETCH` and `--prompt-batch`

**Question:** `--basinkv` costs 39 % of prefill at 128k **[V]**. Can we buy it back?
**Method:** A/B/A on the same 32k prompt, `STRATA_KV_PREFETCH` unset vs `1`, and `--prompt-batch` 1024 vs 2048.

```powershell
$env:STRATA_KV_PREFETCH='1'   # then unset for the control arm, interleaved
.\run-polysweep.ps1 -Tag poly-basin-prefetch -Ctx 32768 -Variants nodraft,basin -MaxNew 16
```
**Metric:** `prompt N tokens X tok/s` only (decode is not the point). **Continue if:** ≥3 % prefill recovery at 32k,
which is what the vendor saw on PCIe 3.0 **[V]**; on PCIe 4.0 x16 the ceiling is higher. **Abandon if:** no effect —
then the prefill tax is the price of admission and should be stated as such.
**Budget:** one block, 4 runs at 32k.

---

### E4 — the quality gate that can actually see a difference

**Question:** what does `--basinkv` lose, measured on *this* model, cheaply?
**Three instruments, in increasing cost:**

1. **Exactness below the slab** (already in E1a): 128/128 ids at 4k under a frozen split. Binary, 2 minutes.
2. **Top-5 agreement via `--top-probs 5`** **[L]** (`poly-help.txt:198`). This is the instrument the plan needs and
   nobody has used: for the same 512-token continuation at 32k and 128k, compare dense vs `--basinkv` *per position* —
   does the dense argmax appear in the sparse top-5, and are the argmaxes equal? Cost: two runs per context, and the
   metric has **no ±15 % standard error** the way single-chunk PPL does.
3. **NIAH / passkey** at 8k, 32k, 128k. `bench\qwen4_engines\makelongctx.py` already builds a non-repeating prompt
   of N token ids from this model's own vocab **[L]**; it needs one small addition — splice a passkey sentence at a
   given depth and append the question:

   ```python
   # after ids are built (makelongctx.py line 120), a --needle mode:
   #   needle = enc.encode(f"\n\nThe passkey for cabinet {k} is {code}.\n\n")
   #   pos = int(depth * len(ids)); ids = ids[:pos] + needle + ids[pos:] + enc.encode(f"\n\nQuestion: what is the passkey for cabinet {k}? Answer:")
   ```
   **Metric:** did the 6-digit code appear in `--max-new 16`. **Continue if:** 3/3 at 8k/32k/128k, 2 runs each.
4. **`--basinkv-resident` sweep** 2048 → 3072 → 4096 at 128k: the quality/VRAM curve, and the documented fix for
   aggregation **[V]**. Costs 62/124/244 MiB — still 10× below dense.

**Do not use `llama-perplexity` for this.** Our Qwen4 figure is **2.2980 ± 0.35763** (single chunk, ±15.6 %) and the
32k KV-type study already recorded ±0.129 SE on one 4096-token chunk while the whole spread it was trying to resolve
was 0.02 **[M]** `bench\qwen4_longctx\REPORT.md` §4. At 8 chunks the SE is still ~5.5 %, so PPL can certify "nothing is
broken" and nothing finer. Use it as a sanity gate, never as a ranking tool. (See §5.2.)

**Budget:** E4 = one 2-run block at 4k (done in E1a) + one block at 32k for top-5 + one block for NIAH + one block for
the resident sweep.

---

### E5 — `--basinkv-qsa`, conditional

**Question:** is the model's own indexer worth **640 MiB of resident indexer at 128k** and the loss of CUDA graphs?
**Only run this if E4 shows `--basinkv` (quest) failing a quality check that matters.** Then:

```powershell
.\run-polysweep.ps1 -Tag poly128-basinqsa -Ctx 131072 -Variants basin,basinqsa -MaxNew 16 -TargetClean 2
```
**Metrics:** decode, prefill, VRAM peak, **and the top-5 agreement of E4.2 for both**, so the comparison is
quality-adjusted. **Continue if:** `basinqsa` gains ≥1 % top-5 agreement *and* costs ≤10 % decode; otherwise quest
wins on both VRAM and graphs and this whole branch closes.

---

### E6 — the lossless indexer halving (only if VRAM is still the binder at 128k)

**Question:** can we get 320 MiB at 128k for free?
**Patch, llama.cpp only, contained:** `llama-memory-hybrid-idx.cpp` sets `indexer_kpool_row = 2` (raw | pooled).
Store the raw key only and recompute the pooled key as the mean of the block's four raw keys inside
`build_qsa_sel` (`qwen4exp.cpp:813-945`). **Lossless** — the pooled key is defined as that mean, rotated to the
block's first member — at the cost of reading 4 raw keys per block instead of 1 pooled key: **80 → 320 MiB/token of
QSA scoring, +0.57 ms/token**, which Ceiling A can afford.
**Metric:** PPL unchanged (sanity), `tg128` unchanged, KV allocation line −50 %. **Continue if:** decode within 1 %.
**Why it is ranked last:** ① already frees 6× more, and this touches the one code path that is hardest to keep exact.

---

### E7 — the deliberate non-experiments

Run these **not at all**, and record why so nobody re-proposes them:
`--vram-pool` (no VMM) · `--kv-resident` as a solution (arithmetic: 6 tok/s) · `-nkvo` as a solution (same) ·
lowering `indexer.top_k` (reduces reads, not storage) · any eviction method (ceiling 1.5 %, and lossy) ·
any batch>1 method (`-np 1`).

---

## 5. Quality risk

### 5.1 Which methods are lossless — and the one that is subtler than it looks

| method | lossless? | why |
|---|---|---|
| `--basinkv` at `pos < basinkv_resident` | **yes, bit-exact** | slab fills linearly, kernels unmodified **[V]**; 7/7 and 32/32 token identity in the vendor's tests **[V]**; **E1a verifies it on our card** |
| `--kv-resident`, `-nkvo` | **yes, exact** | every cold row is streamed, nothing is dropped — just slow |
| `--cache-reuse`, prompt caching, `--pinned-session`, `--conversation-cache` | **yes, exact** | recompute-equivalent prefix reuse |
| chunked prefill (`--prompt-batch`, online softmax) | **yes, exact** | same arithmetic, different order |
| indexer halving (E6) | **yes, exact** | pooled key is *defined* as the mean of the raw keys |
| **`--basinkv` at `pos ≥ resident`** | **NO — and this is the subtlety** | it is not "keep 2,051 cells and drop the rest"; it keeps a **4-sink + 1,792-dynamically-chosen + 192-local** slab plus up to `cap × 16` cold blocks **[V]**. The loss is *which* ~2,176 cells are attended, not *how many*. |
| Quest / SparQ / InfLLM (approximate selection) | no | approximate top-k |
| H2O / SnapKV / TOVA / Scissorhands / StreamingLLM / PyramidKV / Ada-KV / DuoAttention | **no** | dropped cells are unrecoverable |
| `--basinkv-qsa` beyond the slab | no | same as `--basinkv`, better selection |
| `indexer.top_k` reduction | **no** | changes the trained budget |

**The interesting point is the second-to-last row.** BasinKV's default geometry is **2,048 + cap×16 = 2,176 cells**,
and the model's trained budget is **2,051 cells** (`top_k 2048` on blocks of 4, plus the tail) **[L]/[V]**. Those two
numbers are within 6 % of each other **by coincidence or by design**, and either way it means the sparse steady state
is not "throw away 99 % of the context" — the model already attends to ≤1.56 % of it. The residual error is
"a few percent of the right cells are the wrong cells". That is a much smaller object than H2O at a 12 % budget, and
it is why the vendor's NIAH is 100 % across 8K–256K while their own doc still warns about **uniform whole-document
aggregation** **[V]**.

### 5.2 How to measure the loss on this model, cheaply

Hierarchy, cheapest first — and the ordering matters because the obvious instrument is the wrong one:

1. **Bit-identity at ≤2,048 tokens** (`STRATA_FREEZE_EXPERTS=1`, compare `.ids`). 2 runs ≈ 2 min. Binary pass/fail;
   catches a broken kernel immediately. *This is the gate, not the metric.*
2. **Top-5 agreement at 32k and 128k** via `--top-probs 5`. Per position: dense argmax ∈ sparse top-5, and
   argmax == argmax. 2 runs per context. **This is the metric** — it resolves a 1 % effect that PPL cannot see, and
   it costs nothing beyond the runs E1 already pays for.
3. **Passkey/NIAH at 8k / 32k / 128k**, 2 runs each. Binary, and it is the vendor's own gate, so it is comparable to
   their published 8/8.
4. **`llama-perplexity`** — for the llama.cpp side only (`-nkvo`, `-ctk`), never for PolyStrata, and never for a
   sub-5 % effect: Qwen4's known value is **2.2980 ± 0.35763** **[M]**, i.e. a single 4095-token chunk has a ±15.6 %
   standard error, and the longctx study's ±0.129 on 2.91 was 13× the entire spread it was asked to rank
   **[M]** `bench\qwen4_longctx\REPORT.md` §4. **A 1 % KV-eviction effect is invisible to it.** Say so in any report
   that quotes a PPL for this decision.
5. **Aggregation stress** (the documented failure mode): one task that requires *every* token — e.g. "how many times
   does the word *harbour* appear" on the 110k prompt. Run at `--basinkv-resident` 2048 and 4096. Expect 2048 to
   degrade and 4096 to recover; if so, we know exactly which workloads must set the larger slab.

**The gemma-2b known-good PPL is not a usable control here** — different model, different tokenizer, different
corpus. It can validate the *instrument*, not the *model*.

---

## 6. What I could not verify, and what would settle it

| open question | why it matters | what settles it |
|---|---|---|
| **Does `--basinkv` run on gfx1010 at all?** | it is the whole shortlist | E1a (60 s) |
| **What is our real PCIe-to-pinned rate?** | every offload number in §1.3/§3.2 uses a borrowed constant | E2 (5 min) |
| **Does PolyStrata's plain decode apply the QSA mask?** | if not, 128k dense costs 33 % of the step, not 1.5 %, and the case for sparsity doubles | E0's report line + `docs/QSAROWS.md` says it does **[V]**; a `--dump-layers` checksum diff would prove it **[L]** (`poly-help.txt:197`) |
| **Is `v_dot4_i32_i8` available on gfx1010?** | changes the cost of the INT8 block scorer, not the ranking | a 10-line HIP probe; the owner's "no `v_dot`" premise may be about *fp16* dot2, not int8 dot4 — **flagging the conflict, not overriding it** |
| **128k prefill on this card** | the user-facing cost may dwarf every KV question (10.5 min at 208 tok/s) | E0 |
| **BasinKV on HIP for RDNA1** | the vendor's only physical-AMD run is gfx1201 (RDNA4) **[V]** | E1, and a note to the project if it fails |

---

## 7. References

**Our own artefacts** (all under `D:\Ai_Progs\Zluda\`)

* `bench\qwen4_longctx\REPORT.md` — §2.1 two caches / 25.00 KiB per token; §3 KV types; §4 PPL precision; §5 the
  575 MiB → +7 % exchange rate; §6 depth; §7.1 the 42k binding point.
* `bench\qwen4_engines\REPORT.md` — §2.1 the 10-KV-layer / 30-recurrent mechanism; §10.2 PolyStrata 4k/32k;
  §11.1 the flag inventory and the `--lookup 0` trap; §12.1–12.5 the MTP-2 result (51.01 / 51.46), the greedy
  baseline (37.6 ± 1.0 / 38.65) and §12.4 the frozen-expert identity method.
* `bench\qwen4_audit\REPORT.md` + `meta_shard1.txt` — the GGUF hyper-parameters, the 30/10 split, GQA 16/2,
  `indexer.top_k = 2048`, `compress_ratios = 4`.
* `bench\qwen4_engines\logs\poly-help.txt` — 241 lines, the authority on every PolyStrata flag.
* `bench\qwen4_engines\logs\kvprobe1.log` — the loader's own two-cache lines, f16 and q4_0.
* `bench\qwen4_engines\run-polysweep.ps1`, `lib.ps1`, `LOCK-RULES.md` — the harness and the lock protocol.
* `bench\qwen4_engines\makelongctx.py` — the non-repeating long prompt generator.
* `D:\Ai_Progs\polystrata\README-OURS.md` — build, provenance, `BUILD.json`.

**PolyStrata docs** (`raw.githubusercontent.com/simplexai-labs/PolyStrata/main/`)

* `docs/BASINKV.md` — geometry, hot-slab split, quest/sphere index, the 128k/256k tables, the 7.5 GiB-cap rows,
  the quality boundary, the HIP caveat.
* `docs/QSAROWS.md` — `qsa_block_scores` at 131k, 32,769 blocks, cap 2,051 cells, the engine's decode path.
* `docs/KV_PREFETCH.md` — `STRATA_KV_PREFETCH=1`, −5.3 % prefill at 32K / −4.1 % at 64K.
* `docs/OLDER_GPUS.md` — gfx1010 build recipe, RDNA1 dot4 note, wave32 HIP caveats.
* `docs/VRAM_ELASTIC.md` — why `--vram-pool`-style rebalancing is NVIDIA/VMM-gated.

**Papers** (ids verified this session via `export.arxiv.org/api`)

| arXiv | title | used for |
|---|---|---|
| 2309.17453 | Efficient Streaming Language Models with Attention Sinks | sinks + window; 22.2× |
| 2306.14048 | H₂O: Heavy-Hitter Oracle | heavy hitters; 29×/1.9× |
| 2404.14469 | SnapKV | observation-window selection; 3.6×/8.2×; 380K on A100 |
| 2305.17118 | Scissorhands | persistence of importance; 5×/20× |
| 2401.06104 | Transformers are Multi-State RNNs (TOVA) | bounded-state view; 1/8 cache, 4.8× |
| 2406.10774 | Quest | page min/max bounds; 2.23×/7.03× — **already in `--basinkv-index quest`** |
| **2312.04985** | SparQ Attention: Bandwidth-Efficient LLM Inference | 8× attention data-transfer saving (note: **not** 2408.16767) |
| 2402.04617 | InfLLM | training-free memory units; 1,024K |
| 2407.02490 | MInference 1.0 | prefill sparse patterns; 10× on A100 |
| 2406.02069 | PyramidKV | pyramidal budgets; 12 % cache |
| 2405.12532 | PyramidInfer | layer-wise; 2.2×, >54 % |
| 2407.11550 | Ada-KV | head-wise budgets; loss upper bound |
| 2410.10819 | DuoAttention | retrieval vs streaming heads; 2.55×/1.67× |
| 2403.19708 | CachedAttention | hierarchical KV for multi-turn; TTFT −87 % |
| 2406.19707 | InfiniGen | speculative prefetch for offload; 3.00× |
| 2303.06865 | FlexGen | GPU/CPU/disk placement; batch 144 |
| 2309.06180 | PagedAttention / vLLM | paging; 2–4× |
| 2403.02310 | Sarathi-Serve | chunked prefill; 2.6×/3.7×/5.6× |
| 2405.04434 | DeepSeek-V2 (MLA) | latent KV; −93.3 % |
| 2305.13245 | GQA | uptraining recipe; **already used** |
| 2405.12981 | CLA | cross-layer sharing; another 2× |
| 2406.09297 | MLKV | cross-layer; 6× vs MQA |
| 2405.05254 | YOCO | cache once; 1M context |

*Third-party mentions inside PolyStrata's acknowledgements, not fetched:* **BasinKV** (Zellige AI,
`github.com/zellige-ai/basinkv`) and **OasisKV** (arXiv:2608.08097) — the lookahead-prefetch idea `--basinkv`
implements **[V]**. Worth reading before E1 if the flag misbehaves.
