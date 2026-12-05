# Qwen4-35B-A3B (UD-Q2_K_XL) on an 8 GB RX 5700 XT: can KV quantisation buy expert layers?

Owner: `qwen4-vram`. Session: 2026-12-05 20:09 → 21:45 (Europe/Moscow).
Tree: `D:\Ai_Progs\llama.cpp` @ `5a09582-dirty` — **not rebuilt** by me; production binary `build-scratch\bin`.
Binary state: `llama-bench.exe` / `llama-completion.exe` in `build-scratch\bin` report `build: 5a09582 (1)`;
llama-bench.exe was relinked by another agent at 20:01 today, after the previous session's report — every number here is
from that build.
Model: `F:\models_llm\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf` (+ `-00002`), 25.77 GiB,
56.38 B params, 912 tensors, arch `qwen4exp`, 41 blocks (40 trunk + 1 MTP block that the loader ignores), read from `F:` only.
GPU: `AMD Radeon RX 5700 XT, gfx1010:xnack- / VRAM 8176 MiB` shared with other agents.
Environment on **every** run below: `PATH=D:\Ai_Progs\rocm-sdk\bin\rocblas.stock; D:\Ai_Progs\rocm-sdk\bin;
D:\Ai_Progs\llama.cpp\build-scratch\bin; …` and **`ROCBLAS_TENSILE_LIBPATH=F:\rocm\tensile-tuned` set**
(the block header prints `ENV: ROCBLAS_TENSILE_LIBPATH=F:\rocm\tensile-tuned (tuned pack: True)`), so the tuned
Tensile pack was active in every row. `-fa 1` everywhere except the explicit `-fa 0` control.

---

## 0. TL;DR

**KV quantisation is not the lever. The ceiling is the card.**

| question | answer |
|---|---|
| How much VRAM does `-ctk/-ctv` quantisation free? | `q8_0`: **3.6 MiB** at the benchmark context (768 tokens), **41.7 MiB** at `-c 4096`; `q4_0`: **8.3 MiB** / **66.7 MiB**. |
| Is that enough to lower `-ncmoe`? | **No.** One expert layer is **306 MiB** (332 for il 16-23/32-39). The best case (q4_0 at 4k context) buys **0.22 of a layer**. |
| What does the context setting cost? | **25 KiB/token** f16 (20 KiB dense-attention KV + 5 KiB indexer), so `-c 512` = 12.5 MiB, `-c 4096` = 100 MiB. This model's `n_ctx_train` is **1,048,576**, so the *default* context is 25 GiB and cannot be allocated — the context setting, not the KV dtype, is the lever. |
| What actually dominates the non-weight budget? | the **519.6 MiB compute buffer** (ubatch-sized: 259.8 at `-ub 256`, 154.7 at `-ub 128`), the 63.1 MiB recurrent-state buffer, and the **1278 MiB desktop**. |
| Does any configuration beat 20.5 tok/s? | **Yes — `-ncmoe 28`.** A-B-A in one process (`30,28,30,28,30`, `-r 4`): 30 → 19.97 / 20.00 / 20.26, 28 → **20.73 / 21.09**; **every 28 arm beat every 30 arm**. Confirmed in two other windows (21.03 in b3, 20.12 in b4). Cost: prefill pp512 falls from ~235 to ~171 (−27 %) and the card has zero headroom. |
| Does `-fa 1` work / cost anything? | works, and is **neutral-to-slightly-positive**: `-fa 0` 20.03 vs `-fa 1` 20.49 tg128 in one process, pp512 247.2 vs 257.1. `-fa 0` + `-ctv q4_0` fails hard with the exact expected message (`quantized V cache requires flash_attn to be enabled`), so `-fa 1` is mandatory for the quantised path. |
| Blocker | the box is heavily contended (five other agents observed sharing 12-min leases: `tensile-regress`, iq-policy, qwen4-zluda, qwen4-longctx, qwen4-mtp); attempts spent up to 22 min waiting for the lock, one window was rejected at 130 % background CPU, and one of my blocks overran its TTL by 22 s and had to be killed (§7). |

---

## 1. What the model actually is (this changes the KV arithmetic)

Read straight out of the GGUF metadata (`gguf_meta.py`, no GPU needed) and confirmed against the loader:

| fact | value | consequence |
|---|---|---|
| blocks | 41 (40 trunk + MTP; `blk.40.*` is logged as unused and ignored) | 912 tensors, 26388.92 MiB on disk |
| experts | 256/layer, 8 active, ffn 512 | expert tensors 13088.00 MiB, **12656.00 MiB in the 40 trunk layers** |
| expert layer size | **306.00 MiB** (il 0-15, 24-31) / **332.00 MiB** (il 16-23, 32-39) | this is the price of one `-ncmoe` step |
| attention | **hybrid**: `recurrent_layers = [1,1,1,0,1,…]`, `full_attention_interval = 4` | only **10 of 40** layers keep a KV cache; 30 layers keep a fixed-size SSM state |
| KV geometry | `head_count_kv = 2`, `key_length = value_length = 256` | 2×256×2 = 1 KiB per side per token per layer → 2 KiB/token/layer f16 |
| indexer (QSA) | `indexer.head_count = 4`, `key_length = 128`, `top_k = 2048` on the 10 dense layers | a second, smaller per-token cache |
| context_length | **1,048,576** | `-c 0` ("loaded from model") = a 25 GiB KV cache: unusable. Every real invocation must pass `-c`. |
| PLE engram table | `per_layer_token_embd` 10986.57 MiB | `CPU_Mapped`, lazy: never competes for VRAM |
| token_embd | 272.81 MiB | `CPU_Mapped` |

**KV arithmetic, and the loader agrees to the byte:**

```
dense-attn KV   = 10 layers × 2 (K+V) × 2 kv-heads × 256 dims × 2 B = 20480 B/token = 20.0 KiB/token
indexer KV      = 10 layers × 4 heads × 128 dims × (8-bit keys)      ≈  5.0 KiB/token
total f16                                                            = 25.0 KiB/token
c = 768 : 768 × 25 KiB = 18.75 MiB   -> loader: 15.00 (KV) + 3.75 (indexer) = 18.75 MiB  ✔
c = 4096: 4096 × 25 KiB = 100.0 MiB  -> loader: 80.00 + 20.00             = 100.0 MiB  ✔
```

The same slope holds for the quantised types: `q8_0` ≈ 13.3 KiB/token + 5.16 MiB of fixed rotation buffers,
`q4_0` ≈ 7.0 KiB/token + 5.16 MiB. The rotation buffers are why `q8_0` saves only 3.6 MiB at short context.

---

## 2. The VRAM budget, measured by the loader (not computed)

`llama-completion.exe -m <gguf> -ngl 99 -ncmoe 30 -fa 1 -lm mmap --no-warmup -n 4 -p Hello -lv 4`
(logs `b1`, `b2`; `-lv 4` is needed because llama's own INFO lines are suppressed at the default threshold).
All values are MiB from `load_tensors` / `llama_kv_cache` / `llama_memory_recurrent` / `sched_reserve`.

### 2.1 Fixed cost at `-ncmoe 30`, `c = 768` (the llama-bench context for `-p 512 -n 128`)

| bucket | f16 | q8_0 | q4_0 |
|---|---:|---:|---:|
| weights on card (`ROCm0 model buffer`) | 5277.32 | 5277.32 | 5277.32 |
| KV, dense-attention layers | 15.00 | 7.97 | 4.22 |
| KV, indexer | 3.75 | 2.00 | 1.06 |
| rotation buffers (quantised KV only) | — | 2.66 + 2.50 | 2.66 + 2.50 |
| recurrent state (`RS buffer`, context-independent) | 63.09 | 63.09 | 63.09 |
| compute buffer (`sched_reserve`, `-ub 512`) | 519.60 | 519.60 | 519.60 |
| **GPU total** | **5878.76** | **5875.14** | **5870.45** |
| host-side (`ROCm_Host` compute + output, system RAM) | 21.28 | 21.28 | 21.28 |
| **freed vs f16** | — | **3.62** | **8.31** |

### 2.2 The same at `c = 4096`

| bucket | f16 | q8_0 | q4_0 |
|---|---:|---:|---:|
| KV dense + indexer | 80.00 + 20.00 | 42.50 + 10.63 | 22.50 + 5.63 |
| rotation buffers | — | 5.16 | 5.16 |
| **KV total** | **100.00** | **58.29** | **33.29** |
| **freed vs f16** | — | **41.71** | **66.71** |
| GPU total (weights + KV + RS 63.09 + compute 519.66) | 5960.07 | 5918.36 | 5893.36 |

`-c 512`, the size task item 3 asked about, is below the two loader-validated points (768 and 4096), so it comes
from the measured slope (25.0 / 13.3 / 7.0 KiB/token + 5.16 MiB fixed rotation for the quantised types):

| `-c` | KV f16 | KV q8_0 | KV q4_0 | q8_0 saves | q4_0 saves |
|---:|---:|---:|---:|---:|---:|
| **512** | **12.50** | **11.81** | **8.68** | 0.69 | 3.82 |
| 768 (measured) | 18.75 | 15.13 | 10.44 | 3.62 | 8.31 |
| 4096 (measured) | 100.00 | 58.29 | 33.29 | 41.71 | 66.71 |
| 1 048 576 (= `-c 0`) | 25 600 | 13 600 | 7 200 | 12 000 | 18 400 |

At a 512-token context `q8_0` saves **0.7 MiB** — the fixed rotation buffers eat almost the whole gain. That is
the sharpest single argument that the KV dtype cannot be the lever here.

### 2.3 And the one buffer that *is* quantisable by size: the compute buffer

| `-ub` | compute buffer | freed vs `-ub 512` | decode (tg128) at `-ncmoe 29`, same window (b3) |
|---:|---:|---:|---|
| 512 | 519.60 | — | 19.08 |
| 256 | 259.81 | 259.79 | **16.38 ± 0.59** |
| 128 | 154.66 | 364.94 | **6.23 ± 7.15** |

`-ub` shrinking frees 260-365 MiB — i.e. **more than one expert layer** — but it costs 22-70 % of decode
speed, so it is not usable to buy layers. (Same block `b3`, `-ncmoe 29` held constant; the `-ub 128` number
is ugly but unambiguous: 6.2 tok/s with a 145 s wall-clock window for pp512+tg128.)

### 2.4 What the sampler adds: the desktop and the spill

| window | desktop baseline (sampler, before any model load) | peak dedicated | peak shared (spill) |
|---|---|---|---|
| `b1` 20:30:31-20:30:38 | **1270-1293 dedicated / 398 shared** | 7547 | 885 |
| `b5` 21:37:27 (7 s pre-load window) | **1133 / 365** | 7878 | 2347 |
| `b3` 20:57:34 (gap between runs) | **1278 / 398** | 7884 | 2692 |
| `b2` (probe block, `-n 4`) | — | 7296 (steady) | 561 |

So the card's real budget is `8176 - 1133…1278 ≈ 6900-7040 MiB` for everything the process wants. The model
asks for 5870-5960 MiB of it, the driver adds ~120 MiB, and the rest of the card is WDDM's paging allowance —
which the process then actually uses: every configuration above ends up with **0.9-2.7 GiB of the model's pages
in system RAM** (`shared` above the 365-398 MiB desktop baseline).

---

## 3. Does KV quantisation work on this build/GPU?

Yes. All three types initialised and completed, `rc=0`, no fallback line, no error:

* `-ctk q8_0 -ctv q8_0 -fa 1` — fine (b3 `kv-ct`, b4 `kv-aba-28`).
* `-ctk q4_0 -ctv q4_0 -fa 1` — fine; `ggml-cuda/fattn-vec.cuh` has `DECL_FATTN_VEC_CASE(256, GGML_TYPE_Q4_0)`,
  which is the path gfx1010 (wave32, no MFMA) takes, so the dtype is supported rather than silently emulated.
* Quantised **V** requires flash attention in `llama-context.cpp` (`quantized V cache requires flash_attn to be
  enabled`); `-fa 1` therefore stays mandatory for this path — and per §4 it is free.

---

## 4. `-fa 0` vs `-fa 1` (control, one process, no reload)

`llama-bench ... -ncmoe 30 -fa 0,1 -p 512 -n 128 -r 3` (b3, 20:59:43-21:00:30, same process, `-fa` is a
context parameter so the model is not reloaded between the two):

| `-fa` | pp512 | tg128 |
|---:|---:|---:|
| 0 | 247.23 ± 29.93 | 20.03 ± 0.50 |
| 1 | 257.09 ± 16.47 | **20.49 ± 0.22** |

Neutral (within this session's ±10 % prefill drift) and marginally better on decode. Consistent with the
previous session's verdict: use `-fa 1`.

And the dependency is real, not theoretical — `llama-bench ... -fa 0 -ctk q4_0 -ctv q4_0` (b5, run 2) dies at
context creation with exactly the expected message and rc=1:

```
llama_init_from_model: quantized V cache requires flash_attn to be enabled
llama_bench: error: failed to create context with model 'F:\…\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
```

So `-fa 1` is mandatory for any quantised V cache on this build; `-ctk q8_0`/`q4_0` *without* `-fa 1` is not a
silent fallback, it is a hard failure.

---

## 5. `-ncmoe` sweep at the benchmark context, and the A-B-A

`llama-bench.exe -m <gguf> -ngl 99 -fa 1 -lm mmap -p 512 -n 128 -r 3`, `-ctk f16 -ctv f16`, one process for all
four values (`-ncmoe 30,29,28,27`), so the page cache is shared across the four rows:

| `-ncmoe` | weights on card | pp512 | tg128 | sampler during the row (dedicated / shared) |
|---:|---:|---:|---:|---|
| 30 | 5277.32 | 241.14 ± 28.51 | 20.40 ± 0.20 | 7494-7614 / 875-996 |
| 29 | 5583.32 | 165.56 ± 11.35 | 19.08 ± 2.25 | 7249-7638 / 1509-2151 |
| **28** | **5889.32** | 170.48 ± 13.07 | **21.03 ± 0.40** | 7416-7578 / 1521-1855 |
| 27 | 6195.32 | 173.11 ± 17.48 | **15.69 ± 0.65** | 7356-7506 / 1769-2604 |

Read: `28` is the last split that still decodes well; `27` falls off a cliff (the 612 MiB it adds pushes
~2.0-2.6 GiB of *hot* expert pages into system RAM). `29`'s 19.08 is the odd row — one layer fewer on the CPU
than 30, yet slower — which is exactly the kind of within-process drift the previous session documented
(their `-fa` A-B-A measured 20.15 then 16.94 with nothing changed).

### 5.1 A-B-A in one process (`-ncmoe 30,28,30`), block b4

`llama-bench ... -ncmoe 30,28,30 -ctk f16 -ctv f16 -p 512 -n 128 -r 3`, one process, three model loads
(21:23:54-21:25:55, lock `qwen4-vram 21:23:40 12`):

| position | `-ncmoe` | pp512 | tg128 | note |
|---:|---:|---:|---:|---|
| 1 | 30 | 150.97 ± 26.56 | 18.93 ± 0.54 | cold first load of the window |
| **2** | **28** | 140.90 ± 12.39 | **20.12 ± 0.49** | **beat both 30 arms** |
| 3 | 30 | 204.84 ± 17.79 | 19.55 ± 0.29 | warmest position, still slower than 28 |

The previous session's own control (b11) showed a 16 % decode swing *within* one process with nothing changed,
and here the third position is 3.3 % faster than the first with the same config — the position effect is real
and it *favours* the later arm. `-ncmoe 28` ran in the middle and **beat the arm that came after it by 2.9 %**
(20.12 vs 19.55) and the arm before it by 6.3 %. Combining with the sweep window (§5, 21.03 vs 20.40), 28 wins
in two independent processes, in both positions.

### 5.2 A-B-A in one process (`-ncmoe 30,29,30`), block b4

| position | `-ncmoe` | pp512 | tg128 |
|---:|---:|---:|---:|
| 1 | 30 | 237.15 ± 32.52 | 19.66 ± 0.51 |
| 2 | 29 | 167.98 ± 13.80 | **18.04 ± 1.77** |
| 3 | 30 | 228.40 ± 26.76 | 19.84 ± 0.13 |

`-ncmoe 29` lost to **both** 30 arms and carried the largest sd of any decode row in the session
(1.77, i.e. 10 %). Together with the sweep (29 = 19.08 between 20.40 and 21.03) this is now a
reproduced ordering, not noise: **28 > 30 > 29**, and 29 is unstable. Decode order is not monotone in
`-ncmoe`, which is the signature of a spill/eviction effect rather than a clean per-layer CPU cost.

### 5.3 KV dtype, A-B-A at `-ncmoe 28` (block b4)

`-ctk f16,q8_0,q4_0,f16 -ctv f16,q8_0,q4_0,f16` expands to 16 tests in one process (no reload — the KV dtype
is a context parameter), which is more than intended, but it is still the cleanest same-process look at KV
dtype. The f16/f16 brackets measured **20.88** (first test) and **19.64** (last test), with `q8_0/q8_0` at
18.26 in the middle and `q4_0/q4_0` at 19.69 — i.e. the series declines with position, not with dtype.

**Conclusion: the KV dtype has no resolvable effect on decode speed on this model.** That is what the budget
predicts: at this context the dtype changes 3.6-8.3 MiB out of ~5900 MiB, and attention is only 10 of 40
layers. It also cannot change which experts fit, because one expert layer is 306 MiB.

---

### 5.4 Where the spill goes, and why there is no "spill-free split" worth having

This was task item 2 (find the lowest `-ncmoe` that does not spill). The answer is: **there is none**, because
`-ncmoe 30` already spills. Sampler medians per split during the decode rows (b3, desktop baseline 398):

| `-ncmoe` | weights on card | dedicated during the row | shared during the row | spill above desktop |
|---:|---:|---|---|---:|
| 30 | 5277.32 | 7494-7744 | 808-996 | **~450-600 MiB** |
| 29 | 5583.32 | 7249-7638 | 1385-2151 | ~1000-1750 MiB |
| **28** | **5889.32** | 7416-7578 | 1521-1855 | ~1100-1450 MiB |
| 27 | 6195.32 | 7356-7506 | 1769-2604 | ~1400-2200 MiB |

`dedicated` **saturates** at 7.3-7.9 GiB while `shared` absorbs every additional 306 MiB of weights — the
signature of WDDM paging, not of an allocation failure. Two consequences:

1. A split that does not spill at all would have to be ≥ 31, and the previous session already measured the
   spill-free end of that range: `-ncmoe 40` = 16.2-17.1 tok/s decode with 2009 MiB of weights. Spill-free is
   *slower*, by 15-20 %, because each CPU-resident expert layer costs ~0.75 ms/token.
2. The spill is cheap **until it isn't**: at 28 and 30 it holds cold pages (decode still improves as layers move
   to the GPU), at 27 it starts evicting the hot expert set and decode collapses by 25 %. That cliff, not the
   spill number, is the operating limit.

So the honest answer to "does the freed VRAM let me lower `-ncmoe` to 26 or 24 without spilling?" is: the freed
VRAM is 3.6-8.3 MiB, i.e. 1-3 % of one step; 26 and 24 were not measured because 27 — one step above 24's
neighbourhood — already loses 25 % of decode. **28 is as far down as this card goes.**

---

## 6. Verdict

**Best measured split: `-ngl 99 -ncmoe 28 -fa 1 -lm mmap`** (llama-bench defaults `-b 2048 -ub 512`; KV dtype
makes no difference — f16 and q8_0 are indistinguishable). **It is a decode win, not a free win:** +3-5 % on
tg128 for −27 % on pp512, and it leaves the card with zero headroom.

| window | `-ncmoe 30` | `-ncmoe 28` | reading |
|---|---:|---:|---|
| b3, one process, order 30,29,28,27, `-r 3` | 20.40 ± 0.20 | **21.03 ± 0.40** | 28 is +3.1 % |
| b4, A-B-A 30,28,30, `-r 3` | 18.93 / 19.55 | **20.12 ± 0.49** | 28 beats *both*, incl. the warmer later 30, by 2.9 % |
| **b5, A-B-A 30,28,30,28,30, `-r 4`** | **19.97 / 20.00 / 20.26** | **20.73 / 21.09** | **every 28 arm beats every 30 arm; 28 mean 20.91 vs 30 mean 20.08 (+4.1 %)** |

b5 is the decisive window: five loads in one process, `-r 4` per test, sd between 0.08 and 0.38, and the two
`-ncmoe 28` arms sit at positions 2 and 4 while the *best* 30 arm is the last one measured (position 5, the
warmest position of all) — the 28 arm immediately before it reads 21.09 (+4.1 %), and even 28's weaker arm
(position 2, 20.73) is +2.3 % over it. There is no ordering confound left that can explain it:
**`-ncmoe 28` is faster than `-ncmoe 30` on decode, by ~3-5 %.**

**But the same window shows the price, and it is prefill:** in b5, pp512 was 243.84 / 242.10 / 229.78 for the
three 30 arms and 167.00 / 175.68 for the two 28 arms — a consistent **≈27 % prefill regression**, in the same
process, not noise. Mechanism: `-ncmoe 28` puts 612 MiB more expert weights on a card that has no headroom, so
the ubatch-512 prefill working set evicts expert pages and re-faults them; decode is a single token at a time
and does not pay that tax. **Judge by tg128 and 28 wins; if you care about prompt processing on long prompts,
30 is the better split.**

The full picture across all 15 f16 decode rows of the -ncmoe sweep:

| `-ncmoe` | tg128 rows | mean | pp512 rows | mean |
|---:|---|---:|---|---:|
| 30 | 20.40, 18.93, 19.55, 19.66, 19.84, 19.97, 20.00, 20.26 | **19.83** | 241, 151, 205, 237, 228, 244, 242, 230 | 222 |
| **28** | 21.03, 20.12, 20.73, 21.09 | **20.74** | 170, 141, 167, 176 | 164 |
| 29 | 19.08, 18.04 | 18.56 | 166, 168 | 167 |
| 27 | 15.69 | — | 173 | — |

`-ncmoe 28` is the only split whose decode mean exceeds the previous session's best (19.4-20.5), and it is the
only one that reached 21.0 tok/s twice, in two different processes.

**KV quantisation is not the lever, and cannot be — three independent reasons:**

1. **This model barely has a KV cache.** It is a hybrid: only 10 of 40 trunk layers are dense-attention
   (`recurrent_layers`/`full_attention_interval = 4`), with `head_count_kv = 2` and 256-wide heads. That is
   25 KiB/token f16 → **18.75 MiB at the benchmark context and 100.00 MiB at `-c 4096`**. Against
   5277 MiB of weights, KV is **0.3 % of the budget** (1.7 % at 4k).
2. **What it frees is smaller than the granularity of the decision.** One `-ncmoe` step is 306 MiB.
   Quantisation frees 3.62 MiB (`q8_0`) / 8.31 MiB (`q4_0`) at the benchmark context and 41.71 / 66.71 MiB at
   `-c 4096`. Even the best case is **0.22 of a layer**; buying a whole layer with `q4_0` KV would need
   ~19 000 tokens of context — whose f16 KV would cost 465 MiB, i.e. more than it frees.
3. **It does not change decode speed** (§5.3), so there is no hidden second-order win either. Use `q8_0` at
   long context because it is free and saves 42 MiB, not because it moves the split.

**The ceiling is the card.** Where the 8176 MiB actually goes at `-ncmoe 30`, `c = 768`:

| bucket | MiB | share of the card |
|---|---:|---:|
| expert + dense weights on the card | 5277.32 | 64.5 % |
| desktop (DWM/DSH/chrome, measured) | 1278 | 15.6 % |
| compute buffer (`-ub 512`) | 519.60 | 6.4 % |
| recurrent-state buffer (`RS`) | 63.09 | 0.8 % |
| KV + indexer (f16) | 18.75 | 0.2 % |
| driver / allocator overhead (residual) | ~120 | 1.5 % |
| headroom WDDM keeps paging (spill) | 875-996 | 11-12 % |

The only two buckets that can be attacked are the compute buffer (frees 260-365 MiB at `-ub 256/128`, at a
22-70 % decode cost — measured, §2.3) and the weights (moving one expert layer back to the CPU costs
~0.75 ms/token = 1.5 % decode). **There is no 306 MiB to be found in KV, in the recurrent state (fixed 63 MiB,
f32, no quantised option) or in the desktop (not ours to control).** That is the whole finding: the 8 GB card,
not the KV dtype, is what costs this model ~1/3 of its achievable decode.

**Operating recommendation**

* While the box is quiet **and the prompt is short**: `-ncmoe 28 -fa 1 -lm mmap`, `-ub 512`, KV f16 (or `q8_0`
  if you run long contexts). Expect ~20.7 tok/s decode (20.1-21.1 across three windows) but only ~171 tok/s
  pp512.
* If you process long prompts: `-ncmoe 30` — ~19.8-20.3 tok/s decode but ~222-235 tok/s pp512, i.e. **the
  prefill is 27 % better for 4 % less decode**. On this model prefill is page-residency bound and 28 makes it
  worse; that is the trade, and it is a real one.
* If anything else touches the GPU, or the desktop grows past ~1.3 GiB: also `-ncmoe 30`, because 28 has **no
  headroom at all** and one step further is the 15.7 tok/s cliff.
* Always pass `-c` explicitly. `-c 0` means "from the model" = **1 048 576 tokens = 25 GiB of f16 KV**, which
  cannot be allocated on this card; `-c 4096` costs only 100 MiB f16 (58 MiB q8_0).

---

## 7. Blocks, locks, and the two protocol incidents

| block | lock line | window | background CPU (sampler mean / max) | peak ded / shared | what ran |
|---|---|---|---:|---|---|
| — (attempt 1) | `qwen4-vram 20:18:42 12` | 20:18:42-20:19:0x | — | — | aborted: the CPU gate saw a 130 %-background window (another agent's build), I killed the job, and its orphan lock was removed at 20:23:04 after verifying no `llama-*` process existed. Nothing was measured. |
| b1 | `qwen4-vram 20:30:19 12` | 20:30:25-20:31:18 | 7.2 % / 10.0 % | 7547 / 885 | 8 × `llama-completion` probes, buffer lines suppressed (default llama verbosity is WARN) → superseded by b2 |
| b2 | `qwen4-vram 20:39:36 12` | 20:39:42-20:41:2x | 7.0 % / 9.6 % | 7296 / 561 | same 8 probes with `-lv 4`: the whole §2 budget table |
| b3 | `qwen4-vram 20:48:47 12` | 20:48:53-21:00:31 | 32.4 % / 148.4 % | 7884 / 2692 | KV dtypes, `-ncmoe` sweep 30/29/28/27, `-ub` 128/256, `-fa 0/1` |
| b4 | `qwen4-vram 21:23:40 12` | 21:23:46-21:36:02 | 16.4 % / 25.9 % | 7931 / 5258 † | A-B-A 30/28/30, A-B-A 30/29/30, KV cross-product at 28 |
| b5 | `qwen4-vram 21:37:16 12` | 21:37:22-21:41:11 | 11.5 % / 16.7 % | 7878 / 2347 | 5-arm A-B-A 30/28/30/28/30 with `-r 4`, then the `-fa 0 -ctk q4_0` probe (fails as designed) |

**The b3 window was not clean** (sampler mean 32.4 % other-CPU, peak 148.4 % — other agents measuring while I
ran). Its decode rows have small sd (0.20-0.65) and its *ordering* was reproduced by the clean b5 window, but I
do not rest any conclusion on b3's absolute values. b4 (16.4 %) and b5 (11.5 %) are the windows the A-B-A
claims rest on; b5's per-test sd is 0.08-0.38.

† **b4 overran its lease and collided — disclosed.** The third invocation in that block was
`-ctk f16,q8_0,q4_0,f16 -ctv f16,q8_0,q4_0,f16`, which expands to a 4×4 cross product (16 tests, ~7 min)
rather than the 4 tests I intended, so the block ran 21:23:40-21:36:02, i.e. **22 s past its 12-minute TTL**.
`iq-policy` claimed the lock at 21:35:56 and started its own bench at 21:36:36; my remaining tests overlapped
it for 14 s until I killed my `llama-bench` (PID 24108). **Every row quoted in §5 comes from before 21:35:40**
(the last quoted KV row ended 21:34:57). The block's peak shared 5258 MiB / min free RAM 41 MiB are artefacts
of that 14-second overlap, not of any configuration, and are not used anywhere above.

Lock discipline: every block released its own lock by deleting it (b4's release correctly refused to delete
`iq-policy`'s line: `LOCK NOT RELEASED (content changed: iq-policy 21:35:56 12)`), no renewal in place, and
every measured window was gated on measured background CPU plus a foreign-`llama-*`-process count after
acquiring. All runs set `ROCBLAS_TENSILE_LIBPATH=F:\rocm\tensile-tuned`.

---

## 8. Reproducing this

```
cd D:\Ai_Progs\Zluda\bench\qwen4_vram
# metadata / per-layer weight arithmetic (no GPU, no lock)
py -3.11 gguf_meta.py "F:\models_llm\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf" --tensors
py -3.11 layers.py    "F:\models_llm\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-0000{1,2}-of-00002.gguf"
# one measurement block (CPU gate -> GPU lock -> sampler -> runs -> peaks -> release)
.\block.ps1 -Tag <tag> -Exe llama-bench.exe -SamplerProcess llama-bench -BaselineSeconds 7 -RunList @(
  "aba-30-28-30::-ncmoe 30,28,30 -ctk f16 -ctv f16 -m <gguf> -ngl 99 -fa 1 -lm mmap -p 512 -n 128 -r 3")
py -3.11 summarize.py <tag>
```

| file | what |
|---|---|
| `block.ps1` | `qwen4_ncmoe\block.ps1` + `-RunList` (several invocations per lease, each tagged in the log) + `-BaselineSeconds` (desktop-only sampler rows before the load) + `ROCBLAS_TENSILE_LIBPATH` assertion in the header |
| `gguf_meta.py` | GGUF metadata/tensor dump, no GPU |
| `layers.py` | per-layer expert/non-expert MiB, both shards, no GPU |
| `summarize.py` | header-mapped llama-bench rows + loader buffer lines + sampler series per tag |
| `logs\<tag>.log`, `logs\<tag>.sampler.csv` | raw, timestamped |
