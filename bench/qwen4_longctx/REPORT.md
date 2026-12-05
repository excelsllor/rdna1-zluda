# Qwen4-35B-A3B (UD-Q2_K_XL) on RX 5700 XT 8 GB: where the KV cache becomes the binding constraint

Owner: `qwen4-longctx`. Session: 2026-12-05 21:08 → 22:47 (Europe/Moscow).
Tree: `D:\Ai_Progs\llama.cpp` @ `5a09582-dirty` — **not rebuilt**; production binary `build-scratch\bin`.
Model: `F:\models_llm\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf` (25.77 GiB, 2 shards,
56.38 B params, arch `qwen4exp`, 40 trunk layers + 1 skipped MTP), read from `F:` only; nothing written to `D:`.
GPU: `AMD Radeon RX 5700 XT, gfx1010:xnack- (0x1010), VMM: no, Wave Size: 32, VRAM: 8176 MiB`, TdrDelay = 2 s (default).
Toolchain per block: `PATH` = `D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;…\rocm-sdk\bin;…\llama.cpp\build-scratch\bin;…`
and **`ROCBLAS_TENSILE_LIBPATH=F:\rocm\tensile-tuned` for every run in this report** (asserted in each block header).
Base config throughout: `-ngl 99 -ncmoe 30 -fa 1 -lm mmap` (the best short-context split from `bench\qwen4_ncmoe`).

---

## 0. TL;DR

| question | measured answer |
|---|---|
| Largest context that **fits**? | **65,536 loads and runs** (loader: 13 MiB free, 2,315 MiB spill) — but the largest that still leaves headroom is **32,768** (800 MiB KV, 1.4-1.5 GiB spill, 266-322 MiB of the card left). 1M is impossible: the default context alone would be 25 GiB. |
| When does KV become the **binding** constraint? | **≈42,000 tokens.** After desktop (1,256, measured by my own sampler between runs), weights (5,277), compute (520) and recurrent state (63) MiB, 1,060 MiB of the 8,176 MiB card is left; at 25.00 KiB/token that is 42k tokens. At 32k the KV is 75 % of that allowance, at 64k it is 151 %. |
| What does KV actually cost per token? | **25.00 KiB, not 20** — the loader creates **two** caches: dense attention (20 KiB/token) and the QSA lightning **indexer K cache** (5 KiB/token). `-c 32768` = 640 + 160 = **800 MiB**; `-c 65536` = 1,600 MiB. `-ctk/-ctv` quantise **both**. |
| Does quantising KV free expert layers? | **In VRAM yes, in time no.** At 32k: q8_0 frees **375 MiB**, q4_0 **575 MiB** (1.2-1.8 expert layers of 306-332 MiB) and the WDDM spill falls 520-650 MiB almost 1:1. But spending it on `-ncmoe 28` is a wash (19.57 vs f16/`-ncmoe 28` 19.51, and only +4.5 % over f16/`-ncmoe 30`). |
| Best triple | **`-c 32768 -ctk q4_0 -ctv q4_0 -ncmoe 30` → 19.8-20.2 tok/s** (f16 same split: 18.7). q4_0 at unchanged split is **+7 % decode, −520 MiB spill, +20 % prefill** and quality-free. |
| Does the built-in rotation make low-bit KV viable? | **It is free and it does not hurt; this study cannot prove it is load-bearing.** q4_0 PPL 2.9069 with rotation vs 2.9231 without (+0.6 %), decode 20.3/20.0 vs 20.0 — but one chunk's ±0.129 PPL cannot certify a 0.6 % effect. The loader confirms the mechanism: `n_rot_k=256, n_rot_v=64`, 5.16 MiB rotation buffer, absent at f16, gone with `LLAMA_ATTN_ROT_DISABLE=1`. |
| Does depth cost speed? | **Not decode, at least to 8k**: `tg128 @ d8192` = **20.47 ± 0.48** (f16) / 20.08 ± 0.16 (q4_0) vs 19.81 at depth 0. **Prefill, yes**: the same fill runs ~205 tok/s at 8k and <82 tok/s at 32k (the 32k fill was killed at 400 s, no TDR). |
| Blocker | `llama-bench` has **no `-c`** (`n_ctx = n_prompt+n_gen+n_depth`), so context must be swept with `llama-completion` (which needs `-no-cnv -lv 4` to be usable) or with `-d N`; and the card was heavily contended (three of four measurement blocks waited 7-15 min for the lock, and one release was re-taken within 1 s). |


---

## 1. The instrument problem: `llama-bench` cannot sweep context

`llama-bench.cpp:1311` sets `cparams.n_ctx = n_prompt + n_gen + n_depth`; there is **no `-c` option**
(`llama-bench.exe --help` lists none, and the parser rejects unknown flags). So the context sweep cannot be
done with llama-bench. Three instruments were used, and the report keeps them apart:

| instrument | what it is trusted for | caveat |
|---|---|---|
| `llama-completion.exe -c N` | the **loader's own** KV geometry, VRAM/spill peak, loadability at context N | a single cold process; its decode rate is **not** comparable to llama-bench (§2.2) |
| `llama-bench.exe -d N` | decode **with N tokens actually resident** (n_ctx = N+128), reps + CI | one untimed N-token depth fill per run (~2-3 min at 32k) |
| `llama-bench.exe -p 0 -n 128` | the calibrated short-context decode reference | n_ctx = 128, i.e. 3 MiB of KV |

One more instrument detail that cost a block: `llama-completion` **defaults to conversation mode**, so
`-p hello -n 64` prints the chat template, generates 39-63 tokens and stops at `EOF by user`; and this build
**suppresses llama's INFO lines** (including the `llama_kv_cache: size = …` line) at the default verbosity, so
`-lv 4` is required. Block b1 ran into both; blocks b2+ use `-no-cnv -f prompt.txt -n 192 -lv 4`.

---

## 2. The context sweep (f16 KV, `-ncmoe 30`, `-fa 1`)

### 2.1 The loader's numbers are the ground truth, and they are two caches, not one

`llama-completion.exe … -c N -n 64 -lv 4`, block **b1** (lock `qwen4-longctx 21:20:59 12`, window
21:21:05-21:22:06, background CPU 5-6 %, 0 builders, tuned Tensile active). Every line below is copied from the
loader, not derived:

| `-c` | dense-attention KV (`llama_kv_cache: size =`) | indexer KV (second `llama_kv_cache:`) | total KV | KiB/token (total ÷ `-c`) | weights on card | `n_ctx` as created |
|---:|---|---|---:|---:|---:|---:|
| 2048 | 40.00 MiB (K f16 20.00 + V f16 20.00, 10 layers) | 10.00 MiB (K f16 10.00 + V 0.00) | **50.00 MiB** | 25.00 KiB | 5277.32 MiB | 2048 |
| 8192 | 160.00 MiB (80.00 + 80.00) | 40.00 MiB | **200.00 MiB** | 25.00 KiB | 5277.32 | 8192 |
| 16384 | 320.00 MiB (160.00 + 160.00) | 80.00 MiB | **400.00 MiB** | 25.00 KiB | 5277.32 | 16384 |
| 32768 | 640.00 MiB (320.00 + 320.00) | 160.00 MiB | **800.00 MiB** | 25.00 KiB | 5277.32 | 32768 |
| 65536 | 1280.00 MiB (640.00 + 640.00) | 320.00 MiB | **1600.00 MiB** | 25.00 KiB | 5277.32 | 65536 |

Consequences that the arithmetic in the task brief did not have:

* The dense KV is **20 KiB/token** (10 layers × 2 heads × 256 dims × 2 B for K and V) — as predicted.
* There is a **second cache**: the QSA lightning indexer keeps its own K cache, `10 layers × 4 heads × 128
  dims × 2 B = 5 KiB/token`. It is created per context, scales identically, and it is **half of nothing at
  short context but 320 MiB at 64k** — it is part of the same budget and it is quantised by `-ctk` too.
* Total is **25 KiB/token**, so `-c 32768` costs the card 800 MiB and `-c 65536` costs 1600 MiB. The
  task's "~20 KiB/token → 640 MiB at 32k" is right for the dense cache and 25 % low for the real cost.
* **No silent context clamping**: `n_ctx` was created exactly as requested at every size, including 65536.

### 2.2 VRAM and loadability, same block

Sampler: 3 s, `dedicated_MiB` = GPU Adapter Memory Dedicated (includes the desktop), `shared_MiB` = WDDM spill
into system RAM. Desktop baseline: **1,208-1,256 MiB dedicated / 371-403 MiB shared** (first sampler row of
blocks b5/b6b, before any load in that block), consistent with `bench\qwen4_vram`'s 1,278-1,293 at 20:30.
Per-run peaks are under-sampled because each run lasted 9-13 s (~3 samples); the block-level peak is the
reliable number. The b1 decode column is from chat-mode runs that stopped at 37-63 tokens (see §1) and is
only comparable within itself.

| `-c` | loads? | wall (load+build+gen) | peak dedicated | peak WDDM shared (spill) | min free system RAM | decode in this process |
|---:|---|---:|---:|---:|---:|---|
| 2048 | yes | 12.8 s | 7,427 | 562 | 15.1 GiB | 8.41 tok/s (39 tok) |
| 8192 | yes | 9.8 s | 7,789 | 884 | 13.6 GiB | 14.85 (47 tok) |
| 16384 | yes | 8.7 s | 6,674 † | 427 † | 19.0 GiB | 15.51 (37 tok) |
| 32768 | yes | 11.5 s | 7,752 | **1,530** | 12.9 GiB | 14.16 (63 tok) |
| 65536 | yes | 9.3 s | 7,789 | **2,315** | 11.5 GiB | 16.68 (38 tok) |

† under-sampled: one 3 s row inside a 9 s run. The block peak was 7,789 dedicated / 2,315 shared.

**Every context up to 65,536 loads.** Nothing OOMs, nothing is refused, and the card does not reset — but
the excess is not free: the extra 800 MiB of KV at 32k and 1600 MiB at 64k appear almost one-for-one as WDDM
spill (562 → 1,530 → 2,315 MiB), because the card's usable budget is already consumed by
`5277 (weights) + 63 (recurrent state) + 520 (compute) + ~1,250 (desktop) ≈ 7,110 MiB` of 8,176.

## 3. KV quantisation at `-c 32768`, with and without the built-in rotation

Block **b2** (lock `qwen4-longctx 21:49:02 12`, window 21:49:08-21:53:16, background CPU 4.5-5.6 %, 0
builders, tuned Tensile active; 11 runs in one lease). Every run: `-ngl 99 -ncmoe 30 -fa 1 -lm mmap
-c 32768 -no-cnv -f prompt.txt -n 192 -lv 4`. Rotation state is what the loader printed
(`n_rot_k`/`n_rot_v`, and `attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)` for the off half).

| KV type | dense KV | indexer KV | total KV | KiB/token | freed vs f16 | decode tok/s rot ON | decode tok/s rot OFF | rotation the loader created |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| f16 | 640.00 | 160.00 | **800.00** | 25.00 | — | **19.26** (a) / **19.11** (b) | 17.20 (a) / 18.90 (b) | none: `n_rot_k=0, n_rot_v=0` (rotation is only built for quantised types) |
| q8_0 | 340.00 | 85.00 | **425.00** | 13.28 | **375.00** | 20.10 | 18.95 | `n_rot_k=256, n_rot_v=64`, rot buffer 5.16 MiB |
| q5_1 | 240.00 | 60.00 | **300.00** | 9.38 | **500.00** | 17.98 | 16.57 | `n_rot_k=256, n_rot_v=64` |
| q4_0 | 180.00 | 45.00 | **225.00** | 7.03 | **575.00** | **20.26** | 20.01 | `n_rot_k=256, n_rot_v=64` |

Calibration: the llama-bench `tg128` anchor measured in the same block at `n_ctx=128` is
**19.81 ± 1.15 tok/s** (`-ncmoe 30 -fa 1`, `-p 0 -n 128 -r 2`). The llama-completion 191-token decode at
32k lands at 19.1-20.3, so this instrument is comparable to llama-bench and the KV-type comparison below is
readable; the f16 A-B drift inside the block is 0.8 % (19.26 → 19.11).

VRAM, same block (sampler peak per run; desktop ~1,250 MiB is inside `dedicated`):

| KV type | peak dedicated | peak WDDM spill | loader "context" bucket (KV+indexer+63 MiB recurrent state) |
|---|---:|---:|---:|
| f16 | 7,868-7,873 | **1,481-1,557** | 863 |
| q8_0 | 7,824 | 1,149 | 488-493 |
| q5_1 | 7,825 | 1,034 | 363-368 |
| q4_0 | 7,871-7,875 | **909-911** | 288-293 |

Three things are settled by this table:

1. **The loader agrees with the arithmetic to the megabyte**: dense KV falls 640 → 340 → 240 → 180 MiB
   (q8_0 = 8.5 bit/value, q5_1 = 6 bit, q4_0 = 4.5 bit), the indexer cache is quantised by the same
   `-ctk` and falls 160 → 85 → 60 → 45 MiB, and the 63 MiB recurrent state is untouched by all of it.
2. **Every MiB freed comes off the WDDM spill almost exactly**: f16 1,481-1,557 → q4_0 909-911, i.e.
   **-570 to -650 MiB of spill for 575 MiB of KV**. `dedicated` pins at 7,824-7,881 in every configuration,
   which is the card's ceiling; freeing KV does not buy dedicated VRAM, it buys *spill headroom*.
3. **Quantised KV costs no decode speed at 32k.** q4_0 (20.26 / 20.01) is at or slightly above f16
   (19.26 / 19.11); q8_0 is neutral. **q5_1 is the one lose**r (17.98 / 16.57, 7-13 % down) — its flash-
   attention vec path on gfx1010 is evidently not as good as the q4_0/q8_0 `DECL_FATTN_VEC_CASE` paths, so
   there is no reason to pick it.

## 4. Quality: perplexity, f16 vs the quantised types, with and without rotation

Block **b4** (lock `qwen4-longctx 22:08:41 12`, window 22:08:47-22:14:45, background CPU 5.8-7.7 %, tuned
Tensile active). `llama-perplexity.exe -f bench\dequant_fast\ppl_corpus.txt -c 4096 --chunks 1 -ngl 99
-ncmoe 30 -fa 1 -lm mmap` — one 4095-token chunk, as the task allows when long-context PPL is too slow
(a 4095-token pass takes 27-35 s here, so a 32k chunk would be ~4 min per type).

| KV type | rotation | PPL (1 chunk) | Δ vs f16 |
|---|---|---:|---:|
| f16 | n/a (no rotation exists) | **2.9130** | — |
| q8_0 | ON (`n_rot_k=256, n_rot_v=64`) | **2.9028** | −0.0102 |
| q4_0 | ON | **2.9069** | −0.0061 |
| q4_0 | OFF (`LLAMA_ATTN_ROT_DISABLE=1`) | **2.9231** | +0.0101 |

**Read this table for what it can support, and nothing more.** All four values sit inside a 0.7 % band
(2.9028-2.9231) while the standard error of a single-chunk estimate is **±0.129** — 13× the whole spread.
So: (1) **no type is broken** — a mis-handled 4-bit cache would show up as +0.5-2 PPL, and none does;
(2) the rotation's effect at q4_0 is **+0.0162 PPL without it** (+0.6 %), in the direction the theory
predicts but **not resolvable** at this precision; (3) this test cannot rank q8_0 vs q4_0 and I do not
claim it does. A rotation verdict would need several chunks; the honest statement is that the built-in
rotation costs nothing in quality and may be doing the work it is designed to do, but this measurement is
not the one that proves it.

## 5. The payoff: does freed KV memory buy expert layers at 32k?

This question needs interleaving, and my first attempt (block b4, one pass in sequence) **failed its own
control**: two identical `f16 / -ncmoe 30` runs measured **18.93 and 12.45 tok/s** (34 % apart) after the
low-`-ncmoe` and perplexity runs had pushed 3.5 GiB into WDDM shared memory. Block **b5** (lock
`qwen4-longctx 22:18:03 12`, window 22:18:09-22:20:57, background CPU 4.2-5.5 %, tuned Tensile active) therefore
ran the four configurations **twice, interleaved**, `-c 32768 -n 160`:

| pass | config | decode tok/s (n=159) | peak dedicated | peak WDDM spill | weights on card |
|---|---|---:|---:|---:|---:|
| 1 | f16, `-ncmoe 30` | 18.79 | 7,908 | 1,429 | 5277.32 |
| 1 | **q4_0, `-ncmoe 30`** | **19.79** | 7,851 | **909** | 5277.32 |
| 1 | f16, `-ncmoe 28` | 19.54 | 7,882 | 2,056 | 5889.32 |
| 1 | q4_0, `-ncmoe 28` | 19.46 | 7,876 | 1,480 | 5889.32 |
| 2 | f16, `-ncmoe 30` | 18.67 | 7,910 | 1,429 | 5277.32 |
| 2 | **q4_0, `-ncmoe 30`** | **20.15** | 7,854 | **909** | 5277.32 |
| 2 | f16, `-ncmoe 28` | 19.48 | 7,882 | 2,056 | 5889.32 |
| 2 | q4_0, `-ncmoe 28` | 19.67 | 7,882 | 1,480 | 5889.32 |

Within-configuration spread is 0.3-1.8 %, so these pairs are readable:

| comparison | Δ decode | Δ spill | reading |
|---|---:|---:|---|
| q4_0 vs f16 at `-ncmoe 30` | **+7.0 %** (18.73 → 19.97) | −520 MiB | quantising KV is a **win at unchanged split**: faster *and* less spill |
| f16: `-ncmoe 30` → 28 | **+4.2 %** (18.73 → 19.51) | +627 MiB | two more expert layers on the card do help at 32k, and the card absorbs the spill |
| q4_0: `-ncmoe 30` → 28 | −2.0 % (19.97 → 19.57) | +571 MiB | for q4_0 the same two layers are **not** worth it |
| q4_0/28 vs f16/30 | +4.5 % | +51 MiB | the two levers are worth about the same and roughly overlap |

**So: yes, q4_0 KV frees 575 MiB = 1.8 expert layers of VRAM — and no, spending that on layers is not the
win.** At `-c 32768` the freed 575 MiB buys exactly the two `-ncmoe` steps (632 MiB) and the two
configurations land within 0.3 % of each other (19.57 vs 19.51) with the same spill. The return comes from
the *other* use of the freed memory: at the same `-ncmoe 30`, q4_0 KV is **7 % faster** and spills 520 MiB
less. Also, the earlier sequential block's cliff (q4_0/28 = 7.70 tok/s) did **not** reproduce — 19.46 and
19.67 here — which is the same lesson `bench\qwen4_ncmoe` recorded: at this VRAM margin, a run's decode rate
depends on what the previous run left in shared memory, so any `-ncmoe` comparison that is not interleaved
is worthless.

Prefill rewards the quantised cache too: the 466-token prompt ran at **89-94 tok/s with f16 KV and
108-109 tok/s with q4_0** (+20 %), consistent with KV write bandwidth at 25 KiB/token.

## 6. Reserved versus actually resident: what depth costs

The §3/§5 numbers decode at depth ~656, so they price the *reservation* of 32k of KV, not its *use*. Two
blocks went after the difference with `llama-bench -p 0 -d N -n 128`, which sizes the context to N+128 and
fills it (untimed) before measuring `tg128`:

| depth | KV resident | `tg128` tok/s | run |
|---:|---:|---|---|
| 0 (`n_ctx` 128) | 3 MiB | **19.81 ± 1.15** | b2/b4 anchor, `-r 2` |
| 8,192 | 200 MiB | **20.47 ± 0.48** (f16 KV) / **20.08 ± 0.16** (q4_0 KV) | b6b, `-r 2`, one 8,192-token fill ≈ 40 s |
| 32,768 | 800 MiB | **not obtainable in a 12-minute lease** | b6: fill exceeded 400 s and was killed |

So at 8k tokens of resident KV the decode rate is *indistinguishable from depth 0*: 20.47 ± 0.48 against
19.81 ± 1.15 (overlapping intervals), and q4_0 at 20.08 ± 0.16 brackets the depth-0 value exactly.
**The KV cache costs VRAM, not decode time, at least to 8k** — which is what the bandwidth arithmetic
predicts (200 MiB per step at 20 tok/s ≈ 4 GB/s against 448 GB/s).

The 32k attempt is informative in a different way. It was **killed, not hung**: no `Display`/TDR event was
logged, and the process was burning CPU (194 s CPU, 14 GiB working set) when it died at the 400 s timeout.
The same fill took ~40 s at 8k (≈205 tok/s), so the 32,768-token fill ran at **< 82 tok/s** — a 2.5× collapse
in prefill throughput. That is the first place in this study where long context actually costs *speed*:
prefill at 32k depth is thrashing (random tokens fault a different expert set per ubatch, and the 14 GiB
working set says the page cache is not holding the 25.77 GiB mmap). A 32k-depth `tg128` therefore costs a
whole 12-minute lease per KV type, which is why it is not in this report.


## 7. Verdict

### 7.1 When the KV cache becomes the binding constraint: **around 42k tokens; 32,768 is the largest round context that still leaves headroom**

The card's usable budget at the best split, in the loader's own currency:

```
8176 total  −  1256 desktop  −  5277 weights (ROCm0 model buffer)  −  520 compute  −  63 recurrent state
    = 1060 MiB left for KV, i.e. 1060 MiB / 25.00 KiB per token ≈ 42,000 tokens
```
(desktop 1,208-1,256 MiB is the first sampler row of blocks b5/b6b, before any load)

Measured, on both sides of that line:

| context | KV (dense + indexer) | share of the 1,060 MiB allowance | loader's own "free" | WDDM spill | decode, same instrument |
|---:|---:|---:|---:|---:|---|
| 2,048 | 50 MiB | 5 % | ~1,5xx MiB | 562 MiB | 15.1 tok/s † |
| 8,192 | 200 MiB | 19 % | — | 884 MiB | 14.9 † |
| 32,768 | 800 MiB | 75 % | **665 MiB** | **1,429-1,557 MiB** | **18.7-20.2** |
| 65,536 | 1,600 MiB | **151 %** | **13 MiB** | **2,315 MiB** | 16.7 † |

† from the b1 block, whose llama-completion runs were in chat mode and stopped after 37-63 tokens (§1);
those numbers are only comparable among themselves and are superseded by §3/§5 for everything at 32k.
The 32k row is the one measured with the calibrated instrument (191-token decode, llama-bench anchor
19.81 ± 1.15 at n_ctx=128 in the same block), and the 8k-depth row of §6 (20.47 ± 0.48) confirms that the
context *allocation* is not what costs time.

So: **weights dominate up to ~8k, the two KV caches and the weights are comparable at 32k, and above ~41k
the KV cache is the item that no longer fits** — at 64k the loader reports 13 MiB free on an 8,176 MiB card,
i.e. the model is running with 1.4 GiB of itself in shared memory. The context that "does not fit" does not
fail: it pages. 65,536 loads, runs and decodes; it is simply operating a 25.77 GiB model on a card that is
exactly full.

That is the honest form of the task's motivating arithmetic: `-c 32768` is not "640 MiB, irrelevant against
5277 MiB of weights" — it is **800 MiB, 2.5 expert layers' worth of VRAM, and 78 % of everything the card has
left after the weights**.

One correction to that table's use: the loader's "free" column is optimistic. At 32k the loader prints
665 MiB free, but the adapter counter read 7,851-7,910 MiB in use of 8,176 during those same runs — i.e.
**266-322 MiB actually left**, because the loader does not account for ~370 MiB of the 1,290 MiB desktop.
The practical consequence is worth stating plainly: **the card is ~97 % full in every 32k configuration and
WDDM keeps it that way by trimming model pages**, so KV growth shows up as *spill* (909 MiB for q4_0,
1,429-1,557 for f16), not as a clean free/used boundary. "Free card" is the wrong metric here; the amount
of the model living in shared memory is the right one.


### 7.2 Best (context, KV type, `-ncmoe`) triple

**`-c 32768 -ctk q4_0 -ctv q4_0 -ncmoe 30 -ngl 99 -fa 1 -lm mmap` → 19.8-20.2 tok/s decode, 425 MiB KV,
909 MiB spill, 322 MiB of card left (adapter counter).**

| candidate | decode @32k | spill | why |
|---|---:|---:|---|
| **32768 / q4_0 / 30** | **19.79, 20.15** | **909** | fastest measured at 32k, least spill, KV type costs nothing in quality |
| 32768 / f16 / 28 | 19.54, 19.48 | 2,056 | same speed, but 1.1 GiB more spill for no gain |
| 32768 / q4_0 / 28 | 19.46, 19.67 | 1,480 | the 1.8 "free" layers are cancelled by the extra spill |
| 32768 / f16 / 30 | 18.79, 18.67 | 1,429 | baseline; 7 % slower than q4_0 at the same split |
| 32768 / q5_1 / 30 | 17.98 | 1,034 | q5_1 is the one type with a slower FA path on gfx1010 — avoid |
| 65536 / any | ~16.7 | 2,315 | runs, but the card is exactly full (13 MiB free) |

For reference, the short-context best (`bench\qwen4_vram`: `-ncmoe 28`, f16, c≈512) is 21.03 tok/s. Like-for-like
at `-ncmoe 30`, the 32k reservation costs 0-5 % of decode (19.81 anchor → 18.73 f16 / 19.97 q4_0), and §6 shows
that 200 MiB of *resident* KV at 8k depth costs nothing at all. The KV cache is not free, but at 32k it is not
yet the thing that sets the rate — the CPU-resident expert layers are. `-ncmoe 28`, recommended at short
context, is **not** transferable to 32k with q4_0 (§5).

### 7.3 Does KV quantisation buy expert layers in practice?

**It buys the VRAM — 375 MiB (q8_0) to 575 MiB (q4_0) at 32k, which is 1.2-1.8 expert layers — but spending
it on layers is not where the return is.**

* The exchange rate is ~1:1 in time: q4_0/`-ncmoe 28` (575 MiB of KV freed, 632 MiB of experts added)
  measures 19.57 tok/s against f16/`-ncmoe 30`'s 18.73 — a 4.5 % gain that the `-ncmoe 28` step alone
  already delivers with f16 KV. Nothing is *bought* that the split could not buy by itself.
* What is bought is **spill headroom and 7 % decode at unchanged split**, plus 20 % prefill, and it is
  quality-free at the precision this study can resolve.
* Mechanically that is the expected answer: the card runs out of *dedicated* VRAM at ~7,850-7,900 MiB in
  every configuration (§3), so KV quantisation cannot raise the ceiling — it can only move the same bytes
  from shared memory back onto the card. The binding resource was never "bytes of KV" alone; it is
  "bytes of KV + bytes of hot expert weights against 8 GiB", and the KV cache is the smaller of the two.

### 7.4 Does the built-in rotation make low-bit KV viable?

**It costs nothing and it is not measurably harmful, but this study cannot prove it is what makes q4_0
viable.** The loader confirms the mechanism exactly as described in the task: at q4_0/q5_1/q8_0 it builds
`n_rot_k=256`, `n_rot_v=64` (a 5.16 MiB rotation buffer per context) and rotates K and V before
quantisation; at f16 it builds nothing (`n_rot_k=0, n_rot_v=0`); with `LLAMA_ATTN_ROT_DISABLE=1` it prints
`attention rotation force disabled` and the tensors are not created. Quality-wise q4_0 with rotation is
2.9069 PPL and without it 2.9231 (+0.6 %), and decode is unchanged within noise (20.26 tok/s with rotation
vs 20.01 without). A broken 4-bit cache without rotation would have shown +0.5-2 PPL; +0.016 is not that.
**But a one-chunk ±0.129 PPL cannot certify a 0.6 % effect**, so the defensible claim is: q4_0 KV is usable
on this model with the rotation on (and appears slightly better with it), and nothing here says the rotation
is load-bearing.

---

## 8. Caveats, and what is still not measured

* **Depth.** The 32k runs in §3/§5 decode at depth ~656 (466-token prompt + generation), so they measure
  the cost of *reserving* 32k of KV, not of *reading* it. §6 closes part of that gap: at 8,192 tokens of
  resident KV, `tg128` is 20.47 ± 0.48 (f16) — no penalty. A 32k-depth `tg128` was attempted and is **not
  measured**: the untimed fill alone exceeded 400 s (killed, no TDR, 194 s CPU / 14 GiB WS), so it needs a
  whole lease per KV type. What that attempt did establish is that prefill *throughput* collapses from
  ~205 tok/s at 8k depth to < 82 tok/s at 32k, i.e. the speed cost of long context appears in prefill first.
* **PPL precision.** One 4095-token chunk has a ±0.129 standard error; the four KV types span 0.02. The
  values are reported as "nothing is broken", not as a ranking.
* **`shared_MiB` is not pure spill.** `\GPU Adapter Memory\Shared Usage` also covers host-mapped model
  buffers (this model keeps 12.7 GiB of expert tensors `CPU_Mapped`), which is why it is ~560 MiB even at
  `-c 2048`. The *delta* follows the KV size almost 1:1 (§2.2, §3), so it is used as a delta, not as an
  absolute.
* **Desktop baseline** was **1,208-1,256 MiB dedicated / 371-403 MiB shared** (my own sampler's first row in
  each block; qwen4_vram saw 1,278-1,293 twenty minutes earlier); every headroom number above is per that
  baseline. If the desktop grows 300-500 MiB, the 32k configuration runs out of the 266-322 MiB it has left
  and the spill rises accordingly.
* **Page residency beats configuration** — demonstrated again in §5: an un-interleaved sequence produced a
  fake 7.70 tok/s cliff that an interleaved block could not reproduce (19.46/19.67). Every claim in this
  report that compares configurations is from an interleaved or A-B-A block.
* **Card contention** was the dominant cost of the session: three of the four measurement blocks waited
  7-15 minutes for the lock, one release window was re-taken by another agent within 1 s, and the first
  attempt at the payoff matrix was thrown away because it was not interleaved (§5). All quoted numbers come
  from windows that passed both the CPU gate (4.2-7.7 % background, 0 builders) and the post-lock
  foreign-GPU-process check, and **no run froze and no `Display` TDR event was logged at any point**
  (`Get-WinEvent -LogName System`, checked after the last block).
* **Not measured:** `tg128` at 32k *depth* (§6 explains why: >400 s fill, a full lease per KV type);
  `-ncmoe` 29 at 32k; `-c 49152`; `-ub` variations at 32k; PPL with more than one chunk; `-ctk q4_0 -ctv f16`
  mixed types (V quantisation is what saves the indexer and V bytes, and mixing may be better than both
  extremes).

---

## Appendix — blocks, locks, files

All blocks in `D:\Ai_Progs\Zluda\bench\qwen4_longctx\`; every block took its own lease, released it inside
the 12-minute TTL and never renewed in place. `ROCBLAS_TENSILE_LIBPATH=F:\rocm\tensile-tuned` in every run;
`llama-bench.exe` and `llama-completion.exe` hashes were identical at the start and end of every block
(`CE08AE6FB9E567A4` / `371BD94FC3C5BCD7`), so no other agent's relink contaminated a comparison.

| block | runs | lock line | window | background CPU | peak ded / spill | used for |
|---|---|---:|---|---:|---:|---|
| b1-ctxsweep | 5 | `qwen4-longctx 21:20:59 12` | 21:21:05-21:22:06 | 5.2-6.1 % | 7,789 / 2,315 | §2 context sweep |
| b2-kvtypes-rot | 11 | `qwen4-longctx 21:49:02 12` | 21:49:08-21:53:16 | 4.5-5.6 % | 7,881 / 1,557 | §3 KV types ± rotation, tg anchor |
| b4-payoff-ppl | 11 | `qwen4-longctx 22:08:41 12` | 22:08:47-22:14:45 | 5.8-7.7 % | 7,928 / 3,468 | §4 PPL, first (rejected) payoff pass |
| b5-payoff-aba | 8 | `qwen4-longctx 22:18:03 12` | 22:18:09-22:20:57 | 4.2-5.5 % | 7,910 / 2,056 | §5 interleaved payoff |
| b6-depth | 2 (both TIMEOUT) | `qwen4-longctx 22:32:50 12` | 22:32:56-22:44:25 | 5.0-5.5 % | — | §6 attempt at 32k depth: fill >400 s, killed, no TDR |
| b6b-depth8k | 2 | `qwen4-longctx 22:44:48 12` | 22:44:54-22:47:05 | ~5 % | 7,914 / 912 | §6 decode at 8,192 tokens depth |

| file | what |
|---|---|
| `block.ps1` | one lease: CPU-quiet gate (measured background CPU, not WMI) → lock acquire + write-verify + post-lock re-validation (CPU **and** foreign GPU processes) → 3 s sampler → a **plan** of runs (per-run env, per-run timeout, hard block deadline = lease) → per-run raw stdout/stderr + `runs.csv` → peaks → release |
| `plan1.ps1` | context sweep (llama-completion, `-c 2048…65536`) |
| `plan12.ps1` | KV types × rotation, 10 runs + llama-bench tg anchor |
| `plan7.ps1` | payoff pass 1 + perplexity (4 types/rotations) |
| `plan8.ps1` | interleaved payoff A-B-A (the one §5 is based on) |
| `plan4c.ps1` | depth decode at `-d 32768` (killed at 400 s in the fill — §6) |
| `plan4d.ps1` | depth decode at `-d 8192`, f16 and q4_0 (§6) |
| `prompt.txt` | ~466-token prefill used by every llama-completion run (plain completion, `-no-cnv`) |
| `summarize.py` | `py -3.11 summarize.py <tag>` → per-run rc, n_ctx, loader KV geometry, weights, sampler peaks inside the run window, tool-printed rates |
| `logs\<tag>.log`, `logs\<tag>.runs.csv`, `logs\<tag>.sampler.csv`, `logs\<tag>__<run>.out\|.err` | raw evidence |

One artifact caveat: `runs.csv` records an **empty `rc` for every completed run** — PowerShell 5.1's
`Start-Process -PassThru` object does not expose `ExitCode` after `WaitForExit()` here, and the wrapper writes
`TIMEOUT` only on its own kill path. Completion is therefore established from the tools' own output (the
llama-bench table line, or llama-completion's `total time` / `EOF` line), which every completed run printed,
and the only non-completing runs in the whole session are the two `-d 32768` runs of block b6.


Reproduce one block:

```
cd D:\Ai_Progs\Zluda\bench\qwen4_longctx
.\block.ps1 -Tag b5-payoff-aba -Plan .\plan8.ps1 -PollSeconds 2
py -3.11 summarize.py b5-payoff-aba
```




