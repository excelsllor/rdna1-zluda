# How many bits per weight does decode need for 300 and 500 tok/s — and what each step costs in PPL

Owner `decode-bpw`. Card: RX 5700 XT (gfx1010, RDNA1, 40 CU, 8 GB), **421 GB/s measured DRAM peak**.
Binary: `D:\Ai_Progs\llama.cpp\build-scratch\bin` (production build 5a09582, **not rebuilt**).
Model: gemma-2b (2.5061e9 params, one weight per token at batch 1).
**`ROCBLAS_TENSILE_LIBPATH=F:\rocm\tensile-tuned` was set for every number here.** All models were
read from `F:` (SSD); `F:\models_llm\tmp_q` and `F:\models_llm\tmp_iq` already contained every
pure quant at the same byte size as the `D:` copies, so nothing was copied or re-quantised.
The GPU lock was held for every block; blocks are listed in §7.

---

## 0. The answer, in one paragraph per question

1. **How many bits for 300 tok/s?** *None of them, at today's kernel efficiency.* Decode tok/s
   = bytes ÷ 421 GB/s only if the kernel is at 100 % of DRAM peak. Measured, the achieved
   bandwidth **falls** as bpw falls: 66.6 % of peak at 8.5 bpw, 47.5 % at 4.5, 43.0 % at 3.44,
   **33.5 % at 2.6**. The table's 100 %-of-peak row promises ~500 tok/s at 2.6 bpw; reality is 170.
   300 tok/s at 2.6 bpw would need 248.6 GB/s = 59 % of peak, i.e. **1.76x today's efficiency at
   that bpw**; at 3.5 bpw it would
   need 325 GB/s = 77 % (now 43 %, **1.80x**). And the fit below puts a **~247 tok/s floor at any bpw**,
   because 4 ms of every token is not weight traffic at all.
2. **How many bits for 500?** **Not reachable on this card, at any quant.** 500 tok/s needs
   ≤0.842 GB per token = **≤2.69 bpw, delivered at 100 % of the 421 GB/s peak with zero
   non-matvec time**. The best efficiency ever measured here at any bpw is 66.6 % (Q8_0), and at
   ≤2.69 bpw it is 33.5 %. 500 at Q2_K's size needs 414 GB/s = 98.4 % of peak = **2.94x** today.
3. **What each step costs in quality.** Q4_K → Q5_K → Q6_K → Q8_0 are **statistically
   indistinguishable** (PPL 8.29-8.42 at 4 chunks, ±1.0). Below 4.5 bpw quality falls off a
   cliff: Q3_K **13.82** (+67 %), IQ3_S 80.79, IQ3_XXS 5 714, Q2_K **25 733** (and the standard,
   non-pure Q2_K recipe is **15 572** — the collapse is the format, not my `--pure` models).
   The one free lunch is **IQ4_XS: 168.6 tok/s (+19.3 % vs Q4_K) at PPL 9.71 (+17 %)**, which
   dominates Q3_K (167.2 tok/s at PPL 13.82) on both axes.

---

## 1. The bpw table (measured)

`llama-bench -m <model> -ngl 99 -fa 0 -p 0 -n 128 -r 5`, two interleaved rounds, GPU lock held,
foreign CPU load 12-13 % (`quiet_gate` rule relaxed to `--cpu-max 95` per GPU_PROTOCOL §2026-12-06;
the GPU itself was idle between blocks — a `typeperf` GPU-engine sample at 13:02:31 showed ≤3.6 % on
any engine, and no other `llama-*`/`rocm-*` process was alive).
tok/s is the mean of the 2 round means; ± is their sample SD (the within-run SD of llama-bench was
0.2-1.3 tok/s). Achieved GB/s = file size × tok/s, i.e. the convention "every weight is read once
per token". `bpw` is the nominal format width; it reproduces every file size to <0.05 % on
2.5061e9 weights + 6.3 MB of metadata.

| type | bpw | file GiB | file GB | **tok/s** | ± | **GB/s** | **% of 421** | vs Q4_K | PPL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q2_K | 2.625 | 0.772 | 0.8287 | **170.15** | 0.49 | **141.0** | **33.5 %** | 1.204 | 25 732.97 |
| Q3_K | 3.4375 | 1.009 | 1.0832 | **167.20** | 0.83 | **181.1** | **43.0 %** | 1.183 | 13.8175 |
| IQ3_XXS | 3.0625 | 0.899 | 0.9657 | **152.68** | 0.74 | **147.4** | **35.0 %** | 1.081 | 5 714.20 |
| IQ3_S | 3.4375 | 1.009 | 1.0832 | **139.77** | 1.22 | **151.4** | **36.0 %** | 0.989 | 80.7897 |
| IQ4_XS | 4.25 | 1.246 | 1.3377 | **168.57** | 1.34 | **225.5** | **53.6 %** | 1.193 | 9.7140 |
| IQ4_NL | 4.5 | 1.319 | 1.4160 | **159.87** | 1.24 | **226.4** | **53.8 %** | 1.131 | 9.8079 |
| Q4_K | 4.5 | 1.319 | 1.4160 | **141.30** | 0.23 | **200.1** | **47.5 %** | 1.000 | 8.2880 |
| Q5_K | 5.5 | 1.611 | 1.7293 | **127.71** | 0.39 | **220.8** | **52.5 %** | 0.904 | 8.4161 |
| Q6_K | 6.5625 | 1.921 | 2.0621 | **121.28** | 0.53 | **250.1** | **59.4 %** | 0.858 | 8.2898 |
| Q8_0 | 8.5 | 2.486 | 2.6691 | **105.09** | 0.40 | **280.5** | **66.6 %** | 0.744 | 8.3495 |

Reference points measured in the same session, same flags:
`gemma-2b-it.Q4_K_M` (the task's anchor model) PPL **8.3425** — the repo's known value for this text
is 8.3105, so the PPL harness is validated to 0.4 %; `gemma-2b-it.Q2_K` (standard recipe) PPL
**15 571.86**; Q4_K at `-p 512 -n 128 -r 3` **141.49 / 140.97 / 140.99 / 141.78** (i.e. `-p 0` and
`-p 512` agree to 0.3 %, see §7).

**Sanity check against the known anchor.** Pure Q4_K here is 141.30 tok/s on 1.4160 GB = 200.1 GB/s.
The task's 143.11 was `gemma-2b-it.Q4_K_M`, which is 1.4951 GB (5.6 % **more** bytes) yet 1.3 %
faster → 214.0 GB/s. That is consistent with this table: Q4_K_M mixes Q6_K tensors into a
Q4_K model, and Q6_K runs at 59.4 % of peak against Q4_K's 47.5 % (a ~15 % Q6_K blend predicts
~208 GB/s). The bpw→efficiency curve
explains the anchor; the anchor does not need a correction factor.

---

## 2. The scaling law: **not** bandwidth-bound, and the efficiency falls with bpw

Achieved bandwidth, plotted against bpw (same numbers as the table):

```
% of 421 GB/s
 70 |                                                        ● 66.6  Q8_0
 60 |                                              ● 59.4  Q6_K
 50 |                                  ● 53.8 IQ4_NL   ● 52.5 Q5_K
    |                                  ● 53.6 IQ4_XS
 40 |                        ● 43.0 Q3_K      ● 47.5 Q4_K
 30 |   ● 33.5 Q2_K     ● 36.0 IQ3_S   ● 35.0 IQ3_XXS
    +----+---------+---------+---------+---------+---------+---- bpw
       2.5       3.0       3.5       4.0       4.5       5.5   8.5
```

**Verdict: efficiency is monotonic in bpw, in the wrong direction.** From 8.5 to 2.625 bpw the
bytes drop 3.22x but the time drops only 1.62x, so GB/s falls 2.0x. Consequences:

* Dropping 4.5 → 2.6 bpw (41.5 % fewer bytes) buys **+20.4 %** (141.30 → 170.15), not the +71 % the
  pure-arithmetic table promises. Dropping 4.5 → 3.5 bpw buys **+18.3 %** (167.20), not +31 %.
* The measured marginal bandwidth is **above DRAM peak**, which is the proof that the extra time at
  low bpw is *work*, not traffic. Least squares over the 6 K-quants
  (R² = 0.983, residuals ≤ 0.31 ms):

  ```
  t(token) [ms] = 4.054 + 2.064 · GB(token)        marginal 484 GB/s = 115 % of peak
  ```
  A slope of 484 GB/s cannot be memory traffic on a 421 GB/s card. What it means is that an extra
  GB of *higher*-bpw weights costs less than a GB of DRAM time, because those bytes carry fewer
  weights and therefore less unpack work. Extrapolating to zero bytes gives a **250 tok/s floor**
  (1000/4.054) — no quantisation level can cross it.
* **Why:** at batch 1 the number of weights to unpack is constant (2.5061e9) while the bytes shrink.
  Q2_K still has to extract every one of those 2.5e9 values from 2 bits, with 16 bytes of packed
  scales+mins plus a 4-byte `d`/`dmin` per 256 weights (24 % of the 84-byte block); Q3_K is worse
  still — 46 bytes of metadata per 256 (32-byte hmask + 12-byte 3-bit scales + 2-byte `d`) and the
  lowest GB/s of the K-quants relative to its size. Q8_0 does no unpacking at all, which is why it is the efficiency champion at 66.6 %.
  The decode_bw report's static analysis says the same thing from the other side: Q4_K's MMVQ loop
  is 2.73 B per warp-instruction with a 415 GB/s issue ceiling, and 34 % of it is dp4a emulation
  that gfx1010 cannot avoid (no `v_dot4_i32_i8`).

**This kills the "just quantise harder" plan.** Going down in bpw buys speed at a rate of roughly
1/5 of what the bytes suggest, and the quality cost at the bottom is absolute (§3).

---

## 3. What each step costs in quality

`llama-perplexity -m <model> -f bench\q4k_kernel\ppl_text.txt -ngl 99 -fa 0 -b 512 -c 512
--chunks 16`. **The text is 2 369 tokens, so only 4 chunks fit** — the ± column is ~12 % of the
value, i.e. 1.0 PPL around the Q4_K point. Treat every difference below ~1.5 PPL as noise.

| type | bpw | tok/s | PPL | vs Q4_K | reading |
|---|---:|---:|---:|---:|---|
| Q8_0 | 8.5 | 105.09 | 8.3495 ± 1.016 | +0.7 % | no measurable gain over Q4_K |
| Q6_K | 6.5625 | 121.28 | 8.2898 ± 1.004 | +0.02 % | same |
| Q5_K | 5.5 | 127.71 | 8.4161 ± 1.027 | +1.5 % | same (inside noise) |
| **Q4_K** | 4.5 | 141.30 | **8.2880 ± 1.008** | — | the reference |
| IQ4_NL | 4.5 | 159.87 | 9.8079 ± 1.257 | +18 % | +13 % tok/s for +1.5 PPL |
| **IQ4_XS** | 4.25 | **168.57** | **9.7140 ± 1.239** | **+17 %** | **+19 % tok/s for +1.4 PPL — the Pareto point** |
| Q3_K | 3.4375 | 167.20 | 13.8175 ± 1.892 | +67 % | the same speed as IQ4_XS for ~4x the excess PPL |
| IQ3_S | 3.4375 | 139.77 | 80.7897 ± 15.68 | +875 % | broken *and* slower than Q4_K |
| IQ3_XXS | 3.0625 | 152.68 | 5 714.20 ± 1 815 | ×690 | unusable |
| Q2_K | 2.625 | 170.15 | 25 732.97 ± 8 809 | ×3 105 | unusable |

**Honesty about the two catastrophic rows.** A PPL of 25 733 is not "a bit worse than Q4_K", it is
a destroyed model, so I checked whether my `--pure` models were the cause:

* the pure models were quantised **from `gemma-2b-it.Q4_K_M.gguf`, not from f16** — the step is
  recorded in `D:\models_llm\tmp_iq\quant-IQ3_XXS.log` ("quantizing ...Q4_K_M.gguf to ... as
  IQ3_XXS") and the same five logs cover the whole IQ set; the `tmp_q` K-quants have no log left,
  so their provenance is the same by inference only. A second-generation lossy source;
* the **standard, non-pure `gemma-2b-it.Q2_K.gguf` also gives 15 571.86** at 4 chunks, 71 MB larger
  and still unusable. So 2.6 bpw is broken for this model *as a format choice*, not as an artifact
  of my models.

The plausible mechanism (inference, not measured here): gemma-2b has **tied** embeddings, so there
is no `output.weight` tensor for llama.cpp's low-bit recipe to bump to a higher precision — the
256k × 2048 matrix (524 M params, 21 % of the model) that produces the logits is the *same* tensor
as `token_embd.weight` and gets the same 2.6 bpw. 256k-way logits computed from 2-bit weights are
close to noise, and PPL measures exactly that. The 2.6 bpw operating point is therefore not a
quality/speed trade-off on this model; it is a broken model.

Only the Q3_K/IQ4_XS rows are real trade-offs, and IQ4_XS wins both axes against Q3_K.

---

## 4. Is 300-320 tok/s reachable, and at what bpw? **No — not at any bpw, with these kernels**

The arithmetic that would make 300 possible (100 % of peak, zero non-matvec time):

| target | max bytes/token | = bpw | measured best at that bpw |
|---|---:|---:|---|
| 300 tok/s | 1.4033 GB | 4.48 | 200 GB/s (48 %) at 4.5 → 141 tok/s |
| 320 tok/s | 1.3156 GB | 4.20 | 226 GB/s (54 %) at 4.25 → 169 tok/s |
| 500 tok/s | 0.8420 GB | 2.69 | 141 GB/s (34 %) at 2.6 → 170 tok/s |

Two independent walls:

1. **Bytes.** At 3.5 bpw, 300 tok/s needs 325 GB/s = **77 %** of peak against 43.0 % measured
   (**1.80x**). At 2.6 bpw it needs 59 % against 33.5 % measured (**1.76x**).
2. **The 4 ms floor.** The fit in §2 says ~4.05 ms of every token is not weight traffic
   (attention, rope, rmsnorm, q8_1 activation quantisation, ~130 launches). Even at *zero* bytes
   that caps decode at ~247 tok/s. The independent estimate in `bench/decode_bw/REPORT.md` §5.3 is
   more generous (~1.8-2.0 ms of non-matvec), and even that gives: Q2_K's 0.829 GB at a *perfect*
   421 GB/s (1.97 ms) plus 2 ms of overhead = 3.97 ms = **252 tok/s**. Both routes land at
   250-300, i.e. **300-320 is at or beyond the ceiling of this binary for any quantisation**.

So the honest answer to "how many bits for 300": **at 3.5 bpw you would need 77 % efficiency, and
the reason you have 43 % is unpack work per weight, which does not shrink with bpw.** 300 needs the
non-matvec 2-4 ms cut *and* the matvec at ~90 % of peak; no bpw gets you there alone. The task's
own framing ("~3.5 bpw at ~85 % efficiency") is right about the bpw and impossible about the
efficiency: 85 % at 3.5 bpw is 2.0x what this card's K-quant path delivers at that size.

---

## 5. The interesting cross-check: what would Q3_K_T give? **183-216 tok/s, not 300**

The layout gain is real and lossless at identical bytes: Q4_K_T 156.72 vs Q4_K_M 143.11 =
**1.0951 (+9.51 %)** — both on `gemma-side-cand.gguf` / `gemma-2b-it.Q4_K_M.gguf`, which are the
same 1.4951 GB. Two ways to transfer it to Q3_K (measured 167.20 tok/s, 181.1 GB/s, 43.0 %):

| model of the transfer | arithmetic | result | gap to 300 |
|---|---|---:|---:|
| (a) same *relative* gain as Q4_K → Q4_K_T | 167.20 × 1.0951 | **183.1 tok/s** (198.3 GB/s, 47.1 %) | **1.64x** |
| (b) same *absolute efficiency* as Q4_K_T (55.6 % = 234.0 GB/s) | 234.0 / 1.0832 GB | **216.0 tok/s** (216 GB/s, 51.3 %) | **1.39x** |

(a) is the defensible estimate; (b) is the optimistic bound, because it assumes a 3-bit transposed
GEMV would reach the same GB/s as the 4-bit one despite carrying 25 % more metadata per byte.
Either way the answer is **~185-215 tok/s, i.e. +10 % to +29 % over plain Q3_K, and still
1.4-1.6x short of 300**. There is no layout arithmetic that turns 167 into 300: the layout lever is
worth 9.5 %, and the gap to the target is 79 %.

**Verdict on the multi-day effort: not worth it for the 300-320 goal.** It would be worth it only
if a 10-29 % decode gain on ~3.5 bpw is valuable by itself — and even then it has to compete with
the cheaper, already-measured option of shipping **IQ4_XS: 168.6 tok/s at PPL 9.71**, which is both
faster than plain Q3_K (167.2) and 4x better in excess PPL. A Q3_K_T at 183-216 tok/s would buy
speed over that, but it would still be a 13.8-PPL-class model.

---

## 6. The 500 stretch: **no, and the gap is not close**

* Hard floor: 500 tok/s consumes ≤0.842 GB/token = **2.69 bpw at 100 % of 421 GB/s** with zero
  non-matvec cost. That is already a contradiction: the 4 ms floor alone caps you at 250.
* At the bpw you would actually choose (2.6), 500 needs 414.3 GB/s = **98.4 % of peak**; measured
  Q2_K is 141.0 GB/s = 33.5 %, so **2.94x**. The best *any* format achieves here is 66.6 %
  (Q8_0, 8.5 bpw), and efficiency *decreases* as you go down, so the two requirements
  (≤2.69 bpw, ≥98 % efficiency) are anti-correlated on this hardware.
* Even the pure-streaming probe in `bench/decode_bw/REPORT.md` §3 tops out at 433 GB/s (103 % of
  the 421 GB/s figure) with **no arithmetic at all**; 500 needs 98.4 % of 421 *while unpacking
  2.5e9 sub-byte weights*.

**The combination that would be needed:** ~2.0-2.5 bpw **and** ≥90 % of DRAM peak **and** the
non-matvec part down to <0.5 ms/token — i.e. a ~3x efficiency gain at 2-bit plus a rewrite of the
~130-launch per-token graph. That is not a quantisation question and not a kernel-tuning question;
on RDNA1 (no dot instruction, so dp4a stays 6 instructions per 4 MACs) there is no arithmetic path
to it.

---

## 7. Lock blocks, contamination, and what was *not* measured

Lock blocks (owner `decode-bw`, 12-minute lease, released in a `finally` in every case):

| time | block | content | verdict |
|---|---|---|---|
| 13:01:56 | `fmt` | Q4_K `-p 0 -r 3` | 131.31, CPU 93 % — contaminated, discarded |
| 13:03:09 | `b1` | 10 types × 2 rounds `-r 2` | CPU 91 %, used only for format/parse validation |
| 13:07:25 | `b2` | 10 types × 3 rounds `-r 3` | CPU 91-96 %; rounds 2-3 had within-run SD up to ±22 tok/s → discarded |
| 13:11:08 | `pref` | Q4_K `-p 512 -r 3` ×2 | CPU 13-23 %, 141.49/140.97/140.99/141.78 → `-p 0` vs `-p 512` is 0.3 % |
| **13:12:46** | **`c0`** | **10 types × 2 rounds, `-r 5`** | **CPU 12-13 %, within-run SD 0.2-1.3 → this is the table** |
| 13:25:05 | `ppl` | 10 types, `-b 512 --chunks 16` | CPU ~13 %; waited 9.5 min for `decode-sgpr`'s lease |
| 13:26:30 | `std` | Q4_K_M + standard Q2_K PPL | validation rows of §3 |

The machine was shared with a CPU-only agent all session (load 12-96 %). **This mattered:** the same
Q4_K measured 131.31 at CPU 93 % and 141.30 at CPU 13 %, a 7 % swing that would have poisoned a
single-pass sweep. The three late blocks are the clean ones and they agree with each other to 0.3 %.
`-p 0` was used as instructed; `-p 512` was checked and makes no difference (0.3 %, and only through
the machine state it induces). The other agent (`decode-sgpr`) held the lock 13:15:44-13:25 and again
from 13:27:44 with a `llama-bench` of its own; my `ppl` block waited for it rather than breaking the
lease, and nothing of mine is left holding the lock.

Not measured / caveats:

* **Only 4 PPL chunks exist** (2 369-token text). The ± is ~1.0 PPL, so the Q4_K..Q8_0 cluster is
  one point, not four, and the IQ4_XS "+17 %" has overlapping error bars with Q4_K. The
  order-of-magnitude collapse at Q2_K/Q3_K is far outside the noise and is solid.
* The **Q3_K_T number is an estimate, not a measurement** (as instructed — nothing was
  implemented). Its uncertainty is a factor of ~1.2, which does not change either answer.
* The 4.05 ms intercept is a *fitted effective floor* over a 3.2x bpw range, and it is an upper
  bound on the true non-matvec cost (its 484 GB/s slope exceeds peak, which is unphysical by
  construction). It was not measured per-op, because the only per-op timer in this tree
  (`GGML_Q4KT_DEBUG=2`) exists solely on the Q4_K_T path.
* The **IQ models** (`IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `IQ4_NL`) were quantised from Q4_K_M rather than
  f16, so their PPL is pessimistic relative to a from-f16 quant; the standard-recipe Q2_K row
  (15 572) shows the direction of that. The `tmp_q` K-quants' provenance is unlogged.
* Everything is `-fa 0`, `-ngl 99`, `-n 128`, one model at a time, gemma-2b only.

Files: `sweep.ps1` (decode block), `ppl.ps1` (perplexity block), `parse.ps1`, `calc.py`, `fit.py`
(arithmetic and the least-squares fit), `verify.py` (re-derives the §1/§3 table from the raw logs —
run it and the table above comes back digit for digit), `logs\` (93 raw `llama-bench` /
`llama-perplexity` logs, one per run).
