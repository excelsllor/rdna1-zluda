# Self-speculative decode on gfx1010 (RX 5700 XT): lookahead vs lookup vs plain decode

Owner `decode-lookahead`. Card: RX 5700 XT, 40 CU, 8 GB, measured DRAM peak 421 GB/s.
Trees: `D:\Ai_Progs\llama.cpp` @ `5a09582` (production binaries in `build-scratch\bin`,
**not rebuilt**), lab repo `D:\Ai_Progs\Zluda`.
Model: `F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf` (1.39 GiB, 2.51 B params).

*(status: measure-first pass complete, 2026-12-05 22:49–22:59. Item 4 of the brief
(`-fa 1`, quantised KV) and the `lookup` `draft-max` sweep were **not** reached — the
machine owner stopped the session. See §7.)*

## 0. Summary (the answer)

| what | decode speed | vs plain greedy |
|---|---:|---:|
| llama-bench `tg128`, no speculation | **142.70 ± 2.33** / **143.15 ± 2.61** tok/s | 1.00x |
| plain greedy, same prompt (`llama-completion`), prose | **136.5** / **135.3** tok/s | 1.00x |
| **best lookahead** — W=1, N=2, G=1, prose | **85.2** tok/s | **0.62x** |
| best lookup — `--spec-draft-n-max 8`, prose | **96.3** tok/s | **0.71x** |
| best lookup — `--spec-draft-n-max 8`, code | **93.0** tok/s | **0.68x** |
| stock lookahead — W=15, N=5, G=15, prose | 12.3 tok/s | 0.09x |

**Verdict: neither method is usable as a daily driver on this card, and the reason is
structural, not a tuning miss.** Both convert decode into a small-batch matmul, but the
acceptance they buy is ~1.1–1.65 tokens per step while the batched step costs 13–123 ms
against 7.3 ms for a plain single-token decode. Measured over the full W/N/G grid:
tokens/step saturates at 1.5 while batch tokens/step grows 30x, so the speed falls
monotonically from 85 to 12 tok/s as the window grows. No setting reaches even 1.0x.

Nothing else on this card is faster for decode at batch 1 with this model, so the lever
for decode remains the kernel/bandwidth work (the sibling `decode_bw` report), not
speculation. **If someone re-opens this, the only experiment with a chance is
`llama-lookup` with `--spec-draft-n-max 16…32` on text that literally repeats itself**
(see §6) — everything else here is a closed negative.

## 1. What the two methods are, in this revision

* `llama-lookahead.exe` — Lookahead decoding (Jacobi iterations + n-gram verification),
  self-speculative, no draft model. Needs `W + G + 1` sequences and `kv_unified = true`.
* `llama-lookup.exe` (+ `-create`, `-merge`, `-stats`) — prompt-lookup decoding: n-grams
  of the prompt/context are reused as drafts. Drafting is pure CPU
  (`common_ngram_cache_draft`, n-gram sizes 1…4, `LLAMA_NGRAM_MIN=1`,
  `LLAMA_NGRAM_MAX=4`).

Important for anyone repeating this: **the lookahead knobs are compile-time constants**
in `examples/lookahead/lookahead.cpp` (`const int W = 15; const int N = 5; const int G = 15;`)
— there are no CLI flags for them in `5a09582`. `--help` only offers the common
llama.cpp params. So "sweeping the window" means rebuilding the example. I did that
without touching the production build: `mksweep.py` generates a byte-identical copy of
upstream's file with `LA_W/LA_N/LA_G` macros, `build_sweep.py` compiles it with the
production build's own flags and **links it against `build-scratch`'s import libs**, so
every variant runs the same `llama.dll` / `ggml-hip.dll` as the production binaries
(artifacts in `bin\lookahead_w*_n*_g*.exe`, sources in `sweep\`).

Also note the CLI moved: `--draft-max` is **removed** in this revision; lookup needs
`--spec-draft-n-max N` (this cost me one failed run).

## 2. Measurement discipline

* Every number below was taken **inside one GPU-lock hold**, interleaved in one window
  (lock line in the report: `decode-lookahead 22:49:02 12` for block 1,
  `decode-lookahead 22:57:35 12` for block 2; released at 22:49:29 / 22:59:12, no
  renewal). Lock was `free` again afterwards; no stray processes left.
* `ROCBLAS_TENSILE_LIBPATH=F:\rocm\tensile-tuned` **was set** (tuned pack active) and
  `PATH` began with `bin\rocblas.stock` — same environment `run-hip.cmd` builds.
* The baseline was re-measured **in the same block** as the candidates:
  `tg128 = 143.15 ± 2.61` at 22:57:37, and plain greedy decode on the same prompt
  20 s later. No "yesterday's number".
* CPU was idle before the block (11 %); the llama processes own the card while running.
* All runs: greedy (`--temp 0 --top-k 0 --top-p 1 --min-p 0 --repeat-penalty 1
  --dry-multiplier 0 --xtc-probability 0`), `--ignore-eos`, `-c 2048`, `-ngl 99`,
  `-fa 0`, `-n 128`, same prompt file for baseline and candidate.
* These are **single runs**, not quiet_gate pairs with a CI: the differences are 30–90 %,
  i.e. 30–100x the ±2 % run-to-run spread visible in the two plain runs
  (136.5 / 135.3), so the verdict is robust — but I have not published a CI and did not
  claim a ratio below 5 %.
* Prompts (`prompts\`): `prose.txt` = 208 tokens of ordinary narrative prose;
  `code.txt` = 245 tokens of a repetitive Python dict-builder (the "repeats structure"
  case). Generation continues the text freely.

## 3. Baseline

```
llama-bench -m gemma-2b-it.Q4_K_M.gguf -ngl 99 -fa 0 -p 0 -n 128 -r 3
  gemma 2B Q4_K - Medium | 1.39 GiB | 2.51 B | ROCm | 99 | fa 0 | tg128 | 142.70 ± 2.33   (22:49:03)
                                                                        | 143.15 ± 2.61   (22:57:37)
```
Both match the 143 tok/s stated in the brief, so the environment is the expected one.
Batched `-p 0 -n 128`: 143.1 tok/s ↔ 213 GB/s of the measured 421 GB/s ceiling, i.e. the
~51 % that makes decode the target in the first place.

Plain greedy decode of the two prompts, reported by `llama-completion` (decode-only
`eval time`, 127 tokens): **prose 136.5 / 135.3 tok/s**, **code 131.1 / 135.8 tok/s**.
`llama-completion` generates one token fewer than asked (`-n 128` → 127 runs);
lookahead/lookup generate 129. The token-count difference is stated everywhere below
rather than silently normalised.

## 4. Lookahead: the W/N/G sweep

Same prompt, same 128 requested tokens, one run each, in one lock hold. `tok/step`,
`batch tok/step` and `ms/step` are derived from the binary's own counters
(`decoded` t/s, `n_accept`, and the `prompt eval time = X ms / Y tokens` line, which for
this example counts the *batched decode* tokens; steps = 129 − n_accept).

| W | N | G | batch tok/step | ms/step | tok/step | **tok/s** | vs plain 136.5 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **2** | **1** | 2.8 | 13.1 | 1.09 | **85.2** | 0.62x |
| 2 | 3 | 2 | 8.0 | 30.9 | 1.23 | 50.7 | 0.37x |
| 2 | 4 | 2 | 11.2 | 36.3 | 1.36 | 45.0 | 0.33x |
| 3 | 4 | 3 | 15.4 | 42.4 | 1.40 | 39.5 | 0.29x |
| 4 | 5 | 4 | 24.8 | 48.0 | 1.43 | 34.0 | 0.25x |
| 8 | 5 | 8 | 45.7 | 72.8 | 1.45 | 20.3 | 0.15x |
| 15 | 5 | 15 (stock) | 82.4 | 122.6 | 1.54 | 12.3 | 0.09x |

Stock was reproduced twice in different blocks: 12.34 (22:49, n_accept 45/129) and 12.32
(22:58) — the method is deterministic enough to quote to 2 digits.

Code prompt, stock config: **15.0 tok/s** (0.11x of 131.1) — marginally better than prose
because the n-grams hit slightly more often, nowhere near competitive.

**Why it can't win — the numbers say it directly.** Lookahead's batch is
`1 + g_cur·(N−1) + (W−1) + (N−2)·W` tokens, and each step can promote at most `N` tokens
(one per Jacobi level). The measured reality is worse than the bound: accepted tokens per
step is essentially flat at **1.1–1.5 regardless of W/N/G**, while the batch the card has
to chew through grows from 2.8 to 82 tokens and the step from 13 to 123 ms. To match
7.33 ms/token (136.5 tok/s) the smallest config would need ~1.8 tokens per 13 ms step and
delivers 1.09. Bigger windows buy +0.4 tokens/step and pay +110 ms/step. The parameter
with the *most* leverage is therefore the one the paper tunes *up* — and here it must go
to its minimum. 85.2 tok/s at W=1/N=2/G=1 is not a tuning artefact: at that point the
method has degenerated to almost-plain decode (2.8 batch tokens/step) and still loses
because the batched matmul + 3-sequence KV path is slower per token than MMVQ at batch 1.

## 5. Lookup: the two-prompt honesty check

`llama-lookup.exe --spec-draft-n-max 8`, greedy, one fresh dynamic cache per run
(a warm `-lcd` file would have made later runs silently faster). No static cache was
built with `llama-lookup-create` (see §7).

| prompt | accept | tok/step | batch tok/step | ms/step | **tok/s** | plain, same prompt | ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| prose (ordinary) | 20.2 % | 1.25 | 3.4 | 14.0 | **96.3** | 136.3 | 0.71x |
| code (repetitive dict builder) | 27.7 % | 1.65 | 5.8 | 21.4 | **93.0** | 135.8 | 0.68x |

As expected, lookup gets more than twice the acceptance on the repetitive text
(27.7 % vs 20.2 %, 51 vs 26 accepted tokens) and converts exactly none of it into time:
the step cost rises with the batch faster than the accepted count. Break-even here needs
**≥ 2.2 accepted tokens per step** at its measured 14 ms step; the best observed is 1.65.
Both results are far from the 136 tok/s baseline and close to each other — lookup's
advantage on repetitive text is real in *acceptance* and invisible in *throughput* at
`draft-max 8`, because drafting also costs CPU (`t_draft` is inside the loop).

Honest framing: prompt-lookup is not useless in principle, but on this card it is
buying ~1.25–1.65 tokens per batched step for ~2–3x the cost of just decoding them one at
a time.

## 6. Is the output identical to greedy? (lossless check)

Plain greedy is deterministic here: two `llama-completion` runs of the prose prompt are
byte-identical (609 chars), so the reference is trustworthy.

**Lookahead, prose (129 tokens, compared to the plain run in the same block):**

| config | result |
|---|---|
| W2 N4 G2 | **byte-identical to greedy** (622 chars) |
| W1 N2 G1, W3 N4 G3, W4 N5 G4, W8 N5 G8, W15 N5 G15 | identical to **each other** for 524–631 chars, but diverge from plain at **one** character position (char 275: `…hope and solitude for the village.` vs `…hope and solitude in a sea of darkness.`) |
| W2 N3 G2 | diverges from everything at char 59 |

**Lookup, code prompt:** diverges from plain at char 19
(`    build_registry()` vs `    registry = build_registry()`) — and then agrees with the
**lookahead** output for 334 of 339 characters.

That last row is the useful evidence. Two completely different speculation algorithms
(different drafters, different batch shapes) agree with each other but both differ from
single-token greedy at the same early point; five lookahead configs with batch sizes from
2.8 to 82 agree with each other while differing from greedy at the same character. The
speculation *logic* is lossless by construction (every printed token is sampled from the
target model at its own position, and a draft is only kept while it matches), so the
honest reading is: **the algorithm is lossless, the implementation is not bit-exact** —
batched decode (`mul_mat` with ncols_dst > 1, the MMQ/hipBLAS path) produces slightly
different logits than batch-1 MMVQ, and at a near-tie that flips the argmax.

Consequence for a daily driver: you do **not** get bit-identical greedy output, only
equivalent-quality output. One config (W2N4G2) happened to reproduce 129 tokens exactly,
which shows it is a knife-edge thing, not a systematic corruption. If exact reproduction
matters, that is a real (if small) cost — and it is a property of the *batched kernel*,
so the `decode_bw`/`mmq` work will keep moving it.

I did not prove the flip is a near-tie (that needs the top-2 logits at the divergence
point); the cross-algorithm agreement above is the strongest evidence I have.

## 7. Memory cost, `-fa 1`, quantised KV — and what is still unverified

Memory: `1.39 GiB` of weights plus a **unified** KV cache (`kv_unified = true` is forced
by lookahead), so the 31 sequences do **not** multiply the cache; at `-c 2048` the cache
is one shared pool and both methods ran inside 8 GB with no allocation failure. Lookahead
does set `n_seq_max = W+G+1` (31 stock, 9 at W2N4G2, 3 at W1N2G1) and copies the whole
sequence state per step (`llama_memory_seq_cp` over 30 sequences). I could **not** read
the buffer breakdown: this build logs `load time`/`prompt eval time` but not the
`KV cache size`/`model buffer size` lines at default verbosity, and I would not quote a
made-up number.

Not verified (session stopped by the machine owner; nothing above depends on these):

1. **`-fa 1`** with lookahead or lookup — untested. (Note lookahead's `kv_unified` +
   31-sequence batches are the configuration most likely to fall back off FA.)
2. **Quantised KV** (`-ctk q8_0 -ctv q8_0`) with either method — untested.
3. **`lookup --spec-draft-n-max` sweep** (2/4/8/16/32) and `llama-lookup-create` static
   cache (`-lcs`) / persistent `-lcd`: only `draft-max 8` was measured. This is the one
   place a win is still conceivable: on literally-repeated output (asking the model to
   echo a long block, JSON/table generation, agent transcripts that re-read their own
   context) the accepted tokens per step can exceed 2.2, which is lookup's break-even at
   today's step cost. Cheap to test: same script, `--draft-max 32`, plus a
   "repeat this text" prompt.
4. VRAM measured with an external counter (same reason as above).
5. A `quiet_gate` paired A/B with a CI for the best candidates (30–90 % effects make this
   cosmetic, but the protocol asks for it and I did not get there).
6. The modern in-tree replacement for these examples — this revision has
   `--spec-ngram-simple-*` / `--spec-ngram-map-k-*` args inside `llama-completion`, i.e.
   the same prompt-lookup idea without a separate binary. Untested; if lookup is ever
   revisited, test that instead of `llama-lookup.exe`.

## 8. Recommendation

**Do not enable either method.** Concretely:

* **Lookahead: no, in any configuration, on any text.** The best of seven (W/N/G) points
  is 0.62x of plain decode, it degrades monotonically with window size, and the mechanism
  is understood: ~1.5 tokens/step at 13–123 ms/step can never beat 1 token per 7.3 ms.
  Stock settings are 11x slower than plain decode — if anyone ever wants to reproduce a
  lookahead number on this box, use W=1/N=2/G=1 and expect 85 tok/s, not the paper's.
* **Lookup: no at `draft-max 8`** (0.71x prose, 0.68x code). It is the better of the two
  and it is the only one with an untested upside (long literal repetitions, bigger
  draft budget). Worth one 10-minute experiment tomorrow, not worth shipping today.
* The lossless claim does not survive contact with this GPU: both methods shift the
  output at near-ties because batched decode ≠ batch-1 decode numerically. Quality is
  fine, bit-exactness is not.
* For decode on gfx1010 the traffic is still the lever: 213 of 421 GB/s means a
  bandwidth/occupancy fix is worth up to 2x on *every* token, while speculation has to
  fight an amortisation curve that is 2–11x against it. Spend the day on the kernel.

## 9. Artifacts

```
bench\decode_lookahead\
  REPORT.md                 this file
  ab_side.py                one measurement side (plain | lookahead | lookup), parses tok/s,
                            writes logs\<tag>.{log,json,gen.txt}, prints a llama-bench-shaped
                            "tg128 = X ± 0" line for bench/quiet_gate.py
  sweep.py                  serial driver, compares each run's text to the plain reference
  summarize.py              rebuilds the tables/divergence analysis from logs\
  lock.py                   GPU lock acquire/check/release (never renews in place)
  mksweep.py, build_sweep.py  build W/N/G variants of examples/lookahead against the
                            production DLLs (production build untouched)
  block1.ps1, block2.ps1    the two measurement blocks as run
  prompts\prose.txt, code.txt
  logs\block1-224903.txt, block2-225737.txt   full run logs
  logs\sweep-prose-225737.json, sweep-code-225737.json,
  logs\sweep-lookup-prose-225737.json, sweep-lookup-code-225737.json
  logs\<tag>.log / .json / .gen.txt          per-run raw output + generated text
  bin\lookahead_w{1,2,3,4,8}_n*_g*.exe       sweep binaries (relinked, no embedded manifest)
  sweep\lookahead_wng.cpp                    generated copy of upstream's example
```

Reproduce the headline numbers: take the lock, then

```
cd D:\Ai_Progs\Zluda\bench\decode_lookahead
py -3.11 sweep.py --prompt prompts\prose.txt --n 128 --run plain --run "lookahead:bin/lookahead_w1_n2_g1.exe"
py -3.11 sweep.py --prompt prompts\prose.txt --n 128 --run plain --run lookup
```
