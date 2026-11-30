# Q4_K/Q6_K MMVQ tuning on gfx1010 (RX 5700 XT) — final results

Host: 2026-11-30, 19:05–19:37 MSK. GPU lock held by `mmvq-tune`, released at the end.
Model: `D:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf`
Build: `D:\Ai_Progs\llama.cpp\build-scratch` (native HIP, gfx1010, `ninja ggml-hip`, ~50 s per rebuild)
Flags: `-ngl 99 -fa 0 -p 512 -n 128`, `llama-bench`, 2 independent invocations per candidate.
PATH: `D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;<build>\bin;...`

Weight mix of this GGUF (parsed from the GGUF header, `gguf_types.py`):
Q4_K = 2199.4 M params (token_embd/lm_head 2048x256000, ffn_gate/up 2048x16384, attn_q/output 2048x2048,
9 of 18 ffn_down 16384x2048), Q6_K = 306.7 M params (9 of 18 ffn_down 16384x2048 + 9 attn_v 2048x256).
So `lm_head` is **Q4_K**, not Q6_K; Q6_K is almost entirely `ffn_down` (K=16384).

## Protocol note: thermal drift is real and it is larger than the effects measured

Same binary, same config, `llama-bench tg128`:

| time | tg128 |
|---|---|
| 19:05 (probe, cold) | 142.46 / 142.26 |
| 19:08 (base, -r 3) | 143.48 / 144.09 |
| 19:21–19:23 (base, -r 5) | 139.91 / 139.94 / 140.51 |
| 19:26 (base, final, -r 2) | 138.98 / 139.92 / 139.15 |
| 19:34 (after 180 s idle) | 139.86 / 141.16 / 141.06 |

Within-run sd reported by llama-bench: 1.4–3.6 %. So: session drift ≈ 3 %, within-window noise ≈ 1 %.
Every candidate below was measured with the identical protocol (50 s build = GPU idle, then two
`llama-bench -r 3` invocations), but the sweep ran sequentially, so **late candidates are penalized
by ~1–2 %**. Where a same-window baseline exists it is given explicitly.

## 1. Sweep (Q4_K/Q5_K and Q6_K set to the same (nw, rows))

| (nw, rows) | tg128 run1 | tg128 run2 | mean | vs 143.70 | pp512 (run1 / run2) |
|---|---|---|---|---|---|
| **(1, 2) — base** | **143.48** | **144.09** | **143.79** | **+0.06 %** | 817.3 / 814.0 |
| (1, 4) | 137.20 | 137.28 | 137.24 | −4.5 % | 817.4 / 818.8 |
| (2, 4) | 139.32 | 138.57 | 138.95 | −3.3 % | 815.3 / 814.1 |
| (2, 2) | 143.30 | 142.88 | 143.09 | −0.4 % | 819.2 / 816.5 |

## 2. Per-type isolation (Q4_K and Q6_K tuned independently)

| Q4_K (nw, rows) | Q6_K (nw, rows) | tg128 run1 / run2 | mean | vs 143.70 | pp512 |
|---|---|---|---|---|---|
| (1, 2) | (1, 1) | 142.79 / 142.05 | 142.42 | −0.9 % | 816.4 / 814.8 |
| (1, 2) | (2, 2) | 140.21 / 140.11 | 140.16 | −2.5 % | 815.7 / 812.6 |
| (1, 2) | (1, 4) | 141.57 / 137.48 | 139.53 | −2.9 % | 818.9 / 812.0 |
| (1, 3) | (1, 2) | 139.32 / 139.54 | 139.43 | −3.0 % | 809.5 / 815.5 |

Q6_K rows = 2 (current) is the best of {1, 2, 4} and nw = 1 is the best of {1, 2}.
Q4_K rows = 2 (current) is the best of {2, 3, 4}; nw = 1 is the best of {1, 2}.

## 3. Same-window A/B, closest rival (3 invocations × -r 5 each, 19:21–19:23)

| config | tg128 samples | mean | spread |
|---|---|---|---|
| (1, 2) / (1, 2) base | 139.91, 139.94, 140.51 | **140.12** | 0.4 % |
| (2, 2) / (2, 2) | 140.24, 139.97, 139.61 | **139.94** | 0.5 % |

Δ = −0.13 % for (2, 2): a tie. Everything else was measurably slower in its own window
((1,4) −4.6 % 1 min after the base sample; (1,3) −0.8 % vs the base measured 1 min later).

## 4. Verdict

* **No candidate beats the current setting (nw=1, rows=2, Q4_K/Q5_K/Q6_K).** The best rivals
  ((2,2) globally, Q6_K (2,2)) tie within noise; rows=3/4 and rows=1 lose 1–4 %.
* Spread of all tested configs is 137–144 tok/s, i.e. the tuning knob in this file is exhausted:
  the rows 1→2 step (+16 % in the standalone replica) is already in, and nothing that is left
  moves tg128 by more than the noise floor of the machine.
* pp512 is flat (803–819, no trend) in every variant — prefill uses MMQ, untouched by this file.

## 5. Correctness (after every variant)

1. `test-backend-ops -o MUL_MAT -p 'type_a=(q4_K|q6_K)'` (vs CPU reference): **242 cases, 206 OK,
   0 FAIL, 36 "not supported"** (`type_b=f16`, unsupported in baseline too) — identical counts for
   every config. Covers mat-vec (`n=1`) with `m` 16…4096, `k` 256…4096.
2. `llama-perplexity -c 512 -b 1 -f ppl_text.txt` (batch 1 → `ncols_dst=1` → this kernel):
   * rows changes (1,4), (1,3), Q6_K (1,1), Q6_K (1,4): **PPL = 2.6694** — bit-identical to base,
   * nw = 2 variants: 2.6750 / 2.6652 (±0.2 %) — expected FP reassociation, the K loop is split
     between two warps and summed in shared memory; not an accuracy regression.
3. Greedy text (`--temp 0 --top-k 1 --seed 42`, 48 tokens, fixed prompt): every config reproduces the
   base prefix `" The capital of France is Paris.\n\nSure, here's a summary of the passage"`.
   The tail is *not* usable as an equality criterion: three runs of the **same** binary stopped at
   different points (98 / 87 / 80 bytes, list stopped after 4 / 3 / 2 items) — the decode path of
   this build is not bit-reproducible run to run, independently of these patches. Hence PPL and
   test-backend-ops are the authoritative checks.

## 6. `nrows_x` dispatch: not worth it

Cost: `calc_nwarps`/`calc_rows_per_block` feed `__launch_bounds__` and register arrays, so a shape
decision must be a *compile-time* tag. That means touching ~8 places:
`calc_nwarps` (480), `calc_rows_per_block` (644), `__launch_bounds__` (722), the kernel's
`constexpr` nwarps/rows (739–740), `calc_launch_params` (1135–1143), `mul_mat_vec_q_switch_fusion`
(1146–1176), the `launch` lambda + tag dispatch (1317–1341), and `should_use_small_k`/
`c_promoted` (1245, 1320–1324); ≈50–70 lines, plus a second kernel instantiation per type
(rebuild 50 s → ~100 s). CUDA can be left bit-identical by collapsing the tag with the arch macro,
but the work is real.

Payoff: `ffn_down` (the shape where the replica liked (8,2)) is 28 % of the bytes streamed per token.
Our direct tests of exactly that tensor family (Q6_K = 9 of the 18 ffn_down tensors, C4/C5/C6 above)
give 0 to −3 %, not +15 %: the replica's ffn_down number does not reproduce end to end.
A +5 % win on those 28 % would be +1.4 % overall, i.e. below the 2 % bar; the measured value is ≤ 0.
**Conclusion: not worth it, do not plumb `nrows_x`.**

## 7. Final source state and revert

The tree is back to exactly the pre-existing patch: `git diff -- ggml/src/ggml-cuda/mmvq.cu` is
byte-identical to `logs/mmvq.patch.txt` (checked after normalising line endings).

* `calc_nwarps`, RDNA1 branch, `case 1:` (line 561) — comment only, returns 1.
* `calc_rows_per_block`, RDNA1 branch (lines 645–666) — own branch; `ncols_dst == 1` returns 2 for
  Q4_K/Q5_K/Q6_K (`small_k` → `nwarps`), `ncols_dst 2..8` → 2; RDNA1 removed from the shared
  GENERIC/GCN/TURING/GB10 condition below it.

Revert in one command:
`Copy-Item D:\Ai_Progs\llama.cpp\ggml\src\ggml-cuda\mmvq.cu.orig D:\Ai_Progs\llama.cpp\ggml\src\ggml-cuda\mmvq.cu`
(clean HEAD) or apply `logs/mmvq.patch.txt` (`git apply -R` to undo the tuning).

Backups of every candidate, all built and measured:
`D:\Ai_Progs\Zluda\bench\q4k_kernel\mmvq.cu.cand_{base,c1_q4_1x4_q6_1x4,c2_q4_2x4_q6_2x4,c3_q4_2x2_q6_2x2,c4_q4_1x2_q6_1x1,c5_q4_1x2_q6_1x4,c6_q4_1x2_q6_2x2,c7_q4_1x3_q6_1x2}`,
final snapshot `mmvq.cu.final_state` (== current file == `mmvq.patch.txt` applied to `mmvq.cu.orig`).

Logs: `logs/sq_<tag>.log` (bench runs, tbo, ppl, gen hash), `logs/ppl_<tag>.log`, `logs/gen_<tag>.txt`,
`logs/ab_*.log` (same-window A/B), `logs/final_verify.log`.
Raw `llama-bench` rows for base are in `logs/sq_base.log` (its RESULT line was truncated by a parser
bug in the first version of the script; the table above uses the raw rows).
