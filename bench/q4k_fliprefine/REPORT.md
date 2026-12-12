# Flip-Refinement for Q4_K — implementation, byte-level proof, measurement

**Verdict up front.** The method is real, it is *format-preserving*, and it is cheap: I built it,
proved byte-for-byte that it rewrites nothing but 4-bit code fields, and measured it on
gemma-2b-it Q4_K_M with stock `llama-perplexity` from `build-scratch`. The result is a
**0.07 – 0.4 % PPL change, and on one held-out corpus it is zero** — an order of magnitude
less than the paper's headline, and not worth shipping for this model. The report's key
prediction is confirmed exactly: **diagonal-only refinement is a perfect no-op** (zero codes
moved, output byte-identical to the input). The off-diagonal Hessian does find real structure
(it cuts the layer-output objective by 12–23 %), but on this model/corpus the quantisation
error is not what limits perplexity, so buying error reduction buys almost no PPL.

---

## 1. What was built

```
bench/q4k_fliprefine/
  flip_refine_q4k.py   driver: tokenise -> Hessians -> refine -> patch -> verify
  q4k.py               Q4_K codec: decode/pack code fields only, dequantise
  gguf_io.py           GGUF reader/patcher (no re-serialisation, no offset changes)
  calib.py             fp32 Gemma-1 reference forward + H = sum x x^T collection
  refine.py            the flip algorithm (MACaQ Algorithm 1, generalised to Q4_K)
  verify_bytes.py      independent byte-level proof
  eval_objective.py    independent ridged/unridged objective evaluation
  check_forward.py     reference-forward validation against llama-perplexity
  run_measure.ps1      one-command refine + PPL runner (takes the GPU lock)
  calib_shakespeare.txt / eval_shakespeare_tail.txt / eval_docs.txt
```

### 1.1 The objective and the exact gain formula

For one linear layer, with rows (output channels) independent:

```
min_{Ŵ}  E = Σ_i ||x||²-weighted error = Σ_i r_i H r_i^T ,  r_i = w_i − ŵ_i ,  H = XᵀX
H_f = H + λ·mean(diag H)·I          λ = 1.0   (paper default, Eq. 6)
```

`H` is accumulated over calibration tokens as a plain sum (`4096` tokens here), so `λ` is
scale-free. A move of one code changes that weight by `Δ = ±d_j`, where `d_j = d·sc[s]` is the
*effective* per-sub-block step already stored in the file (so the step is not a free parameter —
scales are frozen). The exact change of the row objective is `−gain`, with

```
gain(i,j,Δ) = 2·Δ·g_ij − Δ²·(H_f)_jj ,      g_i = (H_f r_i^T)_j
```

**Flip rule** (exactly as implemented):

1. for every active row compute `up = 2·d·g − d²·Hd` and `dn = −2·d·g − d²·Hd` for all `j`
   (`Hd = diag(H_f)`);
2. mask `up` where `code_j = 15`, mask `dn` where `code_j = 0` (masking happens *before* the
   direction is chosen — getting that order wrong was the one real bug found during the build);
3. take `j* = argmax_j max(up_j, dn_j)` per row, i.e. **one flip per output row per sweep**;
4. accept only if `gain > 0`; apply `code[j*] ± 1`, `r[j*] ∓ Δ`, `g ← g − Δ·H_f[:,j*]`
   (incremental, no re-matmul); rows with no positive move leave the active set permanently;
5. repeat up to `K = 128` sweeps.

`Δ` differs per 32-weight sub-block because `sc[s]` differs; within a sub-block it is constant.
A coordinate may be visited again in a later sweep (as in the reference implementation), so the
*net* move on one code can exceed ±1 — every accepted *step* is ±1. With `λ=1` the max net move
observed was 1; with `λ=0`, 15.

### 1.2 Hessians

The forward is a transcription of `llama.cpp/src/models/gemma.cpp` (Gemma 1: 2 norms/layer,
GQA 8:1, `x = emb·√2048`, `q,k ← RoPE(θ=10000)` with **HF half-split rotation**, `q/16`,
`gelu_tanh` gated FFN). It runs in fp32 on the **Q8_0 reference** (`gemma-2b-pure-Q8_0.gguf`,
same checkpoint — `output_norm.weight` is bit-identical), one layer of weights resident at a
time. The forward was validated against stock `llama-perplexity` on the same 4×512-token window:

| window | my fp32 forward | llama-perplexity (Q8_0) |
|---|---|---|
| chunk 0 | 2.6875 | 2.6924 |
| chunks 0–1 | 6.18 | 6.1826 |
| chunks 0–2 | 8.29 | 8.3114 |
| all 4 | **8.3160** | **8.3338** |

0.2 % agreement, which is the residual fp32-vs-Q8_0 numerics. (Two traps found on the way:
the GGUF q/k are *not* permuted, so the rotation is the HF half-split one; and
`llama-perplexity` substitutes BOS at the start of *every* chunk.)

Representations: **full** `K×K` for every `K ≤ 4096` (all attention matrices and ffn_gate/up),
**block-diagonal 256** for `K = 16384` (ffn_down), because a dense 16384² fp32 matrix is 1 GB
per layer. The diagonal arm is the exact diagonal of the same `H`, so both arms share one
calibration pass.

### 1.3 What counts as "the format"

A Q4_K super-block is 144 B: `d` (fp16), `dmin` (fp16), 12 B of packed 6-bit scales/mins,
128 B of codes. The tool decodes only the 128 code bytes, and re-packs only them:

```
code[j] of value v (64c + 32·half + b)  ->  byte 16 + 32c + b ,  nibble = half
value = d·sc[v/32]·q − dmin·m[v/32]
```

`d`, `dmin`, the 12 scale bytes, the tensor type/offset/shape, the metadata and the file size
are never written.

---

## 2. Byte-level proof

Both refined files were checked independently (`verify_bytes.py`), and each was loaded by the
**unmodified** `llama-perplexity` / `llama-bench` from `D:\Ai_Progs\llama.cpp\build-scratch\bin`.

**λ = 1 arm** (`gemma-2b-it.Q4_K_M.flip-full.gguf`, 1 495 095 008 B — same as the input):

```
PASS: header, tensor list, types, shapes, offsets and file size identical
PASS: every refined tensor kept its 16-byte block header   (d, dmin, scales)
PASS: every accepted code move was a +-1 step (max net move 1)
PASS: dequantisation delta is exactly -(delta code)*d*sc where a code moved, 0 elsewhere
59213 of 1675100160 codes moved (0.0035%), 59213 of 942243840 payload bytes differ
PASS: all 59213 differing bytes lie inside refined tensor payloads
PASS: inside every payload, bytes 0..15 of each block are untouched
```

**λ = 0 arm** (aggressive variant): 648 255 of 1 675 100 160 codes moved (0.0387 %),
647 734 bytes differ, max net move 15, every check above still PASS.

**Diagonal arm**: `0` codes moved, `0` bytes differ — the output file is bit-identical to the
input. Its PPL is 8.3105 by construction, and it was measured anyway (it does).

`llama-bench -m ...flip-full.gguf -ngl 99 -p 512 -n 32` runs and returns a number, and decode
speed is unchanged: `tg64` **138.95 ± 3.42** (base) vs **141.52 ± 2.49** (refined), same window,
`-fa 0`. So the file loads in the unmodified binaries and the code changes cost nothing at
runtime (they cannot — they are just different nibbles).

---

## 3. Perplexity

`llama-perplexity -c 512 -b 512 --chunks 16 -ngl 99`, fallback (untuned) rocBLAS Tensile pack,
i.e. exactly the environment the 8.3105 anchor was measured in. GPU lock held per block,
released after; log lines quoted below.

| corpus (scored tokens) | base | diag | full H, λ=1 | full H, λ=0 |
|---|---|---|---|---|
| `bench\q4k_kernel\ppl_text.txt` (1 020) | **8.3105** ±1.009 | **8.3105** | **8.2988** ±1.008 (−0.141 %) | **8.2776** ±1.006 (−0.396 %) |
| held-out Shakespeare tail (8 160) | 68.0918 ±4.434 | 68.0918 | 68.0295 ±4.427 (−0.092 %) | 68.1018 ±4.436 (**+0.015 %**) |
| llama.cpp `docs\*.md` (8 160) | 18.6678 ±1.207 | — | 18.6555 ±1.206 (−0.066 %) | 18.6565 ±1.207 (−0.061 %) |

Reading of the table:

* **The diagonal arm is a no-op, exactly as the study predicted.** Not "small" — zero. Every one
  of 4.2 M codes per tensor is already at the level `make_qkx2_quants` chose, so a diagonal
  metric has no improving ±1 move to make. This is the cheapest confirmation of §5.1 of
  `MACAQ.md` we could have asked for.
* **The full Hessian does something, but only just.** The gain is monotone in aggression on
  `ppl_text` (−0.14 % → −0.40 % as λ goes 1 → 0), which is a reassuring dose–response, but it
  does not reproduce on the held-out Shakespeare tail (λ=0 is +0.015 % there) and it is ~0.07 %
  on technical docs. Geomean over the three corpora: **−0.10 % (λ=1)**, −0.15 % (λ=0) with a
  sign flip on one corpus.
* **The ceiling explains why.** On the same 4-chunk window the Q8_0 reference scores
  **8.3338**, i.e. *higher* than the Q4_K_M file (8.3105). At 4.5 bpw on a 2 B model this
  corpus, Q4_K quantisation error is not a PPL-limiting term — so no format-preserving code
  fix can win more than ≈0.3 % here. We measured 0.1 % of that. This is not a failure of the
  implementation; it is the headroom.

### 3.1 The objective it actually optimises

Independent recomputation from the files (`eval_objective.py`), summed over all 108 tensors,
1.675 G weights:

| arm | unridged Σ r H rᵀ | ridged (λ=1) Σ r H_f rᵀ |
|---|---|---|
| base | 4.0382e4 | 8.0797e4 |
| λ=1 | 3.5626e4 (**−11.78 %**) | 7.8609e4 (**−2.71 %**) |
| λ=0 | 3.1125e4 (**−22.92 %**) | n/a (different objective) |

Two things follow. (a) The algorithm works: it removes 12 % (λ=1) / 23 % (λ=0) of the
Hessian-weighted layer-output error, with 0.0035 % / 0.039 % of the codes touched. (b) The
ridge is *binding* — the paper's λ=1 leaves more than half the achievable objective reduction
on the table, and the ridged metric hides that (2.7 % vs 11.8 %). For Q4_K, where a code step
is roughly the size of the weight error, λ is a real tuning knob, not a formality.

Per-tensor detail is in `stats_full.json` / `stats_r0.json` (`loss_before/after`, `flips`,
`seconds`). Examples (λ=1): `blk.0.attn_output` 1082 flips → −23.2 %; `blk.17.ffn_gate`
3342 flips → −6.4 %; late layers gain more than early ones.

### 3.2 Block-diagonal is *worthless* here — a concrete finding

Every `ffn_down` tensor (K = 16384, refined against block-diagonal 256) produced **0 flips**
(a handful: 1, 5, 14). The useful coupling is long-range (across 256-blocks inside a 2048-wide
row), not inside the super-block that shares `d/dmin`. So the cheap "block-diagonal Hessian"
recipe in the brief does **not** reproduce the full-Hessian effect: with block-256 everywhere
the refinement would have been a no-op on 15 % of the weight bytes and much weaker elsewhere.

---

## 4. Cost

Measured on this box (8 CPU threads, torch CPU fp32), gemma-2b (18 layers, hidden 2048,
ffn 16384, 1.675 G Q4_K weights):

| stage | time | memory |
|---|---|---|
| calibration forward + Hessian, 4 096 tokens | **65 s** (63 tokens/s) | 1.21 GB Hessians (67.1 MB/layer) |
| refine λ=1, 108 tensors | **113 s** | ≤0.5 GB transient |
| refine λ=0, 108 tensors | 182 s | ≤0.5 GB transient |
| copy + patch 1.4 GB (HDD) | 12 s | — |
| full-file byte verification | ~60 s | — |
| **end-to-end** | **≈ 4.8 min** | |

Hessian memory is the real constraint, and it is the thing the brief asked about:

* full `H` for `K = 2048` is 16 MB; a transformer block needs three of them plus one
  block-diagonal for the wide FFN → **67 MB/layer**, i.e. **1.2 GB for gemma-2b**;
* `K = 4096` (7 B class): 67 MB per matrix → ~210 MB/layer → **6.8 GB for 32 layers**;
* `K = 16384` dense would be 1 GB *per layer* — that is why the wide projections must be
  block-diagonal, or the Hessians must be streamed one layer at a time (which is the right
  design for a real tool: build `H` for layer `l`, refine layer `l`, free it).

Refine cost scales as `m·n·K_sweeps` element-operations (2.2e9 weights × 128 ≈ 3e11 for a 2 B
model); at ~2 min for 2 B on CPU, a 7 B model is ~10 min. The Hessian forward is ~6× per
parameter.

**Does it scale to Qwen4-35B-A3B (hidden 2048/4096)?** Time, yes; RAM, only if streamed.
The dense-Hessian footprint per matrix is `K²·4` B: 16 MB at `K=2048`, 67 MB at `K=4096`,
1.07 GB at `K=16384`. Per transformer block you need three (qkv in, attn out, ffn in) plus the
wide FFN. Concretely:

| model | per-layer `H` | all layers | note |
|---|---|---|---|
| gemma-2b (2048, ffn 16384) | 67 MB | **1.2 GB** | measured |
| 7–9 B dense (4096, ffn 11008–14336) | ~210 MB | **~6.8 GB** (32–36 layers) | needs streaming or block-diag on the FFN |
| Qwen4-35B-A3B (4096, ffn 14336, 256 experts) | ~210 MB/attention block; **per-expert FFN must be sampled or block-diagonal** | 1–2 GB for the attention part, tens of GB if every expert is kept | refine one expert's `ffn_*` at a time, or restrict to the top-k-routed experts |

The forward pass is the real cost there: gemma-2b ran at 63 tokens/s on 8 CPU threads, so 4 096
tokens took 65 s; a 35 B MoE is ~15× the work → **~15–20 min per calibration pass** on this CPU
(and it needs a torch implementation of the MoE routing, which is the part this tool does not
have). Refinement itself is proportional to weights × sweeps: the 1.675 G weights of gemma took
113 s, so a 35 B model is roughly 20–25× that, i.e. **40–60 min per arm**, one layer resident at
a time. Nothing here is fundamentally blocked; it is an overnight CPU job for a model that size,
not a 5-minute one.

---

## 5. Verdict

**Would I ship it into our quantiser? No — not on the strength of these numbers.**

* It is **format-safe and cheap**: 5 minutes and 1.2 GB for gemma-2b, output loads in stock
  llama.cpp, only 4-bit codes touched, proven at byte level. As a *mechanism* it works.
* It is **not worth it at this bit rate / model size**: the measured effect is 0.07–0.4 % PPL,
  inconsistent across corpora, against a hard ceiling of ~0.3 % set by the Q4_K-vs-Q8_0 gap on
  this model. The paper's 15 % is a **KL** improvement on a 35 B MoE where the quantisation
  error is a much larger share of total error — that does not transfer to PPL on a 2 B model
  that is already indistinguishable from its own Q8_0 reference.
* **Diagonal-only is provably pointless** (0 flips, byte-identical file). Any future attempt
  must collect a real per-layer `H`; an imatrix file alone would buy literally nothing.
* If it were ever revisited, the two things that would change the answer are (a) a model/bit
  rate where quantisation error dominates the PPL gap to fp16 — e.g. a 7–9 B at Q4_K or a
  larger model at Q3_K — and (b) `λ ≈ 0` or per-channel ridge scaling, since λ=1 discards half
  the achievable objective reduction.
* Also worth noting for any future integration: the win, such as it is, lives entirely in the
  **full** Hessian. Block-diagonal 256 is inert on the wide projections, and a 4096-wide dense
  Hessian is 67 MB/layer — so the tool must stream layer by layer.

---

## 6. Reproduction

```powershell
# one command: refine (full + diagonal), then PPL on two corpora (takes the GPU lock itself)
powershell -File D:\Ai_Progs\Zluda\bench\q4k_fliprefine\run_measure.ps1

# or by hand
$W = "D:\Ai_Progs\Zluda\bench\q4k_fliprefine"
python $W\flip_refine_q4k.py `
  --model  D:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf `
  --target D:\models_llm\tmp_q\gemma-2b-pure-Q8_0.gguf `
  --calib  $W\calib_shakespeare.txt --out $W\refined.gguf `
  --hess full --seq-len 512 --max-tokens 4096 --iters 128 --save-hess $W\_hess_full.npz

python $W\verify_bytes.py --base <input>.gguf --refined <output>.gguf --stats stats_full.json
python $W\eval_objective.py --base <input>.gguf --refined <output>.gguf `
  --target <Q8_0>.gguf --hess _hess_full.npz --stats stats_full.json
```

PPL (GPU lock required, fallback Tensile so the route matches the 8.3105 anchor):

```powershell
set ROCBLAS_TENSILE_LIBPATH=
llama-perplexity -m <file> -f bench\q4k_kernel\ppl_text.txt -c 512 -b 512 --chunks 16 -ngl 99
```

### Caveats, stated plainly

1. **Calibration domain**: 4 096 tokens of Shakespeare, evaluation on llama.cpp text. The
   domain mismatch biases *against* a gain; the technical-docs corpus is in-domain and shows
   −0.07 %, so the mismatch is not hiding a 1 % effect.
2. **Target weights** are a Q8_0 quantisation of the same checkpoint, not fp16. Its own error is
   ~0.3 % of the Q4_K error (relative L2 0.0006 vs 0.0061), so `r` is 99.5 % real; it also means
   the refinement can only chase a Q8_0 target, not the true fp16 weights.
3. **Only Q4_K tensors were refined**: 1.675 G of the 1.98 G transformer weights (the other
   306 M are Q6_K in `ffn_down`/`attn_v` and were left alone), and `token_embd`/`lm_head`
   (524 M, also Q4_K) was deliberately skipped. Q6_K would add a codec, not a new argument.
4. The PPL table's ± values are the corpus's own sampling error, not run-to-run noise: the runs
   are deterministic, so a 0.07 % difference is a real difference *on that corpus* and still a
   weak estimate for other text.
5. No larger model was attempted: the only checkpoint on disk that has both a Q4_K quantisation
   and a same-source high-precision reference is gemma-2b. A 9 B Q4_K_M exists
   (`OmniCoder-9B`, `Qwythos-9B`) but with no fp16/Q8_0 reference there is nothing to refine
   *towards*, and the ceiling argument (Q4_K_M ≈ its own Q8_0 in PPL) is not size-specific.
