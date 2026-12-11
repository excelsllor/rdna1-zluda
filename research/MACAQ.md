# MACaQ (arXiv 2611.10649 v2) — assessment for gfx1010 / llama.cpp-HIP / ComfyUI

Read-only study. No benchmarks run, no models downloaded, no code touched.
Primary sources: the paper (§ links below) and the public repo `huawei-csl/MACaQ` @ `main`
(files cited by exact path). Everything about our side is from the brief, not re-measured.

**Bottom line up front.** MACaQ's *inference* contribution (W4A4 MXFP4 with online
block-Hadamard) is **not usable and not desirable** on an RX 5700 XT: it exists to feed 4-bit
tensor cores that gfx1010 does not have, and its 4-bit E2M1 grid is *coarser* than our
Q4_K_T's 16 levels. Its *quantizer* contribution (Flip-Refinement) is **genuinely worth
stealing**: it is format-preserving, needs no inference kernel, runs on CPU, and the
authors' own released numbers show a 15% KL improvement at identical file size on a
Q4_K_XL GGUF that loads in stock llama.cpp.

---

## 1. The method, precisely

### 1.1 Problem it solves

Per-linear-layer weight reconstruction, GPTQ-style
([§2.1](https://arxiv.org/html/2611.10649v2#Sx2.SSx1), Eq. 1–2):

```
min_{Ŵ} || X Wᵀ − X Ŵᵀ ||²_F = Σ_i r_i H r_iᵀ ,   H = XᵀX ,  r_i = w_i − ŵ_i
```

`H` is the layer-input Hessian, shared by all output rows. Every decision below is confined
to one linear layer — no neighbouring layer is modified. That layer-locality is the paper's
actual thesis.

### 1.2 What MXFP4 is here

OCP MXFP4 exactly ([§2.1](https://arxiv.org/html/2611.10649v2#Sx2.SSx1)):

- block size **B = 32**;
- one **E8M0** scale per block (8 exponent bits, **no mantissa** — a pure power of two);
- each element a 4-bit **E2M1** code: 1 sign, 2 exponent, 1 mantissa.
  That is only **8 magnitudes** per block: `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`.

No zero-point, no per-block min. Confirmed at inference by the kernel
(`vllm/triton_mxfp4_dense.py`, `make_hadamard`/`_rot_scale_quant_kernel`: E2M1 thresholds at
0.25/0.75/1.25/1.75/2.5/3.5/5.0 and `e8m0 = floor(log2(amax)) − 2`), and by the vendored GEMM
call `flashinfer.mm_fp4(..., block_size=32, use_nvfp4=False, backend="cudnn")`
(`vllm/cudnn_mxfp4_dense.py`). Appendix B.2 of the paper is titled "OCP MXFP4 compliance".

*Relevant to us:* MXFP4 is a **low-quality** 4-bit format by our standards. Our Q4_K is 4-bit
codes with a 6-bit scale **and a 6-bit min** per 32-weight sub-block (super-block 256), i.e.
16 levels addressing an arbitrary affine interval. MXFP4 gives 8 levels on a power-of-two
interval. Trading Q4_K for MXFP4 would be a quality downgrade even if it were free.

### 1.3 The two online transforms

Per-channel scale `D = Diag(t)` **then** block-Hadamard `B`; both absorbed into weights
offline ([§2.2](https://arxiv.org/html/2611.10649v2#Sx2.SSx2),
[§2.3](https://arxiv.org/html/2611.10649v2#Sx2.SSx3), Eq. 3, 11):

```
x' = (x ⊙ t) B        W' = (W ⊘ t) B        (B orthogonal ⇒ x'W'ᵀ = xWᵀ)
H' = Bᵀ D H D B
```

Order matters and the paper is explicit about why: the per-channel importance weighting must
happen in the **unrotated** domain, so scale first, rotate second.

**Scale** (Eq. 9), closed form, no search:

```
t_j = (σ_j^W)^α / (rms_j^x)^{1−α} ,   rms_j^x = sqrt(H_jj / N) ,   α = 0.75
```

`σ_j^W` = std of weight column j; `rms_j^x` falls straight out of the Hessian diagonal, so no
extra calibration pass. Clamped to a finite range for numerical stability. α chosen on a
wikitext-2-train subset of Llama-3-8B.

**Block-Hadamard**: `B` is block-diagonal with **32×32 blocks along the input-channel axis**,
each block a normalised Sylvester Hadamard (`make_hadamard` in `vllm/triton_mxfp4_dense.py`:
`(-1)^popcount(i&j) / sqrt(b)`). Block size 32 was chosen to *equal the MXFP4 block size*, so
an outlying channel's energy is spread only inside one independently-scaled block — it does
not leak across block boundaries and make several scales bad at once. Cost is
`O(n log2 B)` adds per token, `Tn log2 B` per layer.

At inference the transform is computed **online for every linear layer**, not propagated.
That is the deliberate trade: ~2% overhead instead of cross-layer absorption engineering.

### 1.4 Hessian-weighted exponent selection

Before touching individual codes, each (row, block) screens three candidate block exponents —
offsets `{+1, 0, −1}` around the exponent implied by the block max — and picks the one
minimising the **diagonal**-weighted error (Eq. 12):

```
E_{i,B}(e) = Σ_{j∈B} (H_f)_jj · (W'_ij − Ŵ'_ij(e))²
```

The winning exponent is then **frozen** for the rest of the layer — Flip-Refinement may not
change scales. This matters for reuse: it is close to what llama.cpp's `make_qkx2_quants`
already does with imatrix weights.

Ridge regularisation used by both this step and the flips (Eq. 6):
`H_f = H' + λ·mean(diag(H'))·I`, **λ = 1.0**.

### 1.5 Flip-Refinement (the part worth having)

Start from round-to-nearest; then greedy coordinate descent over *individual FP4 codes*,
moving one code at a time to an **adjacent representable E2M1 level**
([§2.5](https://arxiv.org/html/2611.10649v2#Sx2.SSx5), Algorithm 1). For row `i`, with
`g_i = H_f r_iᵀ`, a change `Δ` to one weight changes the row objective by

```
gain(i,j,Δ) = 2Δ·g_ij − Δ²·(H_f)_jj          (accept iff gain > 0)
g_i ← g_i − Δ·(H_f)[:,j]                     (incremental, no re-matmul)
```

Per iteration: evaluate both adjacent levels of every code, take **one** flip per output row
(rows are independent → embarrassingly parallel), re-evaluate. Rows with no positive-gain move
leave the active set permanently. `K` = max accepted flips per row. Because E2M1 is
non-uniform, `Δ` depends on current code, direction and the (fixed) block scale.

**What it optimises:** the *ridge-regularised full-Hessian* layer output error — i.e. it lets
quantisation error in one channel cancel against error in another. Not a per-weight error.

**What it costs at quantisation time:** the only heavy operations are (a) the initial
`g = H_f rᵀ` for all `m` rows — one `m×n` by `n×n` product — and (b) `K` flips × `O(n)` each per
row. So ≈ `m·n²` flops per layer, once, plus `m·K·n`. There is no second-order bookkeeping and
no per-weight solve; that is why it is ~11× faster than GPTQ-family baselines. The authors'
own reference points: quality plateaus at ~2×10⁶ calibration tokens and `K = 512`; the paper's
comparison runs use `K = 128` and 2×10⁵ tokens ≈ **150 s for Llama-3-8B**
([§2.8](https://arxiv.org/html/2611.10649v2#Sx2.SSx8)). The repeated step is `torch.compile`d
and the compilation is amortised across same-shaped layers.

### 1.6 Calibration data

Forward hooks accumulate `H_ℓ = Σ_k Xᵀ_k X_k` per linear layer over chunks of a calibration
corpus ([§2.7](https://arxiv.org/html/2611.10649v2#Sx2.SSx7)). Only the layer being processed
must be resident on the device; the rest of the model stays in host memory.

- Paper: WikiText-2 **train** split as calibration; perplexity evaluated on WikiText-2 (in
  distribution) and C4 (out of distribution), context 2048.
- llama.cpp path (`llamacpp/macaq.py refine`, defaults): **131,072 calibration tokens**, 64
  refinement iterations, `--context 512`, `--ubatch 128`, `--chunks 256`, ridge 1.0,
  128 sampled rows per expert, 32 GiB sample budget. Plain UTF-8 text; `--parse-special` for
  chat/tool-call markers. Calibration text must be disjoint from evaluation text.

---

## 2. What runs at inference time

`y = [ (x ⊙ t) B ]_MXFP4 · [ Ŵ'ᵀ ]_MXFP4` (Eq. 7). Four kernels exist, in two dialects.

**(a) vLLM / PyTorch — OCP MXFP4, W4A4.** `vllm/triton_mxfp4_dense.py`:

- `_rot_scale_quant_kernel` — one launch per layer does `(x·pre_scale)` → 32×32 Hadamard via
  `tl.dot(xs, bh)` in bf16 → RTN to E2M1 by threshold counting → 16 packed bytes + one E8M0 per
  32 elements, optionally written straight into the 128×4 swizzle the vendor GEMM wants.
- `_dense_w4a4_kernel` / `_dense_w4a4_bf16_kernel` — the GEMM is
  `tl.dot_scaled(a, asc, "e2m1", b.T, bsc, "e2m1", acc)`. **This is the load-bearing line:**
  Triton's block-scaled dot lowers to *native* FP4 tensor-core MMA with per-32 scale factors.
  It is not a software dequant. Tiles 16–64 × 64–128 × 256, with a decode-tuned small-M config
  (`_pick_tiles`).
- MoE variants: `vllm/triton_mxfp4_moe.py`, `vllm/triton_mxfp4_moe_decode.py` (grouped GEMM +
  fused small-batch decode path).
- Vendor fast path: `vllm/cudnn_mxfp4_dense.py` → `flashinfer.mm_fp4(..., backend="cudnn")`.
  Guarded by `torch.cuda.get_device_capability()[0] >= 10` — **Blackwell or newer, hard
  requirement**, and `MIN_M = 128` because below that the cuDNN kernel "raises an illegal
  instruction and takes the CUDA context with it". Only 1.65–2.0× over the Triton path at
  M ≥ 512, so it is a prefill optimisation.

**(b) llama.cpp — W4A8 in practice, not W4A4.** `llamacpp/macaq_triton_kernels.py` +
`llamacpp/compile_kernels.py`:

- `_butterfly32` = 5-step in-register Walsh-Hadamard; `--had-block 64` does two 32-point
  butterflies plus one `lo = a+b, hi = a−b` stage (a 64-point WHT).
- Output is packed as **Q8_0** (`_store_q8`: 36-byte block = f16 scale + f16 sum + 32 int8),
  matching llama.cpp's native activation layout. The README says so plainly: "These are weight
  codecs; **activation arithmetic is selected by the runtime**. The fast decode path uses
  native Q8 activations."
- Kernels are compiled ahead of time to raw **cubin** for a CUDA target
  (`GPUTarget('cuda', arch, 32)`), with a pinned Triton **3.6.0**, and loaded by a patched
  llama.cpp through a custom host ABI (`manifest.json`, `.info` files). `--pdl` (programmatic
  dependent launch) needs compute capability ≥ 9.0.

**Hardware the numbers come from.** One GPU: "504 TFLOPS (FP16), 96 GB memory and 1.79 TB/s
memory bandwidth" ([§3](https://arxiv.org/html/2611.10649v2#Sx3)) — a Blackwell-class part.
The 2.3% end-to-end decode overhead is batch 1, context 512, Qwen3-32B. The analytic model
(Eq. 17–18) is `C_online/C_matmul = (log2 B + 1)/(2m) = 3/m` for B = 32, i.e. < 0.3% of
*arithmetic* for m = 1024; measured wall-clock overhead is larger for small layers because
launch and memory traffic dominate there.

**So: the online transform is cheap, and the GEMM is the whole point.** Every speed claim
(up to 3× end-to-end over FP16, 2.33× prefill / 2.58× decode for Qwen3.8-27B in the README)
presupposes 4-bit MMA throughput roughly double fp16. Remove that and the method has no
reason to exist at inference time.

---

## 3. What the code contains and what it needs

**Licence:** Apache-2.0 (`LICENSE`, `NOTICE`); bundled third-party components keep their own.

**Activity:** created 2026-11-10, last push 2026-12-04, 438 stars / 29 forks / 7 open issues,
14 commits on `main`, overwhelmingly one author (Philippe Bich). Recent commits are model
support and docs ("Add released Qwen4 GGUF downloads and usage", "MACaQ-R introduction",
"Add Diff4Diff support for Wan"). Self-described as accepted at AAAI'27. Vendored llama.cpp
pinned at `llamacpp/UPSTREAM` = `86632248188c106d749fad34a1dcd237c95863d4` (2026-08-28).

**Tests:** only three files, all diffusion smoke tests — `tests/test_diff4diff.py`,
`tests/test_wan_kernels.py`, `tests/test_z_image.py`. **Nothing tests the GGUF refinement or
the MXFP4 GEMM.** Treat the numbers as paper-author claims, not CI-verified behaviour.

**Layout / what is where:**

| Path | Contents |
|---|---|
| `quantize/macaq_mxfp4.py` (37 KB) | the reference quantizer: scale, rotation, exponent screen, Flips, packing |
| `quantize/mxfp4_helper.py` | E2M1 grid / E8M0 helpers |
| `vllm/` | Triton + cuDNN MXFP4 kernels, vLLM plugin, weight-only fallback (`w4a16`, "currently slower") |
| `llamacpp/` | GGUF path: `macaq.py` CLI, `refinement.py` (MACaQ-R), `macaq_triton_kernels.py`, `compile_kernels.py`, plus a full vendored llama.cpp |
| `llamacpp/refine/` | `gguf_codecs.py` (byte-level codecs), `uniform_refine.py` (K-quant flip loop, Triton + CPU), `product_refine.py` / `product_kernels.py` (IQ4 2-D product codebooks), `block_refine.py` (IQ2 lattices) |
| `pytorch/`, `diffusers/` | speech (Qwen3-TTS, Chatterbox) and image/video (FLUX.2, Z-Image, Wan2.2) W4A4 |

**Dependencies** (`requirements/llamacpp.txt`): Python **3.12**, `numpy==2.2.6`,
`torch==2.11.0`, `transformers==4.57.6`, `accelerate==1.15.0`, `datasets==5.0.1`, `jinja2`,
`gguf` (vendored). GPU install additionally builds llama.cpp with `-DGGML_CUDA=ON` and nvcc.

**Quantizer half on a machine with no NVIDIA card: YES, with caveats.** The README documents a
full CPU-only path (`.venv-llamacpp` + `requirements/llamacpp-cpu.txt`, `-DGGML_CUDA=OFF`,
then `--bin-dir .../build-cpu/bin --device cpu --gpu-layers 0`). `refinement.py` accepts
`--device cpu` and, when the state is not on CUDA, dispatches to
`macaq_refine_gguf.flip_refine` — a pure CPU implementation of the same loop
(`llamacpp/refine/uniform_refine.py`: the Triton `_greedy` kernel is only used
`if state.vals.is_cuda`). The CUDA-only pieces are the *fast* path, not the algorithm.
Practical caveat for us: the calibration collector is a vendored `llama-imatrix` that emits
activation samples; we would have to build that from our own fork.

**Any inference kernel portable?** **No.**
1. `tl.dot_scaled(..., "e2m1")` has no lowering on RDNA1 — there is no FP4 MMA, and Triton's
   AMD backend does not target gfx1010 at all.
2. The vendor path self-gates on compute capability ≥ 10.
3. `compile_kernels.py` hardcodes a CUDA `GPUTarget` and validates a cubin/`.info` ABI for a
   patched llama.cpp host loader — nothing about it is backend-agnostic.
4. No ROCm/HIP backend exists anywhere in the repo; `--device` is `('cuda', 'cpu')` only.
   ZLUDA does not help: Triton compiles PTX for CUDA targets, and these kernels need
   instructions the card does not implement.

The only *conceptually* portable fragments are `_butterfly32` (30 lines) and `_store_q8`
(10 lines). Rewriting them in HIP is a day's work — but see §4: there is nothing to feed.

---

## 4. Our hardware, honestly

Target: RX 5700 XT, gfx1010 (RDNA1), no FP4/INT4 tensor cores, no `v_dot4`/`v_dot2`
(verified: they do not link), 8 GB VRAM, 421 GB/s. Stack: llama.cpp HIP fork, GGUF,
own Q4_K_T; ComfyUI/PyTorch-ROCm.

**Decode is memory-bound and W4A4 does not move a single byte.** A 25.8 GB model at ~4.5
effective bits/weight reads essentially all of itself per generated token; at 421 GB/s that is
a ~60 ms/token floor. Weight bytes are set by the *weight* format — MACaQ keeps weights at 4
bits, same as Q4_K_T. Activations at batch 1 are a few hundred KB per layer, i.e. noise.
Expected decode speedup: **0%**, before accounting for the added transform pass.

**Compute is where it dies.** There is no 4-bit MMA on this card. An "FP4×FP4 GEMM" can only be
executed by unpacking to fp32/fp16 and using FMA — strictly *worse* than our current
Q4_K×Q8 `vec_dot`, which already uses integer dot products over packed nibbles. We would be
replacing working integer arithmetic with emulation, to save none of the bandwidth we care
about. On prefill, fp16 through tuned Tensile is the fast path; nothing in MACaQ beats it
without FP4 hardware.

**Quality would go down, not up.** MXFP4 = 8 magnitudes on a power-of-two scale, no min.
Q4_K_T = 16 codes with a 6-bit scale *and* 6-bit min per 32 weights. Even if the GEMM were
free, adopting the format is a downgrade.

**The 2.3% figure is not transferable.** It is 2.3% *of a Blackwell run* where the MXFP4 matmul
is ~2× fp16. Here the baseline we would be adding 2.3% to is already the bottleneck, and the
payoff it buys (4-bit MMA throughput) does not exist. The right reading of the paper for us is
"the online transform is cheap enough not to matter" — not "the online transform is worth
doing".

**The one place 4-bit activations could theoretically matter** is very long prefill (32k tokens
× 4096 × 2 B ≈ 268 MB of activations per layer, 4× smaller at 4 bits) — but there is no
instruction to consume them, and 8 GB of VRAM with a compute-bound Tensile GEMM is not the
regime. Dismiss.

**Verdict per target:**

- **gfx1010 / llama.cpp-HIP:** the W4A4 method is *irrelevant* — not merely unsupported, but
  negative-value. No kernel port is worth attempting.
- **ComfyUI / PyTorch-ROCm:** same. The `diffusers/` W4A4 path (FLUX.2, Z-Image, Wan2.2) and
  Diff4Diff all ride on the same `tl.dot_scaled`/cuDNN GEMMs and the same ≥ cc-10 assumption.
  Not runnable, and the diffusion models we care about are VRAM-bound, not MMA-bound.
- **Our quantizer:** unaffected by any of the above. This is the useful seam (§5).

---

## 5. Ideas worth stealing

### 5.1 MACaQ-R: Hessian-aware code flipping for Q4_K_T — **the one to do**

The repo ships `refine`, which takes an *already quantized native K-quant GGUF*, flips its
weight codes in place, and writes a byte-layout-identical file that **standard llama.cpp
loads unchanged** (`llamacpp/README.md`; `llamacpp/refinement.py`). It touches only Q4_K/Q5_K/
Q6_K code fields; block scales, mins, tensor types and offsets are verified unchanged
(`_verify`, and `gguf_codecs.TableCodec.encode` copies `raw` and overwrites only code bits).
It explicitly refuses MACaQ-transformed inputs ("requires a GGUF in its original activation
basis"), so it composes with *our* format, not with their runtime.

Why this is the right seam for us: **it needs no inference kernel at all**. The output is a
Q4_K-family GGUF; our HIP fork runs it today.

Their own published evidence (README, Qwen3.6-35B-A3B, KL to FP16, identical 22.36 GB file):

| Model | Size | KL ↓ |
|---|---|---|
| Unsloth UD-Q4_K_XL | 22.36 GB | 0.015731 |
| MACaQ-R Q4_K_XL | 22.36 GB | **0.013367** |

≈ **15% lower KL at zero size and zero runtime cost.**

What we would have to build:

1. A `TableCodec` for **Q4_K_T**, mirroring `llamacpp/refine/gguf_codecs.py`. The interface is
   small: `decode(raw) -> State(raw, vals, q, se, me)`, `alt_values(state, rows)` (up/down
   candidate values), `apply(state, rows, cols, a)`, `encode(state) -> bytes`. Any type of the
   shape `value = se·table[q] − me` with a monotone table and per-sub-block `se`/`me` needs
   ~40 lines — `_unpack_Q4_K`/`_pack_Q4_K` are the template. `n_levels` = table length.
2. **Per-layer full Hessian**, `H = XᵀX/N` with ridge `λ = mean(diag(H))`. This is the only
   genuinely new data requirement versus `llama-imatrix`, which stores just the diagonal.
3. The loop itself, ported from `llamacpp/refine/uniform_refine.py`: the CPU `flip_refine`
   is what we would run. Its Triton kernel is a 40-line transcription of
   `gain = 2Δg − Δ²H_jj` specialised to uniform steps `Δ = ±s`
   (`up = s²·H_jj + 2s·residual_j`, `down = s²·H_jj − 2s·residual_j`), one flip per row per
   step, `STEPS = K`.

**Honest caveat, and it is important.** llama.cpp's `make_qkx2_quants` already searches the
sub-block scale/min to minimise an **imatrix-weighted squared error**, i.e. it is a per-block
optimal scalar quantiser with diagonal weights. A Flip-Refinement restricted to `diag(H)` would
therefore be nearly a no-op on top of it. The entire value of MACaQ-R comes from the
**off-diagonal** `H` — errors cancelling across channels within a row. If we only have an
imatrix file, we should expect little; to get the published 15% we must collect full per-layer
Hessians. That is the go/no-go question, and it is cheap to answer: one layer, KL before/after,
using `llama-perplexity --kl-divergence` in our own fork.

Cost check on our box: `H` for `n = 4096` is 67 MB fp32; for `n = 14336` (wide FFN) 822 MB —
both fit in 8 GB if we refine one layer at a time and stream rows. The flops are
`m·n²` per layer (one big matmul); the flip phase is `K·m·n`, negligible. This is an overnight
CPU/ROCm job, not a research project.

### 5.2 Layer-local calibration / streaming — **already ours; the H is the new bit**

The paper's streaming property (`§2.7`: only the current layer on device, rest in host RAM)
is a capability `llama-quantize` already has — it walks the GGUF tensor by tensor. What our
8 GB card actually constrains is not the weights but the **per-layer Hessian**, and that fits
(§5.1). So the reusable idea is narrow: "refine one layer at a time from host memory",
which we get for free by writing the tool that way. No new machinery to import.

Where it goes: a standalone refine pass over an existing Q4_K_T GGUF, run once per model
release, output byte-identical in layout. It does not touch the fork's kernels.

### 5.3 Per-channel balance folded into the preceding RMSNorm — **cheap, free at runtime, mild**

Eq. 9's `t_j = (σ_j^W)^0.75 / (rms_j^x)^0.25` is a two-line formula, and `rms_j^x` is
`sqrt(E[x_j²])` — exactly what our imatrix already estimates. But applying it the MACaQ way
(scale activations online) costs a kernel, which on our stack is not worth it.

The trick that *is* free: for every linear whose input is `norm(h) ⊙ γ` (q/k/v/gate/up in a
standard pre-norm block), fold `t` into γ instead of into the activations:

```
x ⊙ t = norm(h) ⊙ (γ ⊙ t)        W ← W ⊘ t
```

Both edits are offline weight surgery; the forward pass is untouched and the compiler emits
the same graph. Effect: column magnitudes inside each 32-weight block become more uniform,
which is the same mechanism AWQ exploits — but with a closed form instead of a search, using
data we already collect. Not applicable to `o_proj` / `down_proj`, whose inputs are not
norm outputs.

Caveat: this is AWQ-adjacent, not novel, and the gain on top of an imatrix-tuned Q4_K_T is
likely small (a few % KL at best). Worth an afternoon, not a week.

### 5.4 Online block-Hadamard rotation — **reusable in principle, not worth it for us**

We already have a 32/64-point Walsh-Hadamard in the fork for KV rotation, so the transform
itself is a solved problem; `_butterfly32` is a direct transcription of what we already run.
But applying it to *linear inputs* requires:

- rotating the weights offline, which means a **full re-quantisation from fp16** — you cannot
  rotate already-quantised Q4_K_T blocks and keep them, and any imatrix work is invalidated;
- inserting the transform between every norm and every matmul, including all fused paths
  (QKV, gate/up, MoE routers and experts, `o_proj`, `down_proj`) in ggml graph construction;
- carrying it through the HIP kernels and the ComfyUI side if we ever want the same trick there.

The payoff in the paper is conditional on **4-bit activations**: the rotation exists to tame
activation outliers before E2M1. We do not quantise activations to 4 bits and cannot benefit
from doing so. Verdict: **do not port.** Keep the existing KV-only rotation as is.

### 5.5 Not worth taking

- MXFP4 as a storage format: coarser than Q4_K, no hardware, no size win.
- The exponent screen (Eq. 12): diagonal-only, ≈ what `make_qkx2_quants` already does.
- The Triton/cuDNN GEMMs, the vLLM plugin, Diff4Diff, the Ascend kernels: all gated on 4-bit
  MMA or vendor libraries; unreachable here.
- The `w4a16` weight-only fallback: expands weights to BF16 GEMM, "currently slower" by their
  own README; we have better options.

---

## 6. One-paragraph answer to "is it worth anything on our hardware?"

The *runtime* half is worth nothing: MACaQ is a way to feed 4-bit tensor cores, gfx1010 has
none, our decode is already bandwidth-bound on weight bytes that W4A4 does not reduce, and its
MXFP4 grid is coarser than the Q4_K_T we already ship. The *quantizer* half is worth real
money: Flip-Refinement is a format-preserving, kernel-free, CPU-runnable post-pass over
existing K-quant codes with a published 15% KL win at identical file size, and it slots into
our fork as a Q4_K_T codec plus a per-layer Hessian. The two things to take are
**MACaQ-R-style Hessian-aware code flipping for Q4_K_T** and, as a distant second, the
**closed-form per-channel balance folded into RMSNorm γ**. Everything else in the repo is
hardware we do not have.

---

### Sources

Paper: [abs](https://arxiv.org/abs/2611.10649) · [HTML v2](https://arxiv.org/html/2611.10649v2)
(sections cited inline: §2.1–2.8, §3). Repo files read:
`README.md`, `LICENSE`, `NOTICE`, `pyproject.toml`, `requirements/llamacpp.txt`,
`llamacpp/README.md`, `llamacpp/UPSTREAM`, `llamacpp/refinement.py`,
`llamacpp/macaq_triton_kernels.py`, `llamacpp/compile_kernels.py`,
`llamacpp/refine/uniform_refine.py`, `llamacpp/refine/gguf_codecs.py`,
`llamacpp/refine/product_kernels.py`, `vllm/README.md`, `vllm/triton_mxfp4_dense.py`,
`vllm/cudnn_mxfp4_dense.py`, directory listings for `quantize/`, `vllm/`, `tests/`,
plus the GitHub repo metadata and commit log.
