# Fusing the mat-vecs of a gemma-2b decode token — what it is worth on gfx1010

Owner `decode-fusion`. Tree `D:\Ai_Progs\llama.cpp` @ `5a09582` (+ other agents' uncommitted
patches, untouched by me). My own build dir: **`build-fusion`** (`build-scratch` never rebuilt,
`build-cuda` never touched). Every run in this report: `ROCBLAS_TENSILE_LIBPATH=F:\rocm\tensile-tuned`
(tuned pack active; the only exceptions are the deliberate MMQ-control runs in §4.2, which unset it), `-ngl 99 -fa 0`, model
`F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf` (1.4891 GB of tensors, 18 layers,
n_embd 2048, n_ff 16384, 8 heads / 1 KV head). **No default was flipped** — both fusions are
opt-in environment variables that default off.

Files I changed: `src/llama-model.cpp` (+148), `src/llama-graph.cpp` (+66). Nothing else in
either repo; no commits.

---

## 0. TL;DR

* **Route (a), repack at load in VRAM, GGUF untouched.** It is the cheaper of the two: no
  file-format change, no converter, no second 1.4 GB model file, and it is a single mechanism
  that serves both qkv and gate/up. Cost: **+696.1 MiB of VRAM** and **+0.25 s** of one-off
  load time (measured), because the originals stay resident.
* **llama.cpp already had the fused path for gemma** — `create_tensor_qkv()` looks for
  `blk.N.attn_qkv.weight`, `build_qkv()` uses `layer.wqkv` when present, and `gemma.cpp`
  already calls both. So the *full* qkv fusion needed **zero** graph changes; only the
  q/k-only variant (forced by mixed quant types, §1.2) and the ffn gate/up pair needed new
  graph code.
* **Kernel count per decode token: 127 -> 82 mat-vec launches (-45); GPU nodes 424 -> 388.**
  Measured on the real graph, not reconstructed (`GGML_SCHED_DEBUG=2`, §3).
* **tg128: 142.86 -> 148.24 tok/s, ratio 1.0377 (95 % CI 1.0346-1.0401), 0/16 runs dropped**,
  i.e. 7.000 -> 6.746 ms/token (-0.254 ms, +3.8 %). Reproduced in two independent windows
  (1.0375 and 1.0377).
* **pp512: 2021.07 -> 2017.57, ratio 0.9983 (95 % CI 0.9940-1.0032)** — no prefill regression
  for the fused configuration.
* **Decode is bit-identical; prefill through rocBLAS is not.** 32/32 greedy tokens, all
  256 000 step-0 logits and all 160 top-5 logit values are **exactly** equal (max |diff| = 0.0)
  on the MMQ route — i.e. for the decode path this whole task is about, and for any prompt that
  fits in one ubatch of <= 128 tokens. On the *batched* path that the tree routes to hipBLAS
  (K-quants above 128 columns, tuned Tensile pack active) the fused weight gets a different
  rocBLAS solution: logits differ by mean 0.08 / max 0.61 and a 48-token greedy generation from
  a 137-token prompt diverges at token 8. Same bytes, same route, different GEMM tile. §4 has
  the isolation (MMQ bit-exact at 48 tokens, rocBLAS not) and §7 what it means for shipping.
* **Of the 127 -> 73 -> 1 range this captures 83 % of the kernel-count reduction (82 kernels)
  but only ~40 % of the time the opbench curve promised (-0.25 ms of -0.65 ms).** The reason is
  in §5 and it matters: the marginal cost of a launch in the real graph is **3.7-7.2 us**, not
  the 11.5 us the synthetic chain implied.
* **Next blocker:** the dependency chain, not the kernel count. 1.4891 GB / 6.746 ms = 220 GB/s
  effective vs 406 GB/s for one mat-vec of the same bytes; closing that needs epilogue fusion
  (add/norm folded into the mat-vec) or a persistent kernel, i.e. `ggml-cuda` work, and no
  further repacking exists on this model (§6).

---

## 1. Which route, and why

### 1.1 Repack at load (route a) instead of an offline fused GGUF (route b)

I checked first whether llama.cpp already had a fused path I could just switch on:

* `src/llama-model.cpp: create_tensor_qkv()` — creates `blk.N.attn_qkv.weight` if the file has
  it (`TENSOR_NOT_REQUIRED`), otherwise `attn_q/k/v`;
* `src/llama-graph.cpp: build_qkv()` — takes the `layer.wqkv` branch (one `ggml_mul_mat`, then
  `ggml_view_3d` for Q/K/V) when the fused tensor exists;
* `src/models/gemma.cpp` already calls `create_tensor_qkv()` and `build_qkv()`.

So for a GGUF that *already contains* `attn_qkv` there is nothing to do: llama.cpp has had this
for a while and gemma is wired for it. That makes route (b) look cheap for qkv. It is not, for
two reasons found by reading the file rather than assuming:

1. **`ffn_gate_up` does not exist for dense FFNs.** Only `LLM_TENSOR_FFN_GATE_UP_EXPS`
   (`blk.N.ffn_gate_up_exps`, expert weights) exists. A dense fused gate/up would need a new
   tensor kind in `llama-arch.{h,cpp}` (a file I do not own) plus a converter, and then the
   graph change is the same as route (a)'s anyway.
2. **A fused file has to be regenerated for every model and every quant**, on a box where the
   model lives on `F:` only once and the HDD is 40 MB/s. Route (a) works on the GGUF as
   shipped, is per-architecture opt-in (`LLAMA_FUSION_QKV`), and can be removed by unsetting a
   variable.

What I wrote instead (route a, ~210 lines in two files I own):

| step | where |
|---|---|
| `llama_fusion_requested()` — env flags `LLAMA_FUSION_QKV`, `LLAMA_FUSION_FFN`, default off | `llama-model.cpp` |
| `llama_fusion_fuse_rows()` — allocate one `[n_embd, sum(rows)]` tensor on the *same* buffer type as the sources, mark it `GGML_BACKEND_BUFFER_USAGE_WEIGHTS`, copy whole quantised rows through a host staging buffer (`ggml_backend_tensor_get`/`_set`), register ctx+buffers in `pimpl->ctxs_bufs` so lifetime is the model's | `llama-model.cpp` |
| the repack pass itself, at the end of `llama_model_base::load_tensors()` (after `load_tensors_hadamard()`, i.e. after all weights are resident) | `llama-model.cpp` |
| `build_qkv()`: new `fused_qk` branch — one mat-vec for Q and K, V on its own | `llama-graph.cpp` |
| `build_ffn()`: new `fused_gate_up` branch — one mat-vec for `[gate|up]`, then `ggml_geglu()` on the result | `llama-graph.cpp` |

The row copy is exact because a K-quant tensor is row-major with a fixed row size once `ne[0]`
matches (asserted: `nb[1] == ggml_row_size(type, ne0)`), so concatenating tensors along `ne[1]`
is a byte-level concatenation of whole rows. No dequantisation, no re-quantisation, no kernel
change.

Two details that make it safe rather than clever:

* the graph recognises the repacked tensors by name prefix (`"fused."`) **and** by shape
  (`up->ne[1] == 2*gate->ne[1]`, `wqkv->ne[1] == n_embd_q + n_embd_k`), and falls back to the
  shipped path otherwise. A fused tensor can therefore never be mistaken for a shipped one even
  if the env flag is set on a model that does not match;
* fusion is refused when a `.scale`/bias exists on any of the source weights, when
  `prism.hadamard` folded transforms are present (they are applied inside `build_lora_mm`,
  which would not see a fused copy), and when the types differ.

### 1.2 Why q/k/v cannot all be one tensor in this GGUF — and what is fused instead

The task's premise, and `opbench`'s `fused` mode, is a `[2048, 2560]` qkv mat-vec. **This
GGUF cannot have one**: it is Q4_K_M, and in Q4_K_M either `attn_v` or `ffn_down` of a given
layer is Q6_K. Counting the tensor table: 109 `q4_K`, 18 `q6_K`, 37 `f32` — the 18 Q6_K are
**9 `ffn_down` + 9 `attn_v`**, i.e. **9 of the 18 layers have a Q6_K `attn_v` and 9 do not**.
A `ggml_mul_mat` has a single weight type, so:

* **9 layers**: q, k, v are all Q4_K -> fully fused `[2048, 2560]`, 3 launches -> 1 (the
  shipped `attn_qkv` path, no graph change);
* **9 layers**: v is Q6_K -> `[q|k]` fused `[2048, 2304]` + separate v, 3 launches -> 2 (my new
  `build_qkv` branch).

That is exactly why the achievable count is 82 and not 73. Requantising those 9 v tensors to
Q4_K would buy 9 more launches (~+0.5 %, §6) and would change the model's arithmetic, so I did
not do it.

`ffn_gate/up` are both Q4_K in all 18 layers, so they fuse cleanly. `ggml_glu` (non-split)
already expects its input to be `[2*n_ff, n_tokens]` with the **gate in the first half** and
applies the activation to it (`ggml-cpu/ops.cpp: ggml_compute_forward_geglu_f32`, `src0_p +=
swapped ? nc : 0` with `swapped = 0`), so the repack order is `[gate rows | up rows]` and the
graph needs no views, no copies and no extra kernels: `MUL_MAT` -> `GEGLU` instead of
`MUL_MAT, MUL_MAT, GEGLU_SPLIT`.

---

## 2. What the graph and the kernels look like now

Counted on the **real** graph llama.cpp submits, by running a token with `GGML_SCHED_DEBUG=2`
and a logging callback that does not filter (`tokid`, §7). This is not a reconstruction; the
histogram is of the node list the scheduler hands to the HIP backend.

| per decode token | shipped | fused (qkv+ffn) |
|---|---:|---:|
| **MUL_MAT nodes** | **163** | **118** |
| — weight mat-vecs (`q,k,v,o,gate,up,down` x18 + `lm_head`) | **127** | **82** |
| — attention mat-vecs (`kq`, `kqv` x18) | 36 | 36 |
| GEGLU | 18 | 18 |
| RMS_NORM | 37 | 37 |
| ROPE | 36 | 36 |
| SET_ROWS / ADD / SCALE | 37 / 36 / 19 | 37 / 36 / 19 |
| SOFT_MAX / CONT / GET_ROWS / DUP | 18 / 18 / 4 / 1 | 18 / 27 / 4 / 1 |
| **all nodes** | **424** | **388** |

The 82 = `wqkv` 9 (full q/k/v) + `wqk` 9 + `Vcur` 9 + `ffn_gate_up` 18 + `ffn_down` 18 +
`attn_output` 18 + `result_output` 1. The +9 `CONT` nodes are the nine separate `Vcur`
mat-vec results, which the attention builder contiguises; they are 256-float copies and do not
register in the timing.

Two independent cross-checks of the parent report's numbers: the shipped graph really does have
**163 = 127 + 36** `MUL_MAT` nodes, so "127 mat-vec kernels" is right; and
`GGML_CUDA_DISABLE_FUSION=1` is worth **0.5 %** on tg128 (139.11 vs 138.48 tok/s, 3 pairs, one
window, not quiet-gated), so the `ggml-cuda` `MUL_MAT+MUL_MAT+GLU` epilogue fusion in this tree
does **not** fire for this dense graph — i.e. the gate/up repack removes a launch the backend
was not already removing. That is consistent with the parent report's §3.4 note, and it is the
reason the gate/up half pays at all.

---

## 3. Paired measurement

`py -3.11 D:\Ai_Progs\Zluda\bench\quiet_gate.py --rounds 2 --pairs {3,4} --gpu-max 85
--cpu-max 95 --wait-timeout 600` (no `--json`), one side with the fusion env, the other without,
same binary, same command line, interleaved base/cand inside every round:
`llama-bench.exe -m <gemma-2b Q4_K_M> -ngl 99 -fa 0 -p 512 -n 128 -r 2`.
`ratio = cand/base`. Lock state and foreign load for every window in §8.

| # | configuration | tg128 base -> cand (tok/s) | **ratio (95 % CI)** | dropped | pp512 base -> cand | ratio (95 % CI) |
|---|---|---|---:|---:|---|---:|
| 1 | **qkv + ffn** (6 pairs) | 142.615 -> **147.965** | **1.0375 (1.0348-1.0402)** | 0/12 | 2014.60 -> 2010.66 | 0.9980 (0.9943-1.0035) |
| 2 | **qkv + ffn** (8 pairs, repeat) | 142.86 -> **148.24** | **1.0377 (1.0346-1.0401)** | 0/16 | 2021.07 -> 2017.57 | 0.9983 (0.9940-1.0032) |
| 3 | qkv only (6 pairs) | 143.09 -> 145.185 | 1.0146 (1.0132-1.0199) | 0/12 | 2022.47 -> 2038.20 | 1.0078 (1.0009-1.0142) |
| 4 | ffn only (6 pairs) | 143.085 -> 145.82 | 1.0191 (1.0149-1.0201) | 0/12 | 2026.78 -> 1997.17 | 0.9854 (0.9738-0.9935) |
| 5 | ffn only (8 pairs, repeat) | 143.085 -> 145.745 | 1.0186 (1.0176-1.0211) | 0/16 | 2021.51 -> 2000.04 | 0.9894 (0.9851-0.9978) |

**Headline (windows 1+2, the configuration that would ship): 7.000 -> 6.746 ms/token,
143 -> 148 tok/s, +3.8 % with a CI of +0.3 %, no dropped runs.**
Effective bandwidth 1.4891 GB / 6.746 ms = **220.7 GB/s** (was 213).

Attribution, in ms per token: qkv 27 launches removed = **-0.10 ms** (3.7 us each), ffn 18
launches removed = **-0.13 ms** (7.2 us each), both 45 launches = **-0.254 ms** (5.6 us each).
The two levers are additive within noise (1.5 % + 1.9 % vs 3.8 %).

Prefill: the fused gate/up alone costs **1.1-1.5 % pp512**, and the q/k fusion pays it back
(+0.8 %), so the shipped configuration is **0.9983 (0.9940-1.0032)** — 0.2 % down, well inside
the 2 % budget. The ffn-only prefill cost reproduced in both windows (all 6 and all 8 pair
ratios below 1.0), so it is real and worth knowing: a 32 768-row GEMM at batch 512 is slightly
worse for rocBLAS than two 16 384-row ones, and the qkv fusion happens to recover it.

---

## 4. Arithmetic: bit-exact on the mat-vec kernel, *not* on the rocBLAS route

`tokid` (new, §7) loads the model with `-ngl 99`, tokenises a fixed prompt, decodes **greedily**,
prints every token id plus the top-5 logits, and dumps the full 256 000-float logit vector of
the first generated position. `cmp_tokid.py` compares two runs.

**4.1 The decode path (batch 1, mmvq) — bit-exact.** Prompt 115 tokens ("The quick brown fox"
+ a paragraph), 32 greedy tokens:

| comparison | token ids | step-0 logits (256 000) | top-5 values (160) |
|---|---|---|---|
| base vs **qkv** | 32/32 identical | max abs diff **0.0**, 0/256000 differ, argmax equal | **0.0** |
| base vs **ffn** | 32/32 identical | max abs diff **0.0**, 0/256000 differ, argmax equal | **0.0** |
| base vs **both** | 32/32 identical | max abs diff **0.0**, 0/256000 differ, argmax equal | **0.0** |

Not "the last bits differ" — **no bits differ at all**, for every variant. That is what the
kernel predicts: a mat-vec computes one output element per thread from a sequential
accumulation over K blocks, and that loop does not change when the row index moves into a
bigger tensor.

**4.2 The batched path — two different answers depending on the route.** The 115-token prompt
is one ubatch of 115, which is <= 128, so the tree's `rdna1_kquant_dense_max_batch()` policy
(`mmq.cu`, 128 when `ROCBLAS_TENSILE_LIBPATH` is set) keeps it on **MMQ**. A 137-token prompt
crosses that threshold and goes to **hipBLAS/rocBLAS**. Isolating the two by removing
`ROCBLAS_TENSILE_LIBPATH` (which forces MMQ at every batch, `mmq.cu:535`) gives:

| prompt | prefill route | 48 greedy tokens | step-0 logits |
|---|---|---|---|
| 137 tokens | tuned pack -> **rocBLAS GEMM** | **diverge at token 8** (base `791 476 5271...`, fused `4564 674 573...`) | mean abs diff **0.080**, max **0.61**, 255 997/256 000 differ, argmax equal |
| 137 tokens | no tuned pack -> **MMQ** | **48/48 identical** | max abs diff **0.0** |
| 545 tokens | tuned pack -> **rocBLAS** | (stops at EOS) | mean abs diff **0.105**, max **0.61**, argmax equal |
| 545 tokens | no tuned pack -> **MMQ** | (stops at EOS) | max abs diff **0.0** |

Control: base vs base at 137 tokens is **0.0**, so the baseline is deterministic and the
difference is caused by the fusion, not by run-to-run noise. Forcing `GGML_CUDA_FORCE_MMQ=1`
in the environment does nothing here (it is a *CMake* option, `GGML_CUDA_FORCE_MMQ:BOOL=OFF`),
so the no-tuned-pack runs above are the real MMQ control.

**Reading:** the fused tensor is byte-identical to the three originals, and MMQ consumes it
bit-identically. rocBLAS does not: M changes from 2048+256 to 2304 (and 16384+16384 to 32768),
it selects a different Tensile solution for the new M, and the K-reduction / accumulate
order of that solution differs — the same class of difference you get between any two GEMM
implementations, and here large enough (0.08 mean on logits) to flip a greedy token after 8
steps. This is exactly the "check rather than assume" case the task warns about, and it is
**not** a property of the repack: it is the batched kernel's.

**Consequence:** the decode stream (the 6.99 ms/token this task is about) is bit-identical, and
so is any prompt that stays on MMQ. A prompt that goes through the tuned rocBLAS GEMM keeps its
first tokens and then may drift. §7 lists the ways out.

---

## 5. How much of 127 -> 73 -> 1 was captured, and why not more

| | kernels | ms/token | tok/s | GB/s |
|---|---:|---:|---:|---:|
| shipped (`GGML_SCHED_DEBUG` / `llama-bench`) | 127 (+36 attn) | 7.000 | 143.1 | 213 |
| **this work: fused qkv + gate/up** | **82 (+36 attn)** | **6.746** | **148.2** | **221** |
| `opbench fused` (parent report, synthetic chain) | 73 | 4.381 | 228* | 339 |
| `opbench big` (one mat-vec of the same bytes) | 1 | 3.665 | 273* | 406 |

\* those are opbench throughputs, not end-to-end `llama-bench` numbers.

**In kernel count I got 83 % of the way to the 73-kernel variant** (82 vs 73; the 9-kernel gap is
exactly the 9 Q6_K `attn_v` tensors that cannot join a Q4_K mat-vec). **In time I got 39 % of
the 0.65 ms** the granularity curve promised. Three reasons, all measured or derivable from the
measurements above:

1. **The opbench chain was 127 *independent* kernels.** Each one paid its full ramp/drain,
   ~11.5 us of the 1.44 ms difference between 127 kernels and 1. In the real graph the small
   q/k/v mat-vecs (0.15-0.30 MB each, 1-2 us of work) already overlap with their neighbours'
   drain, so removing one is worth **3.7 us**, not 11.5. Only the 18.9 MB `ffn_gate_up` mat-vecs
   pay a full launch (7.2 us). A 45-launch reduction is therefore worth ~0.25 ms, and that is
   what it measured.
2. **The bytes did not change, and the kernel is not the bottleneck any more**: 221 GB/s of the
   406 GB/s a single mat-vec reaches. The other ~3.1 ms of the token is the chain, not the
   launches (0.23 ms other ops + ~1.1 ms bubbles + ~0.5 ms submission + the rest of the ramp).
3. **The 9 v-kernels are unreachable without re-quantising**, which would break §4.

So a full 54-kernel fusion of *this GGUF* was never available: 45 is the ceiling, and it buys
+3.8 %.

---

## 6. Pushing further: what else can be fused, and the next blocker

**`attn_output` + `ffn_down`?** No, and not because of types (both are Q4_K in 9 layers) but
because of the data flow: `wo` reads the attention output, `ffn_down` reads
`geglu(gate|up @ ffn_norm(attn_out + inpL))`. Between the two mat-vecs sit a residual add, an
rms_norm and the gate/up mat-vec. They also read different activations, so no concatenation of
weights can merge the launches. What *can* be merged is the *epilogue*: `add`, `rms_norm` and
`set_rows` (36 + 37 + 37 = 110 of the 388 nodes) could be folded into the mat-vec that produces
their input, which is `ggml-cuda` kernel work, not repacking.

**Three layers of a repeated block?** No. Layer *i+1*'s gate mat-vec consumes layer *i*'s
`ffn_down` output, so it is a strict serial dependency; concatenating 18 layers' weights into
one tensor would keep 18 launches (each layer needs its own activation) and multiply the VRAM
by 18. The only way to exploit the repetition is a persistent kernel that walks the layer chain
on-device without a launch boundary per mat-vec.

**What is still reachable by repacking on this model: nothing worth having.** The only
candidates left are the 9 `attn_v` tensors (worth ~9 x 3.7 us = 0.03 ms, +0.5 %, and only by
requantising them to Q4_K), and fusing the 18 `GEGLU` ops into their mat-vec epilogue would
remove 18 launches — but that too is a kernel change (the `ggml-cuda` fusion pass in this tree
has no `MUL_MAT -> GLU` pattern for a *single* fused weight; it wants two mat-vecs, §2).

**Next blocker, in one line:** 82 weight mat-vecs and 36 attention mat-vecs on a serial
dependency chain give 221 GB/s where a single kernel of the same bytes gives 406; the missing
~1.8x is launch/ramp and bubbles *between* dependent kernels (plus ~0.5 ms of CPU submission),
and no amount of tensor repacking removes it — it needs epilogue fusion (fold add/norm/set_rows
into the mat-vec), persistent kernels, or fewer bytes (a smaller quant).

**Next blocker for shipping it, separately:** the fused mat-vec changes prefill numerics on the
rocBLAS route (§4.2). Decode is bit-exact and that is what this task bought, but a default flip
should either route fused batched K-quant mat-vecs to MMQ (bit-exact, costs the tuned hipBLAS
prefill win) or accept a different-but-valid GEMM accumulation. That decision is in `mmq.cu`,
not in the two files I own.

---

## 7. Files, reproduction, caveats

New in `bench/decode_fusion/`:

| file | what |
|---|---|
| `tokid.cpp`, `build_tokid.cmd`, `run-tokid.cmd` | token-id + logits harness (links `build-fusion`'s `llama.lib`/`ggml*.lib`); also used as the `GGML_SCHED_DEBUG=2` driver for the kernel counts |
| `cmp_tokid.py` | token-sequence / top-5 / full-logit comparison |
| `parse_sched.py` | per-graph op histogram and `MUL_MAT` breakdown from a sched dump |
| `configure.cmd`, `build.cmd` | configure/build `build-fusion` (same flags as `build-scratch`, incl. `GGML_HIP_MMQ_RDNA1_CFG=pascal_older`) |
| `measure.ps1` | one quiet-gated paired window (takes the fusion env as a parameter, releases the lock in `finally`) |
| `block0..block9.ps1`, `logs/` | every block and its raw output (`block5`/`block6` are the two that hit the 512-token context limit before `tokid` was raised to `n_ctx 2048`; their results are superseded by `block7`-`block9`) |

Reproduce the headline (needs the lock):

```
$env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\llama.cpp\build-fusion\bin;$env:PATH"
$env:ROCBLAS_TENSILE_LIBPATH = "F:\rocm\tensile-tuned"
py -3.11 D:\Ai_Progs\Zluda\bench\quiet_gate.py --rounds 2 --pairs 4 --gpu-max 85 --cpu-max 95 --wait-timeout 600 `
  --cand-env "LLAMA_FUSION_QKV=1;LLAMA_FUSION_FFN=1" `
  -- D:\Ai_Progs\llama.cpp\build-fusion\bin\llama-bench.exe -m F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf -ngl 99 -fa 0 -p 512 -n 128 -r 2
```

Kernel counts and identity: `run-tokid.cmd ...` / `tokid.exe <model> 32 out.bin "<prompt>"` with
and without the two env flags; `GGML_SCHED_DEBUG=2` + `parse_sched.py` for §2.

**Gates (both pass, run on `build-fusion`):**
`test-backend-ops.exe test -o MUL_MAT` -> **2724/2724** (with and without the fusion flags set);
`py -3.11 bench\q4kt_accept\run_accept.py` -> **110/110 PASS** (CPU-only, no GPU).

**Caveats**
* **Prefill numerics change on the rocBLAS route** (§4.2). This is the one thing that would have
  to be decided before any default flip. Three ways out, all cheap to evaluate:
  (i) accept it — the fused mat-vec is a different-but-valid GEMM accumulation, prefill logits
  move by ~1e-2 relative, decode is untouched; (ii) send fused batched K-quant mat-vecs to MMQ
  (bit-exact, but gives up the tuned-pack hipBLAS win: pp512 2040 -> ~1008 on this model);
  (iii) keep fusion opt-in (as now) and document that it is bit-exact only on the MMQ route.
  (ii) lives in `ggml-cuda/mmq.cu`, which another agent owns.
* VRAM: **+696.1 MiB** (48.1 for `[q|k|v]`, 648.0 for `[gate|up]`) because the original tensors
  stay allocated and unused. The obvious next step is to create the sources with
  `TENSOR_SKIP` and repack straight from the mmap, which would make the extra VRAM zero and drop
  the load-time cost. On an 8 GB card with gemma-2b (2.1 GB resident) this is comfortable, but
  it would matter for a 7B/8B model and it is the main thing to fix before this could ship.
* Load time: **+0.25 s** (2.37 -> 2.62 s wall, model load only), one-off, not in any tok/s
  number.
* The 0.5 % `GGML_CUDA_DISABLE_FUSION` figure in §2 is one non-quiet-gated window with the
  other agents' load present; it is only used to show the backend pass does not already fuse
  gate/up, which the node count in §2 confirms independently (18 separate `ffn_gate` +
  `ffn_up` mat-vecs, 18 separate `GEGLU`).
* `-fa 0` throughout, as in the parent report's baseline. Nothing here was measured with flash
  attention on or at long context; the fusion should be additive with both (it removes launches,
  it does not change the attention block).

---

## 8. Lock state per measurement block

Owner `decode-fusion`, 12-minute leases, never renewed, released in `finally` in every block.
Foreign GPU load is the quiet gate's "before" sample; CPU is the gate's sample.

| block | lock held | what | foreign GPU | CPU |
|---|---|---|---|---|
| 0 | 14:09:25-14:10:07 | recon: `GGML_CUDA_DISABLE_FUSION` A/B, `build-scratch` (not quiet-gated, machine was compiling) | 7.2 % | 3-12 % |
| gates | 14:20:46-14:23:06 | `test-backend-ops -o MUL_MAT` x2, `run_accept.py` | 7.2 % | 3 % |
| 1 | 14:23:11-14:24:24 | **qkv+ffn**, 6 pairs (ratios row 1) | 7.2 % | 0.4 % |
| 2 | 14:24:37-14:25:48 | qkv only, 6 pairs | 7.2 % | 3.1 % |
| 3 | 14:25:52-14:27:05 | ffn only, 6 pairs | 7.1 % | 6.0 % |
| 4 | 14:27:39-14:27:45 | identity: tokid 32 tokens, base vs both (115-token prompt) | (no gate; 6 s) | - |
| 5 | 14:28:57-14:30:29 | **qkv+ffn**, 8 pairs (ratios row 2) | 7.2 % | 8.8 % |
| 6 | 14:31:29-14:33:01 | ffn only, 8 pairs | 7.0 % | 4.2 % |
| 7 | 14:33:31-14:33:43 | identity: qkv, ffn, base + final sched dump | (no gate; 12 s) | - |
| 8 | 14:36:26-14:36:37 | identity at 137 tokens: MMQ vs rocBLAS route | (no gate; 11 s) | - |
| 9 | 14:37:50-14:38:08 | base-vs-base control + route isolation | (no gate; 18 s) | - |
| 10 | 14:38:47-14:39:09 | tuned vs no-tuned pack at 137 and 545 tokens | (no gate; 22 s) | - |
| 11 | 14:39:31-14:39:38 | 48 greedy tokens, rocBLAS route (diverges at 8) | (no gate; 7 s) | - |
| 12 | 14:40:28-14:40:33 | 48 greedy tokens, MMQ route (48/48 identical) | (no gate; 5 s) | - |

Blocks 8-12 are identity/count runs (a single forward pass, seconds each); they take the lock
because they run kernels, but they have no quiet-gate window and are not used for any timing.

No lock was held while compiling or writing the report; the two `-j 7` builds ran in
`build-fusion` without the lock, as the protocol allows. `build-scratch` was executed but never
rebuilt; `build-cuda` was not touched.

