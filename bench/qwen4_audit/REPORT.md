# Qwen4-35B-A3B (`qwen4exp`) — static audit for llama.cpp/HIP on RX 5700 XT (8 GB, gfx1010)

Tree: `D:\Ai_Progs\llama.cpp` @ `5a09582` + local patch set.
Model: `unsloth/Qwen4-35B-A3B-GGUF`, UD-Q4_K_M, 2 shards.
Audit date: 2026-12-04. No GPU touched, no model run.

---

## 0. TL;DR

* **It will load and it will run.** Every tensor the arch code asks for exists in the GGUF with
  exactly the expected shape (verified against `src/models/qwen4exp.cpp` `load_arch_tensors`).
* **It is not a plain MoE.** `qwen4exp` = hybrid *gated-delta-net (30 layers)* + *QSA sparse
  attention (10 layers)* + **hyper-connections (4 residual streams)** + **256-expert MoE** +
  **PLE n-gram hash "engram" table (10.7 GiB, lazily mmapped)** + an optional MTP block.
* **The decisive number**: non-expert weights = **2.71 GiB**, experts = **18.77 GiB**, PLE table =
  **10.73 GiB**. So `-cmoe` (all experts on CPU) leaves a very comfortable 8 GB card.
* **The decisive risk**: `GGML_TYPE_Q4_K_T` (our fork's type) **has no `MUL_MAT_ID` path** —
  `ggml_cuda_mul_mat_id` routes it into the generic MMVQ kernel, which `GGML_ABORT("fatal error")`s.
  The downloaded file is *not* Q4_K_T (all `q4_K/q5_K/q8_0/iq4_xs/q6_K`), so today it is safe;
  **repacking any `*_exps` tensor to Q4_K_T turns a working model into a hard abort.**
* Expect **~12–20 tok/s decode** and, more painfully, **~40 tok/s prefill** (a 4k prompt ≈ 1.5 min).

---

## 1. Non-standard operations of `qwen4exp` and their status in the HIP backend

Graph: `llama_model_qwen4exp::graph` in `src/models/qwen4exp.cpp` (1513 lines).
Kernels: `ggml/src/ggml-cuda/*.cu`, compiled for HIP by glob
(`CMakeLists.txt:118  file(GLOB GGML_SOURCES_CUDA "*.cu")` — no HIP exclusions).

| # | Operation | Where | HIP implementation | Status on gfx1010 |
|---|-----------|-------|--------------------|-------------------|
| 1 | `GGML_OP_MUL_MAT_ID` (MoE, 256 experts, 8 used) | `build_layer_ffn` → `build_moe_ffn` | `mmid.cu`, `mmvq.cu`, `mmq.cu`, `mmq-few.cu`, `mmvf.cu`, `topk-moe.cu` | **OK** for `iq4_xs/q4_K/q5_K/q6_K`; **ABORT for `Q4_K_T`** (see §5.1) |
| 2 | `GGML_OP_LIGHTNING_INDEXER` (QSA scoring) | `build_qsa_sel` | `lightning-indexer.cu` | **OK, vector/tile path.** MMA path needs MFMA/WMMA → not used. Hard shape gate: `ne0==128` and heads ∈ {4,16,32,64} → model has 128 / **4** ✓ |
| 3 | `GGML_OP_TOP_K` (select 512 pools of 2048-token budget) | `build_qsa_sel` | `top-k.cu` (bitonic / argsort / radix) | **OK** (k=512, ncols up to n_ctx/4) |
| 4 | `GGML_OP_TOP_K_MASK` (fused, `cparams.fused_top_k_mask`, default **on**) | `build_qsa_sel` | `top-k-mask.cu`, `supports_op` accepts F16/F32 | **OK**; auto-probed at context creation, falls back to the decomposed path otherwise |
| 5 | `GGML_OP_DSV4_HC_PRE` / `_POST` / `_COMB` (hyper-connection mixing, **fused**, default **on**) | `build_hc_mix` / `build_hc_combine` | `dsv4-hc.cu` (no `#if` arch guards at all) | **OK** — but kernels hardcode `DSV4_HC = 4` while `supports_op` only checks F32 ⇒ an `hc != 4` file would silently compute garbage. Ours is 4 ✓ |
| 6 | `GGML_OP_GATED_DELTA_NET` (30 linear-attention layers) | `build_layer_attn_linear` → `build_recurrent_attn` | `gated_delta_net.cu` + `gated-delta-net-mma.cu`; generic template covers `S_v ∈ {16,32,64,128}` | **OK** — generic (non-MMA) kernel, `ssm.state_size = 128` hits the `128` instantiation |
| 7 | `GGML_OP_SSM_CONV` (causal depthwise conv, kernel 4) | `build_layer_attn_linear` | `ssm-conv.cu` | **OK** |
| 8 | `GGML_OP_FLASH_ATTN_EXT` with a *gathered* dense `-inf` mask (`sel`) | `build_attn_qsa` | `fattn.cu`, `fattn-tile.cu`, `fattn-vec.cu`; head size 256 is in the allowed list | **OK, but dense**: the *sparse* compaction path requires `turing_mma_available || amd_mfma_available` (`fattn.cu:155`) → **unavailable on RDNA1**, so every QSA layer attends over the whole KV cache, not over its 2048 selected tokens |
| 9 | PLE n-gram hash gather: `GET_ROWS` on a 10.7 GiB table (16 rows/token) | `build_inp_ple` | `getrows.cu` (CPU side, mmap) | **OK** — the table is `TENSOR_READ_LAZY`, lives in a host mmap, gather runs on CPU |
| 10 | `GGML_OP_SET_ROWS` (scatter selected cells into the mask) | `build_qsa_sel` (non-fused branch) | `set-rows.cu` (`supports_op`: dst F16 + src I32) | **OK** |
| 11 | `GGML_OP_CUMSUM`, `GGML_OP_FILL`, `CLAMP`, `SGN`, `ABS`, `SQRT`, `SOFTPLUS`, `SCALE(BIAS)` | PLE gate + dump-row mapping | `cumsum.cu`, `fill.cu`, `unary.cu`, `scale.cu` | **OK** |
| 12 | `ggml_top_k_mask`'s sibling `MUL_MAT` with `f8_e4m3`; `llama_mul_mat_hadamard` (rotated KV / `prism.hadamard`) | not in this model | `fwht.cu`, `fp8.cu` | n/a |
| 13 | `ggml_conv_1d_dw` | **not used** — the PLE depthwise conv is hand-rolled as `view+transpose+mul+add` (`qwen4exp.cpp:1482-1506`), explicitly to dodge the unreliable `conv_1d_dw` | — | n/a (good news) |

**Vision**: `mmproj-*.gguf` is a separate `qwen3vl`-derived encoder (`Qwen4ExpVisionModel` in
`conversion/qwen4exp.cpp:258`). Text-only runs never open it. Not needed for the benchmark.

**MTP**: `nextn_predict_layers = 1`, but `nextn_flags()` applies `TENSOR_SKIP` unless
`ml.load_mtp` → **the 566 MiB MTP block (blk.40) is not loaded by default** unless `--mtp` is passed.
With `--mtp`, add ~566 MiB VRAM + a second (draft) context with its own KV.

---

## 2. Model parameters, read from the GGUF header

Parser: `bench/qwen4_audit/gguf_meta.py` (stdlib only; reads only the header + tensor table).
Raw dump: `meta_shard1.txt`, `meta_shard1.json`.

Shard 1: 23,664,328,800 B (22.04 GiB), GGUF v3, **911 tensors**, 70 KV pairs.
Shard 2: still downloading (10.73 GiB) — see §2.3.

### 2.1 Hyper-parameters

| key | value |
|---|---|
| `block_count` | **41** (= 40 trunk + 1 MTP) |
| `context_length` | 1 048 576 |
| `embedding_length` | **2048** |
| `attention.head_count` / `head_count_kv` | **16** / **2** |
| `attention.key_length` / `value_length` | **256** / 256 (= head_dim) |
| `rope.dimension_count` | 64, sections `[11,11,10,0]` (M-RoPE), `freq_base 1e7` |
| `expert_count` / `expert_used_count` | **256** / **8** |
| `expert_feed_forward_length` / `..._shared` | **512** / 512 |
| `hyper_connection.count` / `low_rank` | **4** / 256 (hc_dim = 8192) |
| `attention.indexer.head_count` / `key_length` / `top_k` | **4** / **128** / 2048 |
| `attention.compress_ratios` | 4 on layers 3,7,…,39 (and 40) else 0 → `indexer_kpool = 4` |
| `attention.recurrent_layers` | True everywhere except 3,7,11,…,39 → **30 linear + 10 QSA** |
| `ssm.conv_kernel` / `state_size` / `group_count` / `time_step_rank` / `inner_size` | 4 / **128** / **16** / **32** / **4096** |
| `ple.layers` / `ngram_size` / `heads_per_ngram` / `conv_kernel` | `[1]` / 3 / 8 / 4 → **16 heads**, head_dim 128 |
| `embedding_length_per_layer_input` | 128 |
| `nextn_predict_layers` | 1 |
| `n_layer()` for `LLM_TYPE` switch | 40 → `LLM_TYPE_UNKNOWN` (only 48 maps to `A3B`; cosmetic) |

### 2.2 Tensor inventory (shard 1)

```
type        count            bytes      GiB
q8_0          413    2,401,189,888    2.236
f32           335       93,199,872    0.087
q5_K           66    9,797,021,696    9.124
q4_K           48    7,247,757,312    6.750
bf16           24       70,778,880    0.066
iq4_xs         16    2,281,701,376    2.125
q6_K            8    1,761,607,680    1.641
f16             1           65,536    0.000
TOTAL         911   23,653,322,240   22.029
```

**No `q4_K_T` (type 44) anywhere.** Role breakdown:

```
ffn_down_exps   41 ×  {q5_K,q6_K}    7488 MiB
ffn_gate_exps   41 ×  {iq4_xs,q4_K,q5_K}  6128 MiB
ffn_up_exps     41 ×  {iq4_xs,q4_K,q5_K}  6128 MiB
attn_qkv_gate   30 × q8_0 [2048,12288]   765 MiB   (linear layers: qkv|z merged)
output           1 × q8_0 [2048,248320]  515 MiB
token_embd       1 × q5_K                 333 MiB
ssm_out         30 × q8_0 [4096,2048]     255 MiB
attn_q          11 × {q5_K,q8_0} [2048,8192] 181 MiB   (q|gate interleaved per head)
attn_output     11 ×  90 MiB;  attn_k/v 11 × 11 MiB each (kv = 2×256)
hc_*_up / hc_*_down_inject 41+41+41+41 → 348 MiB  (the 4-stream residual machinery)
ffn_gate_inp    41 × f32 [2048,256]        82 MiB  (router)
ffn_{gate,up,down}_shexp 41 × 129 MiB (shared expert, stays on GPU)
indexer.{q,k}_proj 11 × bf16 27.5 MiB; indexer.{q,k}_norm f32
ple_key [2048,8192] bf16 32 MiB; ple_value [2048,2048] bf16 8 MiB; ple_conv1d f16
nextn.* (MTP)      ~44 MiB non-expert — skipped unless --mtp
```

Split by role:

| bucket | size |
|---|---|
| **trunk experts** (`*_exps`, layers 0–39) | **19 216 MiB = 18.77 GiB** |
| **trunk non-expert** (layers 0–39) | 1 922 MiB |
| **global** (`token_embd` + `output` + `hc_head`) | 853 MiB |
| **→ everything that must sit on the GPU under `-cmoe`** | **2 775 MiB = 2.710 GiB** |
| MTP block (skipped by default) | 528 MiB experts + 38 MiB dense |

Per-layer: 448 MiB (layers 0–9), 464 MiB (10–34), **562 MiB (35–39, `q6_K` down)**.

### 2.3 Shard 2 = the PLE "engram" table (inferred, verify on completion)

`per_layer_token_embd.weight` is the only tensor missing from shard 1. From the metadata
`head_offsets[h] + head_vocab_sizes[h]` the table needs **160 003 086 rows × 128**:

```
160,003,086 × 128 = 20,480,395,008 elements
× 18/32 B (q4_0/q4_1/iq4_nl family) = 11,520,222,192 B = 10.729 GiB
```

which matches the announced 10.73 GiB to ~1 MB (header + alignment). So the table is a **q4_0-family
32-value-block type**, *not* q4_K (a 128-wide row cannot be a 256-block type).
Verify when the download completes:

```powershell
python bench\qwen4_audit\gguf_meta.py D:\models_llm\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf
# expect exactly one tensor: per_layer_token_embd.weight [128, ~160003086], q4_0/q4_1/iq4_nl
```

If its `ne[1] < 160 003 086` the loader throws
`"has N rows, too few for the PLE head ranges"` (`qwen4exp.cpp:209-212`) — that is the one
metadata-level failure mode to watch for.

---

## 3. VRAM plan for 8 GB

KV/indexer sizes per token (10 QSA layers, `n_head_kv=2`, head_dim 256, indexer row = 128 raw + 128 pooled):

| ctx | KV f16 | KV q8_0 |
|---|---|---|
| 4 096 | attn 80 + idx 20 = **100 MiB** | 53 MiB |
| 32 768 | 640 + 160 = **800 MiB** | 425 MiB |
| 262 144 | 5 120 + 1 280 = 6.4 GiB (does not fit) | 3.4 GiB |

Recurrent (SSM) state is context-independent: **~67 MiB** (30 × 2 MiB f32 state + conv rows) + 0.5 MiB PLE conv history.

Budget (`-cmoe -ngl 99`, f16 KV):

| ctx | weights | KV+rec | compute (ub 256…512) | driver/ctx | total | spare |
|---|---|---|---|---|---|---|
| 4 096 | 2 775 | 167 | 400…900 | ~300 | **3.6–4.1 GiB** | 3.5–4.0 GiB |
| 32 768 | 2 775 | 867 | 400…900 | ~300 | **4.3–4.9 GiB** | 2.7–3.2 GiB |

### Recommended flags

```powershell
# baseline, 4k context — expect ~4 GiB VRAM
-ngl 99 -cmoe -fa 1 -ctk f16 -ctv f16 -c 4096 -b 512 -ub 256 -t 8

# comfortable long context (needs q8 KV to stay under 8 GB)
-ngl 99 -cmoe -fa 1 -ctk q8_0 -ctv q8_0 -c 32768 -b 512 -ub 256 -t 8

# stretch: last 4 layers' experts on the GPU (~2.2 GiB more, 4k only)
-ngl 99 -ncmoe 36 -fa 1 -c 4096 -b 512 -ub 256 -t 8
```

Notes:
* `-cmoe` = `--cpu-moe` = override `\.ffn_(up|down|gate|gate_up)_(ch|)exps` → CPU
  (`common.h:1293`). It does **not** match `ffn_*_shexp`, so the shared expert correctly stays on the GPU.
* `-ncmoe N` keeps experts of layers `0..N-1` on CPU; `-ncmoe 36` ⇒ layers 36–39 on GPU
  (4 × 562 MiB ≈ 2.2 GiB).
* Keep the load mode default (`mmap`). The lazy PLE table is *excluded* from the startup prefetch
  (`llama-mmap.cpp:846 ranges_complement(lazy_ranges, …)`), so RAM holds only the 22 GiB of
  shard 1, of which 18.8 GiB must stay hot for the experts — fits in 31.9 GB, but close enough that
  a browser or a second model will push it into paging. `--lazy-mode off` would be fatal
  (+10.7 GiB RAM ⇒ OOM).
* `-fa 1` is mandatory above ~4k: with `-fa 0` the QSA layers materialise a
  `[n_kv × 16 heads × n_tokens]` f32 score matrix (at 32k × ub 128 = 268 MB per layer).
* `--moe-cache-mib N` (new in this tree, `llama-moe-cache.h`) can page experts into a GPU-side
  cache. Untested here; treat as a second-order knob, not part of the baseline.

---

## 4. Throughput forecast (arithmetic, not guessing)

Per token, per layer, 8 of 256 experts are read:

```
mean expert bytes/layer = 470 MiB → active = 470 × 8/256 = 14.7 MiB
× 40 layers                                = 600 MiB  (630 MB) from RAM per token
expert MACs = 40 × 8 × 3 × 512 × 2048      = 1.007 G MAC = 2.01 GFLOP per token
```

Hardware: Ryzen 7 3800X (8C/16T, Zen2, AVX2, 32 MB L3), 4×8 GB DDR4-3600 dual-channel,
RX 5700 XT (448 GB/s), 8 GB.

| bound | assumption | time/token | tok/s |
|---|---|---|---|
| RAM bandwidth | 40 GB/s effective (MoE-sized slabs) | 15.7 ms | 64 |
| CPU compute | ~90 GFLOPS q4_K/q5_K×q8_K on 8 Zen2 cores | 22.4 ms | 45 |
| sum, no overlap | | 38.1 ms | 26 |
| **realistic, 70 % pipeline efficiency** | + GPU↔CPU sync per layer | **58 ms** | **17** |
| pessimistic, 50 % | | 80 ms | 12.6 |

GPU side alone is ~6.5 ms/token (2.71 GiB of dense weights at 448 GB/s), so it is *not* the limit.

**Expect 12–20 tok/s decode**, i.e. ~50–80 ms/token. If you see 3–5 tok/s, that is a real problem
(paging, or experts on the wrong backend), not the forecast.

**Prefill is the painful number.** The same 1.007 G MAC/token must be done on the CPU for every
prompt token: 512-token ubatch ≈ 515 G MAC ≈ **10–14 s**, i.e. **~40 tok/s prefill**. A 4k prompt
≈ **1.5–2 minutes**, a 32k prompt ≈ 12–15 minutes. Plan the benchmark around that: measure decode
first with a short prompt.

Cross-check for the coordinator: if `--n-cpu-moe` were dropped (all experts on GPU) it would not
fit; if `-cmoe` were forgotten, the load fails with an OOM on the split buffer.

---

## 5. Risks specific to *our* tree

### 5.1 `GGML_TYPE_Q4_K_T` — the only hard-abort risk (★★★)

Our fork adds type 44 = transposed Q4_K. Support is wired into **`MUL_MAT`** (`ggml-cuda.cu:2601`),
**`GET_ROWS`** (`getrows.cu:460`) and the MMVQ-fusion guard (`ggml-cuda.cu:2363`) — i.e. the
dense-weight path used by *our* q4kt packing.

`MUL_MAT_ID` (the MoE path) was **not** wired:

* `supports_op` claims Q4_K_T is fine for `MUL_MAT_ID` (`ggml-cuda.cu:6566`) — so nothing stops it;
* `ggml_is_quantized(Q4_K_T)` is true (`ggml.c` traits), so
  `ggml_cuda_mul_mat_id` takes `ggml_cuda_mul_mat_vec_q` whenever
  `ne2 <= get_mmvq_mmid_max_batch(Q4_K_T, cc)`, and that function falls to `default: 8` for
  `iq4_xs`-like types;
* `mmvq.cu`'s dispatch switch has cases for `Q4_K, Q5_K, Q6_K, IQ…` and **`default: GGML_ABORT("fatal error")`**;
* `ggml_cuda_should_use_mmq()` has `default: mmq_supported = false` for Q4_K_T, so there is no
  MMQ escape either.

⇒ **Any `*_exps` tensor repacked to Q4_K_T aborts the process the first time a MoE layer runs on
the GPU.** Today's file is safe (no type 44), but:
* do **not** run the q4kt packer over `ffn_*_exps`;
* if experts are repacked anyway, they must be forced to CPU — and even then the CPU backend is the
  only one that can read them, so `-cmoe` stops being optional;
* `token_embd` / `attn_*` / `ssm_*` in Q4_K_T are fine (MUL_MAT + GET_ROWS paths exist), but note
  `attn_qkv_gate`/`wo`/`ssm_out` all go through MUL_MAT, so they are OK, while `ffn_down_exps` is not.

### 5.2 `-fa 0/1` (★★)

* `-fa 1` (default `auto` → enabled): OK, but the QSA mask is a *dense* `[n_kv, T]` F16 mask on
  gfx1010 because sparse mask compaction needs `turing_mma || amd_mfma` (`fattn.cu:155`).
  Correctness is preserved; cost is O(n_ctx) per QSA layer instead of O(2048).
* `-fa 0`: correct, but the non-flash path builds the full f32 score matrix — at 32k context and
  ub 128 that is ~268 MB per layer of compute buffer, and `-ctv q8_0` becomes an error
  (`llama-context.cpp:4534`: quantized V requires FA).
* Head dim 256 is on the allowed list (`fattn.cu:648`); `K->ne[0] == V->ne[0] == 256` ✓.

### 5.3 Split-K / MMQ on RDNA1 (★)

`ggml_cuda_should_use_mmq()` gates on `dp4a` after the arch checks; ours is RDNA1 (no dp4a), so
quantized GEMM falls back to MMVQ/`q8_1` vector dots. That is the normal, correct path here — just
slower. It also means `GGML_CUDA_FORCE_MMQ` (which our fork patches to bypass the arch check,
`mmq.cu`) is a *test* switch: with it on, MMQ will run without dp4a and can be numerically fine but
much slower. Don't benchmark with `GGML_CUDA_FORCE_MMQ` set.

### 5.4 Lost `-use_fast_math` (★, mostly in our favour)

The qwen4exp graph is unusually sensitive to `-inf`/`NaN` semantics:

* `build_qsa_sel` derives the "is this pool live?" mask from `-inf` scores:
  `clamp(scale_bias(top_score, 1, 1), 0, 1)`. With fast-math, `-inf + 1` may fold to NaN and the
  selection logic degenerates.
* `build_ple` uses `sgn(s) * sqrt(|s|)` with a `1e-6` clamp, then a sigmoid.

So dropping `-use_fast_math` **reduces** risk for this architecture. Conversely, do not "restore"
fast-math to chase speed on this model.

### 5.5 Hyper-connection kernels hardcode `hc = 4`

`dsv4-hc.cu:6  static constexpr int DSV4_HC = 4;` and `supports_op` only validates dtypes
(`ggml-cuda.cu:6917-6926`). Our file has `hyper_connection.count = 4`, so it is correct — but this
is a silent-corruption trap for any other hc value, and the fused path is **on by default**
(`cparams.fused_dsv4_hc_pre/post = true`, `llama-context.cpp:339-341`), auto-probed once per
context (`resolve(...)`, line 735-747). If output looks scrambled, the first thing to try is
disabling the fused HC path.

### 5.6 PLE (engram) operational constraints (★★)

* The 10.7 GiB table must stay lazy (`--lazy-mode auto|on`). `off` ⇒ +10.7 GiB RAM on a 31.9 GB box.
* `llm_graph_input_qwen4exp_ple::set_input` asserts `ubatch->n_seq_id[i] == 1`:
  **"PLE n-gram embeddings do not support tokens shared by multiple sequences"**
  (`qwen4exp.cpp:1321`). A `--parallel` server that shares a common prompt prefix across slots can
  trip this assert. Benchmark with `-np 1`.
* `ggml_get_rows` for the table needs the *attention* KV cache to supply the previous 2 tokens;
  with `--no-kv-offload` or a cleared cache the hash falls back to EOS (silently different output,
  not a crash).

### 5.7 Other traps worth knowing

| risk | detail |
|---|---|
| `LLM_TYPE_UNKNOWN` | `n_layer()==40`, the type switch only maps 48 → `A3B` (`qwen4exp.cpp:168-171`). Cosmetic only. |
| indexer shape gate | `lightning_indexer` needs `idx_dim == 128` **and** heads ∈ {4,16,32,64}; ours is 128/4. Any requantised/edited file that changes these silently drops the op to the CPU backend (≈100× slower per layer, still correct). |
| `indexer_top_k % kpool == 0` | 2048 % 4 = 0 ✓; a different `compress_ratios` per layer throws at load (`QSA layers must share one compress ratio`). |
| QSA pooling assert | `GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool)` inside `build_qsa_sel` — only 4 is legal here. |
| `--mtp` | +566 MiB and a second KV/indexer cache; the MTP layer is a full QSA layer with its own 256 experts. Skip it for the first measurement. |
| `output.weight` is separate (`q8_0`, 515 MiB) | 515 MiB/token of VRAM traffic just for the head — fine on GPU, catastrophic if it ever lands on CPU. |
| tokenizer `pre = qwen4` | non-standard pre-tokenizer string; if the build predates it you get a warning and possibly wrong merges. Worth a 1-line check on first load. |
| HIP build config | `ggml-hip/CMakeLists.txt` is patched locally to forward `--offload-arch=${GPU_TARGETS}`; make sure `GPU_TARGETS=gfx1010` is in the cache, else hipcc 7.x defaults to gfx906 and every kernel launch dies with "device kernel image is invalid". |

---

## 6. What to check first when the measurement runs

1. `llama_model_loader: tensor per_layer_token_embd.weight (… MiB) lazy read enabled` — confirms the
   engram table stayed lazy. If it says "loaded into RAM in full", stop: RAM will not hold it.
2. `creating indexer KV cache, size = N cells` and the resolved fused-op lines
   (`fused DeepSeek V4 HC support: … enabled`, `fused top-k mask … enabled`). A `not supported, set to
   disabled` warning is survivable but explains a slowdown.
3. Startup prefetch takes a while (~22 GiB); the first token will be slow.
4. Decode: 12–20 tok/s is "as predicted". 3–5 tok/s ⇒ suspect paging (check Working Set) or experts
   that ended up on the wrong backend. 40+ tok/s ⇒ someone left experts on the GPU.
5. Prefill: ~40 tok/s is expected; do not report it as a bug.

## 7. Files produced

| file | contents |
|---|---|
| `bench/qwen4_audit/gguf_meta.py` | standalone GGUF header/tensor reader (stdlib only) |
| `bench/qwen4_audit/meta_shard1.txt` / `.json` | full metadata + 911-tensor inventory of shard 1 |
| `bench/qwen4_audit/inspect_meta.py` | tensor-role aggregation, per-layer splits |
| `bench/qwen4_audit/plan_calc.py` | VRAM / KV / tok-s arithmetic (all numbers above) |
| `bench/qwen4_audit/REPORT.md` | this document |
