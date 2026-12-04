# Q4_K_T on MoE: MUL_MAT_ID for 3D expert tensors — analysis, design, implementation

Target: llama.cpp (`ggml-hip`, gfx1010 / RDNA1), `GGML_TYPE_Q4_K_T = 44`.
Everything here was produced without touching the GPU: device-only compile,
`kd_parse.py` / `isa_count2.py` on the gfx1010 code object, and CPU proofs.

Reference model: `D:\models_llm\Qwen4-35B-A3B\` (arch `qwen4exp`, UD-Q4_K_M,
2 shards, 41 blocks):

| property | value |
|---|---|
| experts / used per token | 256 / **8** |
| expert FFN length | 512 |
| `ffn_gate_exps`, `ffn_up_exps` | `[K=2048, N=512, E=256]` |
| `ffn_down_exps` | `[K=512, N=2048, E=256]` |
| expert tensor types | 48× Q4_K (gate/up, blocks 8–31), 51× Q5_K, 8× Q6_K, 16× IQ4_XS |
| 2D Q4_K tensors | **0** (embd is Q5_K, output is Q8_0) |

Consequence: on this particular GGUF only the **48 Q4_K gate/up expert tensors
(≈6.75 GiB)** are eligible for Q4_K_T; `ffn_down_exps` is Q5_K/Q6_K and the
gate/up of blocks 0–7 are IQ4_XS, so they stay stock. The MoE path below is
type-agnostic, but the model-level gain is bounded by that 6.75 GiB subset.
`--mode all --max-dims 3` selects exactly those 48 tensors (the type filter
already skips the others), `--exclude token_embd` is a no-op here.

---

## 1. How llama.cpp executes MoE, and where Q4_K_T falls out

`GGML_OP_MUL_MAT_ID` (`ggml.c:3427`): `as[K,N,E]`, `b[K, n_eu_b, n_tokens]`
(broadcast: `ids->ne[0] % b->ne[1] == 0`), `ids[n_eu, n_tokens]`,
`dst[N, n_eu, n_tokens]`, `id == -1` → zero slot.

Execution, `ggml_cuda_mul_mat_id()` in `ggml-cuda.cu` (order matters):

1. `use_mmq_few = ggml_cuda_should_use_mmq_few(...)` — **HIP: always false**
   (`mmq-few.cu:938`).
2. `if (!use_mmq_few && ne2 <= MMVQ_MAX_BATCH_SIZE /*8*/)` and
   `ggml_is_quantized(src0->type)` and
   `ne2 <= get_mmvq_mmid_max_batch(src0->type, cc)` →
   `ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst)`.
3. `ggml_cuda_should_use_mmq(Q4_K_T, ...)` — **false**: the type is not in the
   MMQ list (`mmq.cu:402`).
4. `ggml_cuda_should_use_mmf(...)` — false for a quantized type.
5. Otherwise the **fallback**: copy `ids` to host, `cudaStreamSynchronize`,
   sort tokens per expert, `get_rows` the activations, then one 2D
   `ggml_cuda_mul_mat()` per expert on `src0_slice` (`data += i02*nb02`,
   `ne[2] = 1`), and scatter the result back (`ggml-cuda.cu:2748-2863`).

Where our type breaks:

| # | place | what happens with Q4_K_T |
|---|---|---|
| 1 | `ggml_backend_cuda_device_supports_op`, `MUL_MAT_ID` type list (`ggml-cuda.cu:6515`, `6566`) | returns **true** → the scheduler puts the op on the GPU |
| 2 | `get_mmvq_mmid_max_batch()` (`mmvq.cu:293`) | default `MMVQ_MAX_BATCH_SIZE = 8` for an unknown type → the MMVQ branch is taken for ≤8 tokens |
| 3 | `mul_mat_vec_q_switch_type()` (`mmvq.cu:1403`) | **no `case GGML_TYPE_Q4_K_T`** → `GGML_ABORT("fatal error")` (`mmvq.cu:1550`). Decode (1 token) and speculation (2–8) die here |
| 4 | `ggml_cuda_mul_mat_id_needs_sync()` (`ggml-cuda.cu:2655`) | for a quantized type and `n_tokens ≤ 8` returns **false** — i.e. it claims "no host sync needed", so the assert at `:2748` passes and the abort above is reached instead of the fallback |
| 5 | >8 tokens | steps 3–4 are skipped and the sorted fallback runs: correct **iff** each expert slice is a self-contained 2D Q4_K_T (`data + i02*nb02`), which is exactly layout A; but it costs a stream sync + host sort per MUL_MAT_ID (×41 layers ×2) |
| 6 | `ggml_cuda_mul_mat()` Q4_K_T branch (`ggml-cuda.cu:2601`) | no `ne[2]/ne[3]` guard in this tree, but every launcher asserts `src0->ne[2] == 1 && src0->ne[3] == 1` (`mmvq-q4kt.cu:619, 706, 726, 819`); a 3D non-MoE MUL_MAT would abort (or, with NDEBUG, silently use expert 0) |
| 7 | fusion | already excluded: `ggml_cuda_should_fuse_mul_mat_vec_q()` returns false for Q4_K_T (`ggml-cuda.cu:2363`), MMQ/GLU fusion needs `ggml_cuda_mmq_fusion_supported(type)` = false |

Also relevant: `mmid.cu` (`ggml_cuda_launch_mm_ids_helper`, `tile_spec`) is the
GPU-side "sort tokens per expert" used by the **MMQ** path. It is not on our
route (MMQ has no Q4_K_T instantiation); it is what a future prefill kernel
would reuse.

Exact list of places touched by this patch:

| file | change |
|---|---|
| `ggml/src/ggml-cuda/ggml-cuda.cu` | +dispatch in `ggml_cuda_mul_mat_id` (before MMVQ/MMQ), +early return in `ggml_cuda_mul_mat_id_needs_sync`, +3D handling in the `Q4_K_T` branch of `ggml_cuda_mul_mat` |
| `ggml/src/ggml-cuda/mmvq-q4kt.cu` | +`mul_mat_vec_q4kt_moe_kernel` (q8_1 GEMV body), +`mul_mat_vec_q4kt_moe_mmv_kernel` (deferred-dequant MMV body, T=1), +`reduce_q4kt_moe_kernel`, +`ggml_cuda_q4kt_moe_can_run`, +`ggml_cuda_mul_mat_vec_q_q4kt_moe`, 3D loop in `ggml_cuda_dequant_q4kt_f16` |
| `ggml/src/ggml-cuda/mmvq-q4kt.cuh` | declarations of the two entry points |
| packer (not in the llama.cpp tree) | `bench/q4kt_moe/q4kt_pack3d.py`: 3D `pack_tensor3`/`unpack_tensor3` |

---

## 2. Expert layout: variant A (per-expert independent 2D matrix) — chosen

**A** (implemented): expert `e` occupies `[e*S, (e+1)*S)`, `S = N*nkb*144 B`,
and inside it exactly the shipped 2D Q4_K_T planes
`[qs 8*N*nkb*16][meta N*nkb*16]`. `S` is the GGUF `nb[2]` of the `[K,N,E]`
tensor, so no other field changes.

**B** (rejected): `[(kb*8+g)*E + e]*N + row` granularity, i.e. experts
interleaved inside every k-block group, with a new expert stride in the hot loop.

| criterion | A | B |
|---|---|---|
| (a) coalescing, lane = output row | warp = 32 rows → **one 512 B contiguous read per granule** (32×16 B), 8 granules + 512 B meta per k-block — identical to the 2D kernel | also 512 B per granule (row still fastest), so **no gain** |
| (a) extra address math | 0 in the loop: one scalar base offset `e*S/16` added to `qsT`/`metaT` before the loop | the group index becomes `(kb*8+g)*E + e` → a vector IMAD per granule (**+8 per k-block**, 1.6–8 % of the 96–113 instr/8-groups hot loop) |
| (b) reuse of existing code | the 2D kernels run **unchanged** (same inner loop); the sorted per-expert fallback (`src0_slice.data += i02*nb02`), `dequant_q4kt_f16`, `GET_ROWS` all keep working | an expert is no longer a contiguous Q4_K_T matrix → the whole 2D family (GEMV, MMV, dequant, get_rows, fallback) needs a new stride parameter: a second kernel family |
| (c) packer work | `for e in range(E): pack_tensor(expert_slice)` — 3 lines forward, 3 back; both use the already-proven 2D permutation | a new permutation over `[E][N][nkb][8][16]` with its own inverse; more code, more ways to be wrong |
| locality argument for B | 8 expert streams per token are `S` apart (Qwen: 512×8×144 = **590 KB**) | streams are `16*N = 8 KB` apart, i.e. 8 streams inside 64 KB |
| does it matter? | each warp already reads 512 B contiguous, and each expert's k-blocks are `16*N` apart in both layouts; streams are read **once**, so no reuse either way; DRAM/L2 behaviour is set by the 512 B granule, not by inter-stream distance | no measurable mechanism |

Numbers behind "no gain": per k-block a warp issues 9 × 512 B = 4.5 KB of
contiguous reads in both layouts (8 qs granules + 1 meta), so the coalescing
width is 512 B in both; B's only difference is the *distance between
independent streams*, and with `S = 590 KB` vs `64 KB` both stay within a
handful of 4 KB DRAM pages per warp — the kernel is stream-limited, not
TLB-limited.

**Decision: A.** It changes 3 lines of packer, 0 instructions in the load path,
and keeps the 2D path (including the >16-token fallback) valid for 3D tensors.

---

## 3. What is implemented

All bench files are in `bench/q4kt_moe/`; the llama.cpp patch is generated from
them and checked with `git apply --check` (exit 0).

| file | role |
|---|---|
| `q4kt_pack3d.py` | packer copy: `--max-dims 3` now actually packs 3D `[K,N,E]` experts (one 2D permutation per expert), `--reverse` restores byte for byte, `--mode experts` (`_exps`) added |
| `mmvq-q4kt.cu` | kernel copy: two MoE kernels + reduce + `can_run` + launcher; 3D `dequant_q4kt_f16`; occupancy-based split-K for the MoE grid |
| `mmvq-q4kt.cuh` | declarations |
| `llama-cpp-q4kt-moe.patch` | the three-file patch for the llama.cpp checkout (415 + 13 + 37 lines) |
| `sync_kernel.py` | rebuilds the bench `.cu` from the *current* tree + the three MoE edits (the tree is shared; another agent had a CUDA/ZLUDA branch in it when this started, so the patch is generated against the reverted tree) |
| `mkpatch.py` | writes the unified diff with `a/`…`b/` paths |
| `cpu_model.py` | numpy proof: 3D repack reversibility, kernel addressing, ids routing, dst placement |
| `pack_roundtrip.py` | end-to-end packer test on a real GGUF (3D expert + 2D tensor) |
| `build.ps1` | device-only build, `kd_parse` table, `isa_count2` counts, CPU proof |

Dispatch contract (`ggml_cuda_q4kt_moe_can_run`, also used by
`ggml_cuda_mul_mat_id_needs_sync`, so the "no sync / CUDA graphs allowed"
promise and the launch decision are the same predicate):

* `src0->type == Q4_K_T`, `ids->type == I32`, `src1`/`dst` F32;
* `src0->ne[2] > 1`, `ne[2..3]` of src1 = 1, K % 256 = 0,
  `nb[1] == nkb*144`, `nb[2] == nb[1]*ne[1]` (layout A);
* `ids[ne0] == dst->ne[1]`, `ids->ne[1] == dst->ne[2]`, `src1->ne[2] == ids->ne[1]`,
  `ids->ne[0] % src1->ne[1] == 0`, `src1->nb[2] == src1->nb[1]*src1->ne[1]`;
* `n_tokens ≤ 16` (Q4KT_MOE_MAX_TOKENS), `ncols = n_tokens*n_eu ≤ 65535`.

Kernels (one block per `(token, slot)` column = "one expert per block", as in
`mul_mat_vec_q_moe`; `grid = (ceil(N/128), ncols, ksplit)`, `block = 128`):

* `mul_mat_vec_q4kt_moe_kernel<4>` — the existing q8_1 GEMV body, expert base
  offset from `ids`, `-1` writes zeros, split-K + `reduce_q4kt_moe_kernel`.
* `mul_mat_vec_q4kt_moe_mmv_kernel<4>` — the deferred-dequant MMV body
  (`q4kt_fill` + `q4kt_mmv_c_rt<1,1,1>`), f32 activations staged in LDS, same
  expert/ids/dst mapping. **Default** (`GGML_Q4KT_MOE_MMV=1`); the q8_1 variant
  is selected with `GGML_Q4KT_MOE_MMV=0`.
  `STEP` must be 1 here: the T=8 body batches `STEP` tokens per LDS read, and
  with `T=1`, `STEP=2` would read the next token's LDS slot and index
  `acc[t+1]` out of bounds.  The excess rows of the last block (`N` not a
  multiple of 128) are clamped to `N-1` for the loads and only their store is
  skipped, because they must reach the `__syncthreads()` inside the k-block
  loop — an early `return` there would be a divergent barrier.  The block is
  the same `(32, NWARPS)` as the GEMV kernel, so the flat thread id is
  `threadIdx.y*32 + lane`.

3D `MUL_MAT` (non-MoE) now dequantizes the whole tensor (one launch per expert)
and recurses into the F16 path instead of hitting the `ne[2] == 1` assert;
before the patch such an op silently used expert 0.

---

## 4. Static metrics (gfx1010 code object, block 128, `kd_parse.py`)

| kernel | VGPR | SGPR | priv | vspill | waves/SIMD | limiter | instr per 8-granule body (`isa_count2`) |
|---|---|---|---|---|---|---|---|
| 2D GEMV M=1 `q4kt_kernel<4>` | 48 | 84 | 0 | 0 | 9 | SGPR | 96.0 |
| 2D MMV T=8 `multi_kernel<8,1,4,16,1>` | 64 | 42 | 12 | 2 | 16 | waves cap | 167.8 (8 tokens) |
| **MoE GEMV** `moe_kernel<4>` | **51** | 94 | 0 | 0 | 8 | SGPR | **96.4** |
| **MoE MMV** `moe_mmv_kernel<4>` | **59** | 46 | 0 | 0 | **16** | waves cap | **112.9** |
| MoE reduce `reduce_q4kt_moe_kernel` | 6 | 18 | 0 | 0 | 20 | waves cap | — |

Reading:

* Both MoE kernels are **VFGR ≤ 64** (51 / 59) with **no spills**.
* The MMV MoE kernel reaches **16 waves/SIMD** = the same occupancy class as
  the 2D MMV `T=8` kernel; the q8_1 GEMV body is SGPR-limited (84→94 SGPR,
  9→8 waves) exactly like its 2D twin — the extra uniform parameters (ids,
  expert stride, two dst strides, n_eu/ne11) cost 6 VGPR and one wave.
* Instruction count of the q8_1 MoE body is **96.4 vs 96.0** per 8 granules
  (+0.4 %): the ids lookup and the expert offset are outside the hot loop.
  The MMV body costs 112.9 because it also stages one token's 256 activations
  into LDS per k-block (5.1 LDS/8 granules); the 2D MMV number is not
  comparable directly — its 167.8 covers 8 tokens (≈21/token), this one covers
  one (112.9, of which ~9 is the fill).
* Why not `T>1` per block: with `T` tokens sharing one expert the weights are
  read once per `T` tokens, but in `MUL_MAT_ID` the `T` outputs of a token are
  *different experts*, and different tokens rarely pick the same expert
  (256 experts, top-8). Grouping requires the GPU-side sort (`mm_ids_helper`
  /`tile_spec`), i.e. the MMQ path. Per-column is what upstream's
  `mul_mat_vec_q_moe` does as well (one block per token, expert per block).

Split-K for the real shape: `N=512, K=2048 → nkb=8, ncols=8 (1 token × 8)`,
`bx=4`, `bx*ncols=32 < 2*nsm=80` → `ks = ceil(4*40/32) = 5 → kb_per_split=2 →
ks=4`, so the decode grid is `4 × 8 × 4 = 128` blocks instead of 32.

Build/verify command (no GPU, ~2 min):
`powershell -NoProfile -File bench\q4kt_moe\build.ps1`.

---

## 5. CPU proof (`cpu_model.py`, `pack_roundtrip.py`)

`cpu_model.py` — ALL CHECKS PASSED (exit 0):

* **T1 byte reversibility** of the 3D repack: `pack_tensor3` → `unpack_tensor3`
  is bit-identical for `(E,N,nkb) = (1,64,2) (2,64,2) (3,17,1) (8,128,4)
  (2,1,2)`; SHA256 of input and restored tensor printed identical
  (e.g. `0cac26c38f26a684` for the 8×128×4 case), per-expert slices equal the
  2D pack of that expert.
* **T2 expert stride**: `N*nkb*144` == the GGUF `nb[2]` of `[K,N,E]`, and
  packed expert `e` occupies exactly `[e*S, (e+1)*S)`.
* **T3 kernel addressing**: decoding through the kernel's own index
  expressions (`qs[(kb*8+g)*N + row]`, `meta[(kb*N + row)]`,
  `meta = qs + 8*nkb*N*16`, expert base `e*S`) gives **max |diff| = 0.0**
  against `dequantize_row_q4_K()` on the original logical bytes — 131 072
  values, 512 blocks.
* **T4 ids routing**: for `(tokens, n_eu, ne11) = (1,8,1) (1,4,1) (3,4,1)
  (5,4,2) (16,8,1)`, with duplicate ids and `-1` slots, the column model
  (`c = it*n_eu+iex`, `expert = ids[c]`, `y column = it*ne11 + iex%ne11`,
  `dst = it*nb2 + iex*nb1`) matches the float64 reference to **0.0**; every
  `-1` slot is exactly zero, every routed slot equals `W[id] @ x[column]`.
* **T5 dst placement**: flat `it*n_eu + iex` reproduces `[N][n_eu][n_tokens]`.
* **T6 launch mapping** (`moe_launch_model`): mirrors the real
  `grid=(ceil(N/128), ncols, ks)`, `block=(32,4)`, `row = blockIdx.x*128 +
  threadIdx.y*32 + lane`, the clamped tail rows (`N=70` is not a multiple of
  128) and the split-K partial/reduce order, for `ks = 1,2,3`.  Equal to the
  reference within 1.4e-14 (float64 summation order only), which pins down the
  coordinate math that the static compile cannot check.  (This test caught a
  real bug during development: the MMV kernel was reading `threadIdx.x` as a
  flat thread id, so with a `(32,4)` block only 32 of 128 rows per block were
  computed; it now uses `threadIdx.y*32 + lane`, the same mapping as the GEMV
  kernel.)

`pack_roundtrip.py` — ALL GGUF CHECKS PASSED on a real file with
`blk.0.ffn_gate_exps.weight [512,64,4]` + a 2D Q4_K tensor: types patched
12→44→12, 82 391 payload bytes differ after the forward pass, and the reversed
file is **byte-identical to the source (SHA256 e3357a49d7047f7c)**;
`--max-dims 2` still refuses the 3D tensor.

The CPU model checks *layout and routing*; the numerical equivalence of the
q8_1/MMV arithmetic is the one already established for the 2D kernels (the
inner body is the same source text).

Two contract details worth pinning down (an independent CPU acceptance set in
`bench/q4kt_accept/` cross-checks them against this file, read-only):

* **Default kernel variant**: the launcher defaults to the **MMV** variant
  (`GGML_Q4KT_MOE_MMV` unset → `use_mmv = 1`); `GGML_Q4KT_MOE_MMV=0` selects the
  q8_1 GEMV variant.  Both compute the same thing, but a benchmark must record
  which one it measured — the A/B in section 6 is exactly that.
* **`src1` broadcast for `ne11 > 1`**: this kernel follows the *CUDA* rule
  `b[:, iex % ne11, t]` (same as `ggml_cuda_mul_mat_id` and
  `mul_mat_vec_q_moe`), not the CPU rule `expert_id % ne11` (`ggml-cpu.c`).  The
  two agree at `ne11 == 1`, which is what the gate/up expert matmuls use; do not
  "fix" the kernel to the CPU rule.

The same suite pins the file statically (`S17–S24`: `it*ne11 + iex%ne11`,
`ids[it*ids_s1+iex]`, `e<0` → zero, `qsT/metaT + e*expert_u4`, the
`ks = ceil(nkb/kb_per_split)` re-derivation, the `ids->ne[0] % src1->ne[1]`
guard, and both points above) and re-checks the real Qwen expert tensor
`ffn_gate_exps [2048,512,256]` (D8).  Latest run: **110/110 PASS**,
`py -3.11 bench\q4kt_accept\run_accept.py --moe-kernel bench\q4kt_moe\mmvq-q4kt.cu`.

`ggml-cuda.cu` with the dispatch was additionally compiled device-only
(`hipcc -fsyntax-only --cuda-device-only`, exit 0).

---

## 6. What remains, and the commands to run on the GPU

Not done here (by instruction: no GPU, no benchmarks):

1. **Real A/B** of `GGML_Q4KT_MOE_MMV=0|1` and of the split-K grid on the
   Qwen shapes; the two kernels are statically equal (51/59 VGPR) but only a
   measurement says which wins per shape (`N=512, K=2048` vs `N=2048, K=512`).
2. **Prefill >16 tokens** still takes the host-sorted per-expert fallback
   (correct, one sync per MUL_MAT_ID). A GPU-sorted MMV/MMQ path with
   `mm_ids_helper` + `tile_spec` is the next step if pp512 matters.
3. `ffn_down_exps` (Q5_K/Q6_K) and the IQ4_XS gate/up are not Q4_K, so the
   model-level decode gain is limited to the 48 Q4_K gate/up tensors (6.75 GiB
   of ~23.8 GiB). A `--mode experts` pack that only touches Q4_K is already
   the default behaviour of the type filter.
4. `test-backend-ops` has no Q4_K_T instantiation; numerical acceptance has to
   come from PPL/logits against the untransposed model, as before.

Suggested sequence (after `git apply bench\q4kt_moe\llama-cpp-q4kt-moe.patch`
and a HIP rebuild):

```bat
:: 1. repack both shards (type filter keeps only Q4_K; 48 tensors, 6.75 GiB)
py -3.11 bench\q4kt_moe\q4kt_pack3d.py --in D:\models_llm\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --out D:\models_llm\Qwen4-35B-A3B\T\Qwen4-35B-A3B-T-00001-of-00002.gguf --mode all
py -3.11 bench\q4kt_moe\q4kt_pack3d.py --in D:\models_llm\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf --out D:\models_llm\Qwen4-35B-A3B\T\Qwen4-35B-A3B-T-00002-of-00002.gguf --mode all
:: reversibility gate before running anything
py -3.11 bench\q4kt_moe\q4kt_pack3d.py --in D:\models_llm\Qwen4-35B-A3B\T\Qwen4-35B-A3B-T-00001-of-00002.gguf --out %TEMP%\back1.gguf --reverse
certutil -hashfile %TEMP%\back1.gguf SHA256   :: must equal the source shard

:: 2. decode / speculation
llama-bench -m Qwen4-35B-A3B-T-00001-of-00002.gguf -ngl 99 -fa 0 -p 1 -n 128 -r 3
llama-bench -m ... -ngl 99 -fa 0 -p 2 -n 1
llama-bench -m ... -ngl 99 -fa 0 -p 4 -n 1
llama-bench -m ... -ngl 99 -fa 0 -p 8 -n 1
llama-bench -m ... -ngl 99 -fa 0 -p 16 -n 1
:: 3. kernel A/B on the same run
set GGML_Q4KT_MOE_MMV=1   & llama-bench ... -p 1 -n 128
set GGML_Q4KT_MOE_MMV=0   & llama-bench ... -p 1 -n 128
set GGML_Q4KT_DEBUG=1     & llama-bench ... -p 1 -n 8    :: per-op nrows/nkb/ks/cols trace
:: 4. prefill (>16 tokens = sorted fallback), and correctness
llama-bench -m ... -ngl 99 -fa 0 -p 512 -n 128 -r 3
llama-perplexity -m ... -ngl 99 -fa 0 -c 512 --chunks 1 -f bench\q4k_kernel\ppl_text.txt
```

Acceptance criteria: decode and M=2..16 not slower than the stock Q4_K model on
the same GGUF; PPL equal to the untransposed base within fp noise; no
`q4_K_T` abort; CUDA graphs still captured at decode (the dispatch returns
"no sync" for the MoE path, so `ggml_cuda_mul_mat_id_needs_sync` must stay
false there — if the graph is rejected, `GGML_Q4KT_DEBUG=1` will show the
fallback instead of the MoE kernel).
