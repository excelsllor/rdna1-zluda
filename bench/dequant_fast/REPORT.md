# The dequant pass vs the GEMM on the dequant+hipBLAS route — RDNA1 (gfx1010)

Owner: `dequant-fast`. Card: RX 5700 XT, gfx1010, 40 CU, wave32/wave64, 8176 MiB, no
MFMA/WMMA/`v_dot`/`dp4a`. Tree: `D:\Ai_Progs\llama.cpp` @ `5a09582-dirty`, own build dir
`build-dequant` (never `build-scratch`, never `build-cuda`).

Measurement discipline: every timed comparison is paired through `bench/quiet_gate.py` in one
window, preceded by a CPU-quiet gate (`clang|hipcc|ninja|cmake|ld.lld` absent and CPU < 20 % on
consecutive probes) because three other HIP builds share the box. The lock state is quoted for
every block. Absolute tok/s are lower than on a quiet machine; only paired ratios are results.

---

## 0. TL;DR

* **The ~636 tok/s plateau is the GEMM, not the dequant.** The dequantise kernel is
  **4.3 %** of a pp512 pass: with the kernel removed entirely (paired A/B, same window) pp512
  goes 628.50 → 656.47 tok/s, ratio **0.957 ± 0.008**. The other 95.7 % is the fp16 rocBLAS
  GEMM plus attention/norms.
* **A cheaper dequant changes nothing measurable.** The rewritten kernel is **1.44×** faster in
  isolation (24.4 → 16.8 ms per prefill, bit-identical output, 0 of 512,000,000 values
  differing) and end-to-end pp512 moves **0.996 ± 0.005** — i.e. not at all. The in-situ cost
  is memory traffic, not ALU.
* **No type flipped** in the re-measured table (§5): hipBLAS still wins only for Q2_K.
  **Important:** the table's movement since `mmq_cfg` is *not* mine — the hipBLAS column is
  unchanged (0.996 ± 0.005) while the **MMQ column improved ~1.2-2.9×** from other agents'
  work landing in the same tree, which shrank Q2_K's hipBLAS advantage from 3.20× to **1.075×**.
  That rule is now nearly obsolete and the policy table needs re-measuring on the current tree.
* **The lever that does exist is the GEMM compute type, not the dequant.**
  `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32` makes the same route **1.222 ± 0.017×** faster
  (627.24 → 766.67 tok/s on the Q4_K model, same window). That is 22 %, against 0.4 % for the
  whole dequant rewrite. See §6 — it needs its own PPL/regression pass before anyone relies on
  it, but it is the only thing here that can move the MMQ-vs-hipBLAS table.
* The AWQ/exllamav2 fully packed-fp16 conversion was prototyped: 99 vs 111 instructions per
  thread, **1.00×** the wall time of the bit-exact kernel (and not exact). Not shipped.

## 1. What the dequant+hipBLAS route actually does

`ggml_cuda_mul_mat_cublas` (`ggml/src/ggml-cuda/ggml-cuda.cu:2127`) selects
`compute_type = F16` for a quantised `src0` on this card, then
`ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>` (line 1914) does, per call:

1. `src0_alloc.alloc(ggml_nelements(src0))` — an **fp16 copy of the whole weight matrix** from
   the caching pool;
2. `ggml_get_to_fp16_cuda(src0->type)` → `dequantize_row_qX_K_cuda` (`convert.cu:279-325`, one
   kernel launch over all super-blocks);
3. `cublasGemmEx(OP_T, OP_N, …, CUDA_R_16F, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)`;
4. the result stays F16 (gfx1010 is not in the `prefer_f32_output` set — that is
   Volta/RDNA4/CDNA), so a `to_fp32` conversion of the *result* follows.

So the route is exactly `dequantise (read Wq, write Wfp16) → GEMM (read Wfp16, read X, write Y)`,
and the weight matrix is dequantised **once per mul_mat op per forward pass**.

Sizing, from `gguf_inventory.py` (exact GGUF inventory, not an estimate): each pure-quantised
gemma-2b here has **2,506,096,640 weights of a single type**, `output.weight` is tied to
`token_embd.weight`, and `-p 512` computes logits for every prompt token. That is
**9,789,440 super-blocks** and **5.01 GB of fp16 written per prefill**, for all six types.

## 2. The dequant pass measured on its own

`bench/dequant_fast/dequant_bench.cpp` `#include`s the tree's `dequantize.cuh` and
re-instantiates the *same* kernels with the *same* launch geometry as `convert.cu`
(32 threads/block for Q4_K, 64 for the others, one super-block per block), so what is measured
is the shipped kernel. HIP events over 50 launches on 2,000,000 super-blocks (512 M weights,
1 GB of fp16); a store-only kernel of the same output volume is the memory-bound reference.
`ns/superblock` × 9,789,440 gives the per-prefill cost (last two columns).

| type | reference ns/sb | fast ns/sb | store-only ns/sb | speedup | per prefill, ref | per prefill, fast |
|---|---:|---:|---:|---:|---:|---:|
| Q2_K | 1.82 | 1.59 | 1.42 | **1.15×** | 17.8 ms | 15.6 ms |
| Q3_K | 3.24 | 1.68 | 1.42 | **1.93×** | 31.7 ms | 16.4 ms |
| Q4_K | 2.49 | 1.72 | 1.42 | **1.44×** | 24.4 ms | 16.8 ms |
| Q5_K | 2.52 | 1.85 | 1.42 | **1.36×** | 24.7 ms | 18.1 ms |
| Q6_K | 1.94 | 2.05 | 1.42 | 0.94× (not shipped) | 19.0 ms | — |

Window: lock `dequant-fast 15:45:27 10`, 445 s, `bench/dequant_fast/wmicro.log`. The very first
timing of that run was invalidated by a foreign kernel (95 ms instead of 4.97 ms) and the same
kernel re-measured later in the run at 4.97 ms; the table uses the re-measured values. Launch
geometry (`GGML_CUDA_DEQUANT_WARPS` 1/2/4 super-blocks per block) made no difference (<1 %), so
4 is shipped.

Reading it: the reference kernel is **not** memory-bound — Q3_K sits 2.3×, Q4_K 1.75×,
Q5_K 1.77× above the pure-store floor for the same output volume, which is what made a rewrite
worth attempting. Q2_K (1.28×) and Q6_K (1.37×) were already close to the floor, and Q6_K's
rewrite came out *slower*, so Q6_K keeps the upstream kernel.

## 3. What I changed, and why it is cheap on gfx1010

New file `ggml/src/ggml-cuda/dequantize-fast.cuh` (device code) plus an env-gated hook in
`convert.cu`/`convert.cuh` (`GGML_CUDA_DEQUANT_FAST=1`, **default off**). The arithmetic is
deliberately untouched; everything around it changed:

1. **Quant bytes: 8 loads → 1.** The four quant bytes a thread owns are contiguous in the block
   (`qs + 32*il + 4*ir`), so one `global_load_dword` replaces four `global_load_ubyte` calls —
   and the reference fetches each of those bytes **twice** (once per nibble) because the two
   nibble expressions are separate loads that the compiler does not merge across `s_waitcnt`.
2. **Scales: divergent branch → arithmetic.** `get_scale_min_k4()` branches on `j < 4`, which
   is uniform per thread but not per wavefront (`j = 2*tid/8`), so the reference executes both
   sides on every wave and spends 16 branch/exec-mask instructions. The 12 scale bytes are
   warp-uniform: the new code loads them as one `dwordx4` (dm + three dwords) and decodes the
   6-bit fields with shifts and two `v_cndmask`, no divergence.
3. **Stores: 8 × 2 B → 2 × 8 B.** The reference gives every fp16 value its own
   `global_store_short`; for Q4_K consecutive lanes are 8 bytes apart, so each such instruction
   puts 16 useful bytes in a 64-byte span. The new code builds each `half2` in a register
   (`v_fma_mixlo_f16` ×2 + `v_lshlrev`/`v_or`) and writes `global_store_dwordx2`. Memory
   instructions per thread for Q4_K: **26 → 4**.
4. **Bit-exact by construction and by test.** Every value is still `float(d*q) - m` rounded to
   fp16 once, compiled to the same `v_fma_mixlo_f16` the reference uses. The microbench
   `memcmp`s the full output against the reference kernel on every run: **0 of 512,000,000
   values differ, for all five types, in both geometries**. `test-backend-ops` 2724/2724,
   `run_accept.py` 110/110, PPL identical — §7.

Attribution: putting two dequantised values in one 32-bit register and storing them together is
the technique from llm-awq's `dequantize_s4_to_fp16x2` (MIT, MIT HAN Lab) and exllamav2's
`dot22` (MIT, turboderp); the header carries the comment.

## 4. ISA counts (hipcc `--offload-arch=gfx1010 -O3 --offload-device-only -S`)

Static counts of the kernel body (`isa_probe.cpp` → `isa_probe_dev.s`, counted by
`count_isa.py`). "per 32 weights" = insn/thread × threads per super-block / 8. The store-only
kernel (same output volume, no quant maths, 32 threads) is 26 insns/thread = **104 per 32
weights**, the floor for anything that has to write the fp16 copy.

| type | thr/sb | ref insn/thr | ref per 32 w | fast insn/thr | fast per 32 w | change | mem insns/thread |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q2_K | 64 | 87 | 696 | 83 | 664 | −5 % | 9 → 7 |
| Q3_K | 64 | 139 | 1112 | 111 | 888 | −20 % | 11 → 6 |
| Q4_K | 32 | 150 | 600 | 111 | 444 | **−26 %** | **26 → 4** |
| Q5_K | 64 | 153 | 1224 | 114 | 912 | −25 % | 22 → 5 |
| Q6_K | 64 | 101 | 808 | 89 | 712 | −12 % | 14 → 12 |
| (store floor) | 32 | 26 | 104 | — | — | — | 3 |

The instruction count understates the Q4_K win: 22 of the 39 removed instructions were memory
operations, on a kernel the microbench shows to be LSU/ALU-bound — which is why −26 %
instructions becomes 1.44× wall time.

**The llm-awq / exllamav2 packed variant** (Q4_K only, `dequant_bench2.cpp`): gather adjacent
bytes into the two half lanes with `v_perm_b32`, convert int4 → half2 with
`v_and_or_b32 | 0x64006400` + `v_pk_add_f16(-1024)` (exactly `dequantize_s4_to_fp16x2`), apply
the scale with `v_pk_fma_f16` — **99 insns/thread (396 per 32 weights)**, 1.52× fewer than the
reference, 11 % fewer than the bit-exact version. **It is 1.00× the wall time of the bit-exact
kernel** (1.73 vs 1.72 ns/sb) and it is *not* exact (`d = dall*sc` needs up to 17 significant
bits, fp16 keeps 11). Conclusion for gfx1010: `v_fma_mixlo_f16` already fuses int→f32 →
scale/min → f16 in a single instruction, so the packed conversion saves ALU that this kernel
does not bottleneck on, and `v_pk_mul_lo_i16` does not exist on this chip. Do not take the
exactness hit.

## 5. Ratio table, re-measured with the cheaper dequant

`ratio = hipBLAS/dequant ÷ MMQ`, pp512, pure-quantised gemma-2b, paired (`--rounds 2 --pairs 2`,
bootstrap 95 % CI over pair medians). base = MMQ forced with
`GGML_CUDA_MMQ_TYPE_OVERRIDE=<type>=mmq`, cand = `<type>=cublas` + `GGML_CUDA_DEQUANT_FAST=1`.

Window: locks `dequant-fast 16:24:44 12` (Q2_K, Q3_K, Q4_K) and `dequant-fast 16:26:29 12`
(Q5_K, Q6_K), binaries built from this tree at **15:28**. 0/8 dropped runs in every row.

| type | MMQ pp512 | hipBLAS+fast pp512 | ratio | 95 % CI | old ratio (`mmq_cfg`, older tree) |
|---|---:|---:|---:|---:|---:|
| Q2_K | 587.14 | 631.14 | **1.075** | ± 0.012 | 3.203 |
| Q3_K | 952.76 | 635.58 | **0.667** | ± 0.008 | 0.650 |
| Q4_K | 977.63 | 638.61 | **0.653** | ± 0.003 | 0.777 |
| Q5_K | 962.89 | 633.05 | **0.657** | ± 0.005 | 0.828 |
| Q6_K | 930.60 | 631.77 | **0.679** | ± 0.008 | 0.836 |

**No type flipped.** hipBLAS still wins only for Q2_K, and Q4_K/Q5_K/Q6_K stay on MMQ.

**But read the columns carefully — my change did not move this table, the MMQ side did.**
The hipBLAS column is where my work lives, and §6 measures it directly:
628.41 (fast kernel) vs 630.82 (upstream kernel), ratio 0.996 ± 0.005, i.e. unchanged, and the
whole column sits at 631–639 just as it did in the earlier report (633.1–639.6). The MMQ column
has, however, moved a long way since `bench/mmq_cfg/REPORT.md` was written — Q2_K 199.2 → 587.1,
Q4_K 822.9 → 977.6, Q5_K 769.2 → 962.9, Q6_K 764.3 → 930.6, while Q3_K stayed at ~953-974. That
is other agents' MMQ work landing in the same tree (it is not a dequant effect: the hipBLAS side
did not move), and it is the reason the old 3.20× Q2_K advantage has collapsed to **1.075×**.

That collapse is the real policy news here, and it is not mine to claim: **the shipped
`Q2_K, dense_max_batch = 32 → hipBLAS` rule now buys 7.5 %, not 3.2×**, and if the MMQ side keeps
improving the way it just did, that rule will flip. I have flagged this to `mmq-rdna1-cfg` and to
the lead; whoever re-measures the policy table must use the current tree, not the 2026-12 report.


## 6. The split of the 636 tok/s plateau, and the one lever that does move it

All from one window (lock `dequant-fast 16:18:12 12`, `bench/dequant_fast/wsplit.log`), pure
Q4_K gemma-2b, pp512, `-fa 0`, 2 rounds × 2 pairs, 0/8 dropped runs each:

| A/B | base | cand | ratio | reading |
|---|---|---:|---:|---|
| dequant kernel **skipped** → present | 656.47 ± 5.4 | 628.50 ± 3.5 | **0.957 ± 0.008** | the dequant is **4.3 %** of pp512 |
| upstream kernel → fast kernel | 630.82 ± 5.5 | 628.41 ± 2.8 | 0.996 ± 0.005 | a 1.44× faster kernel is worth **0.4 %** |
| compute type **F16 → F32** | 627.24 ± 4.0 | 766.67 ± 6.7 | **1.222 ± 0.017** | the GEMM itself is the plateau |

So **dequant ≈ 4.3 %, GEMM + attention/norms ≈ 95.7 %** of the 636 tok/s plateau. The dequant is
~35 ms of an ~815 ms pass; removing the kernel does not slow the GEMM down, so that 35 ms is
genuinely the kernel plus its memory-traffic interference with the GEMM.

Why a 1.44× faster kernel shows nothing: at 4.3 % of the total, 1.44× is worth 1.3 % at most,
and the part of the kernel that got faster is not the part that costs in situ — the writes of
the fp16 copy (5.01 GB per prefill) are unchanged. The measured 0.4 % sits at the edge of the CI
and should be read as "no effect".

**The lever.** `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32` moves the *same* route from 627 to
767 tok/s on this model: 22 %, five times the dequant's entire share, and it does not touch the
dequant at all — rocBLAS's F32-compute path is much better tuned on gfx1010 than its
F16-accumulate path, and it still wins even though the dequant then has to write fp32 copies
(10 GB instead of 5 GB per prefill). This was *not* my task and it needs its own PPL and
dispatch/regression pass (PPL under that configuration, `tg128`, the MoE path, and the
`prefer_f32_output` branch at `ggml-cuda.cu:2016`), but it is the only thing in this report that
can move the MMQ-vs-hipBLAS table.

A note on what is *not* in this section: I also wrote an isolated rocBLAS GEMM microbench
(`bench_gemm.cpp`, same TN/F16 shapes as the model) to split the remaining 95.7 % into
GEMM-vs-attention. Its timings came out above the card's peak FLOP rate (e.g. 0.027 ms for a
2048×512×2048 F16 GEMM = 162 TFLOP/s against a 19.5 TFLOP/s peak), i.e. the harness was
measuring launch/queue time rather than the GEMM, and I could not make it trustworthy inside
this task's budget. The split above therefore rests on the in-situ A/B, which is the stronger
measurement anyway: it is the real model, the real shapes and the real rocBLAS calls, differing
only in whether the dequant kernel is enqueued.

## 7. Correctness gates

| gate | result |
|---|---|
| microbench `memcmp` fast vs reference, 5 types × 512 M values | **0 differences** (bit-exact) |
| `test-backend-ops test -o MUL_MAT`, default dispatch | **2724/2724 passed** |
| `run_accept.py` | **110/110 PASS**, 0 FAIL (24.6 s) |
| `llama-perplexity -b 512`, gemma-2b Q4_K_M, hipBLAS route forced, upstream kernel | **PPL = 42.5833 ± 2.23081** |
| the same with the fast kernel | **PPL = 42.5833 ± 2.23081** (identical, 24 chunks) |
| the same on the shipped MMQ route (reference point) | PPL = 42.3073 |

`ppl_corpus.txt` is a deterministic 2.1 MB concatenation of the llama.cpp and Zluda markdown
docs; the absolute PPL is meaningless on that corpus, only the before/after identity matters.
The two routes give different PPL (42.58 vs 42.31) — a property of the two kernels, unchanged by
this work.

One pre-existing gap was found and **is not caused by this change**: `test-backend-ops` with
every K-quant forced onto the hipBLAS route aborts in `GGML_ASSERT(convert_func != nullptr)` at
`ggml-cuda.cu:1967`, because `ggml_get_to_fp16_nc_cuda()` has **no K-quant cases** (only
Q4_0/Q4_1/Q5_0/Q5_1/Q8_0), so a non-contiguous K-quant `src0` cannot be dequantised at all. It
reproduces with `GGML_CUDA_DEQUANT_FAST=0` (upstream kernels) — see `wcorr3.log`. Note this is
reachable from the *shipped* Q2_K → hipBLAS rule if a Q2_K weight is ever non-contiguous.

## 8. Verdict

1. **The MMQ-vs-hipBLAS policy should not change because of the dequant.** The dequant is 4.3 %
   of the plateau and a 1.44× cheaper kernel is worth 0.4 %. Even an infinitely fast dequant
   only moves Q4_K from 0.78 to 0.81: reaching parity would need 182 ms of the 815 ms pass, and
   the whole dequant is 35 ms. Keep the policy table as it is.
2. **But the table itself is stale and should be re-measured by whoever owns it.** On the
   current tree Q2_K's hipBLAS rule is worth 1.075× (not 3.20×) because the MMQ side improved,
   and Q4_K's MMQ advantage grew from 1.29× to 1.53×. Nothing in that is a dequant effect —
   see §5 — but a rule measured at 3.2× and now worth 7.5 % should not be left unexamined.
3. **Q2_K keeps its hipBLAS rule**, and gets the least benefit from the rewrite — Q2_K's dequant
   is already the cheapest of the five (1.82 ns/sb, 1.28× the store floor).
3. **The 636 plateau is a GEMM problem.** Anyone who wants the dequant route to compete must
   attack the fp16 rocBLAS GEMM; the cheapest measured step in that direction is
   `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32` (+22 %), a configuration change, not a kernel.
4. **Do not ship dequantise micro-optimisations in the hope of moving this table.** The fast
   path is available, off by default, bit-identical, and it makes the kernel 1.15–1.93× faster
   in isolation. That matters for the *next* step (task §4: fusing the dequant into the GEMM
   would remove the 5.01 GB of fp16 writes per prefill, and only then does the ALU saving
   become the limiting factor) — but fused dequant+GEMM is a much larger change than this one,
   and on the numbers above it is the only dequant-side change that could matter.

## 9. Files touched, flags, and what the next agent needs to know

| file | change |
|---|---|
| `ggml/src/ggml-cuda/dequantize-fast.cuh` | **new**, device side: `dq_sb_q2_K/q3_K/q4_K/q5_K/q6_K` + the branchless `scale_min_k4_pair` |
| `ggml/src/ggml-cuda/convert.cu` | +132/−2: one 3-line hook in `ggml_get_to_fp16_cuda()` and a self-contained §"bench/dequant_fast" block at the end (env reading, 5 kernels, launchers). Q6_K is deliberately left on the upstream kernel |
| `ggml/src/ggml-cuda/convert.cuh` | +4: the `ggml_get_to_fp16_cuda_fast()` declaration |

Nothing else in the tree was touched: not `mmq*`, not `ggml-cuda.cu`, not `vecdotq.cuh`, not
`dequantize.cuh`. `git status` for this work is exactly those three paths.

Flags (all env, all default-off → byte-identical upstream behaviour when unset):

* `GGML_CUDA_DEQUANT_FAST=1` — use the new kernels for Q2_K/Q3_K/Q4_K/Q5_K.
* `GGML_CUDA_DEQUANT_WARPS=<1|2|4>` — super-blocks per block (default 4; no measurable effect).
* `GGML_CUDA_DEQUANT_QK=skip` — **debug only**: skip the dequantise kernel for quantised types so
  the GEMM reads a stale buffer. Numerically wrong by construction; it exists to measure the
  dequant share (§6). Never use it for anything else.

Two things for the next agent on this tree:

1. I briefly had a separate `convert-dequant-fast.cu` and folded it into `convert.cu` at ~15:20,
   because a new `.cu` file requires a CMake re-glob and anyone whose build dir was already
   configured would have hit an undefined `ggml_get_to_fp16_cuda_fast` at link time. **If your
   build dir was configured between 15:05 and 15:22, re-run cmake once.**
2. The CUDA branch was **not** compiled (`build-cuda` is off-limits). The new device code uses
   only portable half2 intrinsics (`__halves2half2`, `__float2half_rn`, `uint2`, plain integer
   arithmetic) and no HIP-only builtins, but that is a reasoned expectation, not a verified
   build.

