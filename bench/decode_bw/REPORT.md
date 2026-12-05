# Decode bandwidth on gfx1010 (RX 5700 XT): measured ceilings, ISA, and what is left

Owner `decode-bw`. Tree `D:\Ai_Progs\llama.cpp`, build dir `build-decode`
(hipcc as C/CXX, `-DCMAKE_HIP_ARCHITECTURES=gfx1010`, `GGML_HIP=ON`,
`GGML_HIP_MMQ_MFMA=ON`, `GGML_HIP_NO_VMM=ON`, `GGML_HIP_GRAPHS=ON`,
`GGML_HIP_MMQ_RDNA1_CFG=pascal_older`). Card: 40 CU, wave32, 2 SIMD/CU,
32768 VGPR/SIMD, 64 KB LDS/CU, 421 GB/s measured DRAM peak.
**`ROCBLAS_TENSILE_LIBPATH=F:\rocm\tensile-tuned` was set for every number in
this report.** All runs below were taken with the GPU lock held; the lock block
is recorded per section. No default was flipped.

Status: **first pass, session cut short by the machine owner.** Sections 1-4 are
measured, §5 is the honest reading of those numbers, §6 is what is *not* measured
and the order I would attack it tomorrow.

---

## 0. TL;DR

1. **Achieved bandwidth, measured on this build** (bytes/token = 1.4926 GB of
   quantized weights):

   | model | decode kernel | tg128 | achieved | % of 421 GB/s | % of the 433 GB/s probe |
   |---|---|---:|---:|---:|---:|
   | gemma-2b Q4_K_M | `mul_mat_vec_q` (MMVQ) | 143.11 ± 2.22 tok/s | **213.6 GB/s** | 50.7 % | 49.3 % |
   | gemma-side-cand (Q4_K_T) | `mul_mat_vec_q4kt_kernel` (GEMV) | 156.72 ± 2.83 tok/s | **234.0 GB/s** | 55.6 % | 54.0 % |

   pp512 in the same windows: 2037 ± 117 (gemma-2b, tuned Tensile active) and
   1057 ± 39 (side-cand). Both match the baselines in the task, so the build is
   sound and prefill was not regressed.

2. **The access patterns are not the limiter.** A math-free probe of both
   kernels' load patterns reaches **397-403 GiB/s (426-433 GB/s)** — the DRAM
   ceiling. Same number with 1 or 8 loads in flight per lane, and with 40
   far-apart streams per CU. **The partition-camping / row-swizzle hypothesis was
   tested and it is not the mechanism** (§3.3).
3. **On gfx1010 the arithmetic cannot be made cheaper.** RDNA1 has **no dot
   instruction**: `v_dot4_i32_i8` and `v_dot2_f32_f16` (both on gfx906 and
   gfx1030+) are rejected at link time with
   *"instruction not supported on this GPU (gfx1010)"*. So dp4a stays 6
   instructions per 4 MACs and the fp16-pair dot stays 2 instructions per 2 MACs.
   This is the single most important hardware fact for this task.
4. **Instruction count is not the limiter either — at least not for Q4_K_T.**
   Three variants of the Q4_K_T decode path with 3.22, 4.55 and 6.00 bytes per
   warp-instruction (a 1.9x spread) all land within 0.2 % of each other at
   ~156.5 tok/s (§4). That is the decisive measurement of this session: it rules
   out the instruction-stream explanation for that path and points at the
   per-warp dependency chain plus occupancy.
5. **A concrete, cheap, still-untested lever follows from the numbers**: the
   Q4_K_T decode kernel (GEMV) is **SGPR-limited to 9 waves/SIMD (45 %)** while
   using only 48 VGPR — i.e. it has ~104 VGPR of *free* headroom to hold 8
   granule loads per k-block in flight instead of 1 (§5.2, §6 item 2).

---

## 1. Achieved bandwidth, measured

Lock blocks: `decode-bw` 22:55:16 (gemma-2b baseline), 22:59:14 (side-cand
baseline), 22:49:30 and 22:56:17 (paired A/B windows). 0/8 runs dropped in every
`quiet_gate` window; foreign GPU load 6.5-7.2 %, CPU 4-9 % at the gate.

```
gemma-2b-it.Q4_K_M.gguf   pp512 2037.25 ± 116.50    tg128 143.11 ± 2.22
gemma-side-cand.gguf      pp512 1057.22 ±  38.86    tg128 156.72 ± 2.83
```

Bytes read per token: the file is 1.39 GiB = 1.4926 GB of quantized weights and
at batch 1 every weight is touched once (activations add ~0.2 %, KV cache is
negligible at 128 tokens). So

* 143.11 tok/s x 1.4926 GB = **213.6 GB/s**, 50.7 % of the 421 GB/s ceiling;
* 156.72 tok/s x 1.4926 GB = **234.0 GB/s**, 55.6 % of the ceiling.

That reproduces the task's numbers (143.1 / 157.7) on my own build, so the rest
of the report is anchored to a baseline I can re-measure tomorrow.

---

## 2. ISA evidence

Compiled exactly as CMake does:
`hipcc <ninja flags> -x hip --cuda-device-only -S --offload-arch=gfx1010`,
then `bench/mmv_vgpr/spans.py` for the loop histogram and
`bench/rga_study/kd_parse.py` for VGPR/SGPR/waves.

### 2.1 `mul_mat_vec_q` — the standard MMVQ decode kernel (gemma-2b Q4_K)

Mangled `_ZL13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0ELb0E...` (Q4_K,
ncols_dst = 1, no fusion). **47 VGPR, 16 waves/SIMD.**

Inner loop = one warp-iteration = rows_per_block 2 x 2 k-blocks = **576 B**,
**211 instructions** -> **2.73 B per warp-instruction**.

| # | mnemonic | role |
|---:|---|---|
| 48 | `v_mul_i32_i24` | dp4a emulation (4 per dp4a) |
| 24 | `v_add3_u32` | dp4a emulation (accumulate) |
| 28 | `v_and_b32_e32` | nibble unpack, scale extraction |
| 12 | `v_fma_mix_f32` | `sumf_d`/`sumf_m` scaling |
| 12 | `v_add_f32_e32` | same |
| 12 + 6 | `global_load_dword` / `global_load_ushort` | 30 B per lane per row — **4-byte and 2-byte loads, no `dwordx4`** |
| 6 | `s_waitcnt` | one per ~1.6 loads |
| 61 | rest | addressing, loop, warp reduction |

Two things to note: the loads are narrow (8 B per lane per block, which is what
the 16-lanes-per-block layout allows, and it is still fully coalesced at the
32-B-sector level — the probe confirms 396.6 GiB/s for exactly this pattern),
and **34 % of the loop is integer-multiply emulation**.

### 2.2 `mul_mat_vec_q4kt_kernel<4>` — the actual Q4_K_T decode kernel (GEMV)

This is what runs at `ncols_dst == 1` for `gemma-side-cand`
(`ggml_cuda_q4kt_use_gemv()`, default on gfx1010). **48 VGPR, 84 SGPR ->
9 waves/SIMD = 45 % occupancy, limiter = SGPR.**

Inner loop = one k-block per lane-row, 32 rows per warp = **4608 B**,
**768 instructions** -> **6.00 B per warp-instruction**.

| # | mnemonic | role |
|---:|---|---|
| 256 | `v_mul_i32_i24` | dp4a emulation |
| 128 | `v_add3_u32` | dp4a emulation |
| 80 | `v_mov_b32_e32`, 79 `v_and_b32_e32`, 42 `v_lshrrev_b32_e32` | unpack / addressing |
| 32 + 16 | `v_fma_mix_f32`, `v_fmac_f32`, 16 `v_cvt_f32_i32` | scaling |
| 9 | `global_load_dwordx4` | **128-bit, 16 B per lane = 512 B per warp per load** |
| - | (no LDS at all) | |

**50 % of this loop is the dp4a emulation.** 9 x 128-bit loads per k-block, each
consumed immediately after it is issued.

### 2.3 `mul_mat_vec_q4kt_multi_kernel` — the Q4_K_T prompt/MMV kernel

| variant | VGPR | SGPR | waves | instr / k-block | B / warp-instr |
|---|---:|---:|---:|---:|---:|
| T=2, R=1, MINW=16 (shipped) | 61 | 33 | 16/20 | 1270 | 3.22 |
| **T=1, R=1, MINW=16 (new)** | **55** | **32** | **18/20** | ~900 | **4.55** |

T=2 body: 528 `v_fma_mix_f32` (1 MAC per instruction), 136 `v_and_or_b32` +
128 `v_pk_add_f16` + 107 `v_lshrrev_b32` (dequant), 70 `ds_read*`, 81
`s_waitcnt` (1.16 waits per LDS read), 11 global loads.

### 2.4 The ceilings these numbers imply

1 instr/cycle/SIMD x 2 SIMD/CU x 40 CU x 1.9 GHz = **1.52e11 warp-instr/s**.

| kernel | B / warp-instr | issue-limited ceiling | for 433 GB/s |
|---|---:|---:|---:|
| MMVQ Q4_K (MMVQ, rows=2) | 2.73 | **415 GB/s** | 104 % issue efficiency — impossible |
| Q4_K_T multi, T=2 | 3.22 | 489 GB/s | 89 % |
| Q4_K_T multi, T=1 | 4.55 | 692 GB/s | 63 % |
| Q4_K_T GEMV (decode) | 6.00 | 912 GB/s | 47 % |

The isolated kernel replica in `bench/q4k_kernel/results.md` measured 279-324
GB/s for the MMVQ Q4_K shapes, i.e. 67-78 % of its 415 GB/s ceiling — the model
predicts the right level. At the *end-to-end* level only 51 % of that ceiling
appears because ~30 % of a decode token is spent outside the mat-vec (§5.3).

---

## 3. The access-pattern ceiling, measured (and the camping hypothesis, refuted)

`bench/decode_bw/micro.cpp`: standalone HIP, 1.39 GiB buffer, 30 launches,
median, **no math** (every loaded word is XORed into an accumulator so nothing is
dead-coded). GiB/s over bytes actually requested, so directly comparable with
"model bytes / time". 403 GiB/s = 433 GB/s.

| probe | pattern | in flight / lane | GiB/s | GB/s |
|---|---|---:|---:|---:|
| `stream U=1` | sequential grid-stride | 1 | 403.4 | 433 |
| `stream U=4` | sequential grid-stride | 4 | 405.1 | 435 |
| `stream U=8` | sequential grid-stride | 8 | 400.2 | 430 |
| `stream U=4 g1/16` | sequential, only 8 blocks | 4 | 175.5 | 188 |
| `rowmaj U=1` | **MMVQ Q4_K pattern** (16 lanes/block, 8 B x2, 2 blocks/warp-iter) | 1 iter | **396.6** | 426 |
| `rowmaj U=4` | same, 4 iterations in flight | 4 | 397.2 | 427 |
| `part U=4 g40` | **40 blocks, each its own contiguous GiB/40 slice** | 4 | 336.8 | 362 |
| `part U=4 g80` | same, 80 blocks | 4 | 402.3 | 432 |
| `part U=4 g128` | same, 128 blocks | 4 | 403.5 | 433 |
| `part U=1 g40` | 40 slices, 1 load in flight | 1 | 205.8 | 221 |
| `part U=8 g40` | 40 slices, 8 loads in flight | 8 | 401.5 | 431 |
| `contig U=1` | 144 B per lane per block as 9 x uint4 | 1 | 306.0 | 329 |

### 3.1 Loads in flight: not a lever

`stream` U=1 / U=4 / U=8 = 403.4 / 405.1 / 400.2 GiB/s. With 512 warps resident
there is already ~262 KB in flight, which at 433 GB/s is ~600 ns of latency
cover. Prefetch depth only matters when the grid is tiny (`g1/16` = 175 GiB/s).

### 3.2 The MMVQ Q4_K pattern is at the ceiling

`rowmaj U=1` = 396.6 GiB/s = 98.4 % of the pure-stream number, **with the exact
access pattern of `vec_dot_q4_K_q8_1`** (16 lanes per 144-B block, 8-B loads at
+0 and +16). Nothing about how MMVQ loads weights limits it.

### 3.3 Partition camping / row swizzle: tested, not the cause

The lead's hypothesis was that 40 CUs each reading a far-apart row region costs
half the bandwidth. The probe reproduces exactly that shape (`part`): each of 40
blocks streams its own contiguous 1/40 of the buffer, so at any instant the 40
streams are ~35 MB apart.

* `part U=1 g40` = **205.8 GiB/s** — this *looks* like the 50 % we are chasing.
* but `part U=4 g40` = 336.8 and `part U=8 g40` = **401.5**, and
  `part U=4 g80` = 402.3, `part g128` = 403.5.

So the 50 % at `g40 U=1` is **Little's law, not camping**: 40 blocks x 4 warps x
16 B = 80 KB in flight cannot cover DRAM latency; give the same 40 far-apart
streams 4-8 loads in flight, or 2 blocks per CU, and the penalty essentially
disappears (401-403 GiB/s). **A row swizzle would not have found anything**; the
real kernels also run with thousands of blocks, not 40. The hypothesis is
answered — it is the first thing the lead asked about, and it is closed.

### 3.4 Access granularity does matter, but neither kernel gets it wrong

`contig` (each lane reads its own 144-B block as 9 x uint4) = 306 GiB/s, i.e.
~25 % below the ceiling, because each lane's first load lands in its own 32-B
sector: 32 sectors fetched for 16 B used per lane. Neither shipped kernel does
this — MMVQ's 16-lanes-per-block and Q4_K_T's `[group][row]` layout both produce
fully coalesced 512-B warp requests.

---

## 4. Levers tried, with paired ratios

All through `bench/quiet_gate.py --rounds 2 --pairs 2 --gpu-max 85 --cpu-max 95
--wait-timeout 420` (one window used 240 s), no `--json`, tuned Tensile set,
lock held. `ratio = cand / base`; ± is the 95 % CI over pair medians.

| # | lever | base -> cand | pp512 ratio | **tg128 ratio** | dropped |
|---|---|---|---:|---:|---:|
| 1 | Q4_K_T **T=1** kernel (delete the wasted 2nd token column) | `GGML_Q4KT_GEMV` default (GEMV) -> `+GGML_Q4KT_T1=1` | — | **1.000 ± 0.012** | 0/8 |
| 2 | same, on the kernel it actually changes: MMV T=2 -> MMV T=1 | `GGML_Q4KT_GEMV=0` -> `+GGML_Q4KT_T1=1` | 1.000 ± 0.002 | **0.998 ± 0.016** | 0/8 |
| 3 | Q4_K_T GEMV -> MMV T=1 (different kernel, same bytes) | default -> `GGML_Q4KT_GEMV=0;GGML_Q4KT_T1=1` | 1.001 ± 0.004 | **1.000 ± 0.007** | 0/8 |

Raw numbers, block 22:56:17: base 156.53 ± 1.1 / cand 156.58 ± 0.23 (test 3);
base 156.65 ± 0.23 / cand 156.28 ± 2.5 (test 2). Block 22:50:32: 155.07 ± 0.87 /
155.08 ± 1.0 (test 1).

Reading: **removing 29 % of the instructions of the Q4_K_T decode path changes
nothing (0.998 ± 0.016).** That kills the instruction-stream explanation for this
path and is the most informative result of the session. It also means the T=1
kernel is *not* a win, and `GGML_Q4KT_T1` stays at its default 0.

### 4.1 Code that came out of this (all env-gated, default = shipped behaviour)

* `ggml/src/ggml-cuda/mmvq-q4kt.cu`: new **T=1 instantiation**
  (`Q4KT_LAUNCH_MULTI(1, 1, 16, 4)` and `(1, 2, 16, 4)`), selected by
  `GGML_Q4KT_T1=1` only when `ncols == 1`. 55 VGPR / 32 SGPR / 18 waves instead of
  61/33/16, ~900 instead of 1270 instructions per k-block (measured on the
  listing). Also fixed the `STEP` template so T=1 uses `STEP=1` (the shipped
  `STEP=2` reads `Alo[r][t+1]` out of bounds when T=1).
* `ggml/src/ggml-cuda/common.cuh`: comment recording that RDNA1 has no
  `V_DOT4_I32_I8` / `V_DOT2_F32_F16` (the emulation is not laziness, it is the
  ISA). **No functional change** — the dot4 experiment was reverted after the
  linker rejected it.

---

## 5. What the numbers say the limiter is

### 5.1 Standard MMVQ (gemma-2b): instruction-bound, and un-fixable on this ISA

2.73 B/warp-instr -> 415 GB/s ceiling at 100 % issue; the isolated kernel gets
279-324 GB/s (67-78 %), end to end 213.6 (51 %). To go faster one needs fewer
instructions per weight (impossible: the card has no dot instruction, and 34 % of
the loop is the dp4a emulation) or more bytes per instruction (rows_per_block
2 -> 4, not built — see §6). This path is within ~25 % of what gfx1010 can do for
Q4_K at batch 1.

### 5.2 Q4_K_T (side-cand): occupancy/latency-bound, with free VGPR headroom

Three kernels with 3.22 / 4.55 / 6.00 B per instruction all run at the same
156.5 tok/s, so instructions are irrelevant here. The GEMV kernel that actually
runs is **SGPR-limited: 84 SGPR -> 9 waves/SIMD (45 %)**, while it uses only 48
VGPR. That is an unusual and *actionable* asymmetry:

* VGPR budget at 9 waves = 32768 / (9 x 32) = 113 VGPR; the kernel uses 48.
  **~64 VGPR are free** — enough to hold all 8 granule loads (+32 VGPR) *and*
  their addresses in flight, without losing a single wave of occupancy.
* Dropping SGPR from 84 to <= 40 would give 20 waves/SIMD (2.2x occupancy). The
  `bench/mmv_vgpr` study already showed 84 -> 30 SGPR is reachable for a related
  kernel by leaning the argument list and recomputing addresses.

Both changes attack exactly the thing that a 1.9x spread in instruction count
failed to move: the serialized `load -> dequant -> dot` chain per warp.

### 5.3 ~30 % of a decode token is not the mat-vec

1.4926 GB at the ~300-330 GB/s the kernels reach in isolation is 4.5-5.0 ms, but
a token at 143.1 tok/s takes 7.0 ms (and at 156.7 tok/s, 6.4 ms). The missing
~1.8-2.0 ms is attention + rope + rmsnorm + q8_1 quantisation + the gaps between
~130 kernel launches per token. **No change in `mmvq*.cu` can touch it**, and it
caps the end-to-end gain: a perfect mat-vec would land at ~290-300 tok/s for
gemma-2b. We never measured that split directly (the per-op timer below exists
but `llama-cli` was not part of the last build).

---

## 6. Not measured / not tested — tomorrow's order

0. **Re-run the two gates on the current binary** (`build-decode` now contains
   the T=1 `STEP` fix, which landed after the gate run). Yesterday's result was
   `test-backend-ops test -o MUL_MAT` = 2/2 backends passed and
   `run_accept.py` = **110/110 PASS** (lock 22:50:38) — on the pre-fix binary,
   whose *default* path is byte-identical, but it must be re-confirmed before any
   default is flipped.
1. **Q4_K_T GEMV prefetch depth (highest expected value, ~1 h).** The kernel has
   ~64 VGPR free at its SGPR-limited 9 waves. Hoist all 8 granule
   `global_load_dwordx4` of a k-block before the dp4a chain (env-gated,
   `GGML_Q4KT_PF=8`), then also try 2- and 4-deep. This is the classic
   load->consume serialization fix and the probe says the traffic itself is fine.
   If it works, do the same in `mmvq-q4kt.cu` (T=1/T=2) and in `mmvq.cu`.
2. **Q4_K_T GEMV SGPR reduction (2-4 h).** Split the kernel into a lean-signature
   variant (7 args) and/or recompute per-granule addresses from one base pointer
   instead of keeping 9 x 64-bit addresses live. Target <= 64 SGPR (12 waves) and
   then <= 40 (20 waves). Read the `bench/mmv_vgpr/REPORT.md` §6 recipe first.
3. **`rows_per_block` for MMVQ Q4_K, 2 -> 4** (needs a second binary, because
   `calc_rows_per_block` is `constexpr` inside the kernel template: build the
   base and the candidate DLL into two dirs and A/B via a `{side}` path
   placeholder in `quiet_gate`). Rationale: 2.73 -> ~3.7 B/warp-instr would lift
   the issue ceiling from 415 to ~560 GB/s. Watch the small-nrows tensors
   (`attn_k/v` = 256 rows, grid 64 blocks) — those must stay at rows=2.
4. **Per-op split of a decode token** (`llama-cli` + `GGML_Q4KT_DEBUG=2` already
   prints per-op us and GB/s for the Q4_K_T path; needs `llama-cli` in the build
   target list). This gives §5.3 as a measured number instead of an estimate, and
   tells us whether the 30 % outside the mat-vec is worth chasing at all.
5. **Only then**: revisit instruction count. With the dot instructions absent,
   the only remaining trick for MMVQ is to move the q4 nibble -> fp16 conversion
   into the *activation* side of the dot (impossible) or to accept a different
   weight layout. For Q4_K_T, the dequant is already 2 instructions per 4 values.

---

## 7. Files, lock, reproduction

`bench/decode_bw/`:

| file | what |
|---|---|
| `micro.cpp`, `build_micro.cmd` | the pattern / partition-camping probe (§3) |
| `build.cmd` | configure + build of `build-decode` (gfx1010) |
| `lock.ps1` | protocol lock (`Take-Lock`/`Release-Lock`), `Set-BenchPath` sets `PATH` + tuned Tensile |
| `block_final.ps1`, `block_perop.ps1`, `block_t1b.ps1`, `worker.ps1` | the measurement blocks above |
| `q4kt_t1.s`, `q4kt_t1.gfx1010.o`, `mmvq.s`, `mmvq.gfx1010.o` | the ISA listings the tables in §2 come from |

Lock discipline: every run was inside a `decode-bw` block, each block released
the lock in a `finally`; the card was contended all evening (qwen4-*,
tensile-regress, decode-lookahead) and one 25-minute attempt to acquire the lock
failed entirely, which is why the plan is only half done. No stray processes and
no lock file are left behind at the end of the session.

`binA/` and `binB/` were leftovers of a first `build-decode` that was configured
**without** `-DCMAKE_HIP_ARCHITECTURES=gfx1010`; hipcc then defaults to gfx906 and
those DLLs cannot run on this card. They have been deleted. (That misconfigured
build cost ~20 minutes and is worth remembering: the CMakeLists only forwards
`--offload-arch` when `CMAKE_HIP_ARCHITECTURES`/`GPU_TARGETS` is set, and without
it hipcc silently targets gfx906.)

`build-decode` is left built and working (llama-bench + test-backend-ops, gfx1010,
T=1 kernel present and `GGML_Q4KT_T1` default 0).

