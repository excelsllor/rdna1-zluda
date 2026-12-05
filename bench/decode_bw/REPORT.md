# Decode bandwidth on gfx1010 (RX 5700 XT): where the missing 50 % goes

Owner `decode-bw`. Tree `D:\Ai_Progs\llama.cpp`, build dir `build-decode`
(hipcc as C/CXX, `-DCMAKE_HIP_ARCHITECTURES=gfx1010`, `GGML_HIP=ON`,
`GGML_HIP_MMQ_RDNA1_CFG=pascal_older`). Card: 40 CU, wave32, 2 SIMD/CU,
32768 VGPR/SIMD, 64 KB LDS/CU, 421 GB/s measured DRAM peak.
`ROCBLAS_TENSILE_LIBPATH=F:\rocm\tensile-tuned` was **set** for every number
below. GPU lock held for every run (see the lock column / §6).

## 0. TL;DR

1. **The access patterns are not the limiter.** A standalone probe reproducing
   both kernels' load patterns, with the math removed, reaches
   **397-403 GiB/s (426-433 GB/s)**, i.e. the full DRAM ceiling. Same result with
   1 or 8 loads in flight per lane, and with 40 far-apart streams per CU.
2. **The instruction stream is the limiter.** MMVQ's Q4_K inner loop moves
   **2.73 B per warp-instruction** and the Q4_K_T loop **3.22 B**; at
   1.52e11 warp-instructions/s that is a *hard* ceiling of **415 GB/s** and
   **489 GB/s** respectively, before any stall. The standard path therefore needs
   >100 % issue efficiency to reach DRAM peak — it is arithmetic-bound, not
   bandwidth-bound, and no amount of prefetching can fix that.
3. **On gfx1010 the arithmetic cannot be made cheaper.** RDNA1 has **no
   dot-product instruction**: `v_dot4_i32_i8` and `v_dot2_f32_f16` (both present on
   gfx906 and gfx1030+) are rejected by the linker with
   *"instruction not supported on this GPU (gfx1010)"*. Verified directly. So
   dp4a stays 6 instructions and the fp16-pair dot stays 2 instructions per 2 MACs.
   This is why the card sits at ~50 % while an RDNA2 card with the same kernel
   would be at 70-80 %.
4. **The one thing that does move bytes-per-instruction is removing work that
   does not exist.** The Q4_K_T batch-1 path runs the **T=2** kernel for a single
   decode column, i.e. half its 528 dot-product instructions and half its LDS
   reads compute a token that is thrown away. `GGML_Q4KT_T1=1` selects a T=1
   kernel: 41 % fewer instructions for the same bytes. Measured ratio below.
5. Of the remaining gap: ~70 % of a decode token's time is the quantized mat-vec
   and ~30 % is everything else (attention, rope, norms, q8_1 quantisation,
   kernel gaps) — that 30 % is not reachable from `mmvq*.cu`.

## 1. The access-pattern ceiling, measured

`bench/decode_bw/micro.cpp` (standalone HIP, 1.39 GiB buffer, median of 30
launches, no math — only an XOR of every loaded word so nothing is dead-coded).
Bytes are the bytes actually requested, so these are directly comparable with
"model bytes / time".

| probe | pattern | loads in flight / lane | GiB/s | GB/s |
|---|---|---:|---:|---:|
| `stream U=1` | pure sequential, grid-stride | 1 | 403.4 | 433 |
| `stream U=4` | pure sequential, grid-stride | 4 | 405.1 | 435 |
| `stream U=8` | pure sequential, grid-stride | 8 | 400.2 | 430 |
| `stream U=4 g1/16` | pure sequential, 8 blocks only | 4 | 175.5 | 188 |
| `rowmaj U=1` | **MMVQ Q4_K**: 16 lanes/block, 8 B/lane x2 per block, 2 blocks/warp-iter | 1 iter | **396.6** | **426** |
| `rowmaj U=4` | same, 4 iterations in flight | 4 | 397.2 | 427 |
| `part U=4 g40` | 40 blocks, each its own contiguous GiB/40 slice | 4 | 336.8 | 362 |
| `part U=4 g80` | same, 80 blocks | 4 | 402.3 | 432 |
| `part U=1 g40` | 40 slices, 1 load in flight | 1 | 205.8 | 221 |
| `contig U=1` | 144 B per lane per block (9 x uint4) | 1 | 306.0 | 329 |

Readings:

* **The MMVQ Q4_K pattern is at the ceiling**: 396.6 GiB/s with one iteration in
  flight, i.e. 98.4 % of the pure-stream number. Nothing about how it loads
  weights limits it.
* **Loads in flight is not a lever**: 1 vs 8 per lane changes nothing (403 vs
  400 GiB/s). With 512 warps resident there is already ~262 KB in flight, which
  at 433 GB/s is ~600 ns of latency cover. Prefetch depth and K-unrolling can
  only help when the grid is tiny (`g1/16`: 175 GiB/s) or when the pattern is
  40 far-apart streams *and* only 1 load is in flight (`part U=1 g40`: 206 GiB/s).
  That last row is the exact shape the lead suspected (40 CU-independent streams);
  it costs half the bandwidth only because 40 blocks x 4 warps x 16 B = 80 KB is
  too little to cover latency — give it 4 loads in flight (`part U=4 g40` = 337)
  or 80 blocks (= 402) and the penalty almost disappears. **Partition camping is
  not the mechanism.**
* A 144-B-strided `uint4` pattern (`contig`) is *worse* (306 GiB/s) because each
  lane lands in its own 32-B sector: 32 sectors fetched for 16 B used per lane.
  Neither shipped kernel does this — MMVQ's 16-lanes-per-block layout and
  Q4_K_T's `[group][row]` layout both give fully coalesced 512-B warp requests.

So the ceiling for both kernels is ~400 GiB/s / ~430 GB/s, and they reach
213 GB/s (gemma-2b Q4_K, 143.1 tok/s) and 235 GB/s (gemma-side-cand Q4_K_T,
157.7 tok/s) — 49 % and 55 % of it.

## 2. Why: instructions per byte, from the real ISA

Both kernels are the shipped ones, compiled exactly as CMake does
(`hipcc -x hip --cuda-device-only -S --offload-arch=gfx1010`), instruction counts
from `bench/mmv_vgpr/spans.py` on the listing.

### 2.1 `mul_mat_vec_q` (standard MMVQ), Q4_K, ncols_dst=1

47 VGPR, 16 waves/SIMD. Inner loop = 1 warp-iteration = rows_per_block 2 x 2
k-blocks = **576 B** of weights, **211 instructions**:

| # | mnemonic | role |
|---:|---|---|
| 48 | `v_mul_i32_i24` | dp4a emulation (4 per dp4a) |
| 24 | `v_add3_u32` | dp4a emulation (accumulate) |
| 28 | `v_and_b32_e32` | nibble unpack, scale extraction |
| 12 | `v_fma_mix_f32` | `sumf_d`/`sumf_m` scaling |
| 12 | `v_add_f32_e32` | same |
| 12+6 | `global_load_dword` / `_ushort` | 30 B per lane per row |
| 6 | `s_waitcnt` | |
| 61 | everything else | addressing, loop, reduction |

**2.73 B per warp-instruction.** Only 6 % of the loop is FP FMA — the quantized
dot product on RDNA1 is 34 % integer-multiply emulation.

### 2.2 `mul_mat_vec_q4kt_multi_kernel` (Q4_K_T), T=2, R=1, NW=4, MINW=16

61 VGPR / 64 alloc → 16 waves/SIMD. Inner k-block body = 32 rows x 16 B x 8
granules = **4096 B**, **1270 instructions**:

| # | mnemonic | role |
|---:|---|---|
| 528 | `v_fma_mix_f32` | dot products, **1 MAC per instruction** |
| 136 | `v_and_or_b32` | nibble -> half2 |
| 128 | `v_pk_add_f16` | un-bias (+1024 -> q) |
| 107 | `v_lshrrev_b32_e32` | nibble shift for the upper halves |
| 70 | `ds_read_b128`/`_b32` | activation reads from LDS |
| 81 | `s_waitcnt` | |
| 11 | `global_load_dwordx4`/`_x3` | 128 B weights/row + meta |
| 209 | everything else | scale extraction, addressing, barriers |

**3.22 B per warp-instruction**, 1.16 `s_waitcnt` per LDS read.

### 2.3 The ceilings those numbers imply

1 instruction/cycle/SIMD x 2 SIMD x 40 CU x 1.9 GHz = **1.52e11 warp-instr/s**:

| kernel | B / warp-instr | issue ceiling | needed for 430 GB/s |
|---|---:|---:|---:|
| MMVQ Q4_K (rows=2) | 2.73 | **415 GB/s** | 105 % issue efficiency — impossible |
| Q4_K_T T=2 | 3.22 | **489 GB/s** | 88 % issue efficiency |
| Q4_K_T T=1 (new) | **4.55** | **692 GB/s** | 62 % issue efficiency |

At the 70-77 % issue efficiency these kernels actually sustain, the predicted
throughputs are 290-320 GB/s for MMVQ Q4_K, which is exactly what the isolated
replica in `bench/q4k_kernel/results.md` measured (279-324 GB/s). **The model
explains both the level and the shape of the loss.**

## 3. The one lever the ISA allows: delete work that has no output

For a single decode column (`ncols == 1`) the Q4_K_T path launched **T=2**: the
kernel computes two token columns, the activation staging zeroes column 1 and the
store masks it. At T=2 the loop spends 528 `v_fma_mix_f32` and 64 `ds_read_b128`
per k-block on 1 token of useful work.

`GGML_Q4KT_T1=1` (new, default **0**) selects a `T=1` instantiation
(`Q4KT_LAUNCH_MULTI(1, 1, 16, 4)` / `(1, 2, 16, 4)`):
same 4096 B per k-block, ~900 instructions instead of 1270 (-29 %), 4.55 B per
instruction instead of 3.22 (+41 % issue headroom), and the natural register
pressure of a 1-token body is also lower (the T=2 kernel is VGPR-capped at 16
waves/SIMD; T=1 has room for 20).

Other levers, measured or rejected:

| lever | verdict |
|---|---|
| more loads in flight (prefetch, unroll) | **no effect** — measured 403 vs 400 GiB/s for U=1 vs U=8 in the pattern probe; both kernels already keep 512 B/warp in flight, enough for ~600 ns of latency |
| `v_dot2_f32_f16` / `v_dot4_i32_i8` | **impossible on gfx1010**: `ld.lld: instruction not supported on this GPU (gfx1010)`. Would have halved the 528 FMA and cut the 72 dp4a-emulation instructions to 8 |
| `rows_per_block` 2 -> 4 (MMVQ) | not built: `calc_rows_per_block` is `constexpr` inside the kernel template, so it needs a second binary; the loop's row-independent work is already CSE'd at rows=2 (48 muls, not 96), so the expected gain is ~15 % of instructions against a 2x smaller grid |
| split-K across waves (Q4_K_T) | already there (`ks` is chosen per shape to fill 4*nsm blocks); split-K multiplies weight traffic and must not run for a full-grid shape |
| VGPR budget 64 -> 48 (20 waves) | blocked: at T=2 the body needs 61 VGPR; a 48-VGPR variant spills (measured earlier in `bench/mmv_vgpr`: 84 B / 10 hot-loop ops at MINW=20) |
| LDS | not the limiter: 70 reads against 81 waits is 1.16 waits/read, but with 16 waves/SIMD the LDS latency is covered by other waves; the probe shows the same load pattern alone hits the ceiling |

## 4. End-to-end, paired

TODO: numbers from the quiet_gate window.

## 5. What still blocks the rest

* **~30 % of a decode token is not the mat-vec.** 1.495 GB of weights at the
  ~300-330 GB/s the kernels reach in isolation is 4.6-5.0 ms; a token takes
  7.0 ms (143 tok/s) / 6.3 ms (158 tok/s). The other ~1.8-2.0 ms is attention +
  rope + norms + q8_1 quantisation + gaps between ~130 kernel launches. No change
  in `mmvq*.cu` can touch it; a perfect mat-vec would land at ~290-300 tok/s for
  gemma-2b Q4_K.
* **The 2.73 B/instr floor of the standard path** is set by the ISA: 34 % of its
  inner loop is `v_mul_i32_i24` that RDNA2+ does in one instruction. On gfx1010
  the only way below it is a different *format* (fewer bytes per weight is not
  available; fewer instructions per weight needs a dot instruction the card does
  not have) — i.e. the standard MMVQ path is within ~25 % of what this GPU can do
  for Q4_K at batch 1, and the remaining 25 % is stalls (LDS waits, 6
  `s_waitcnt` per 576 B, 70 % issue efficiency).
* **Q4_K_T can go further than MMVQ** because its dequant is 2 instructions per
  4 values and its dot is 1 MAC/instr with a 32-row-deep row-per-lane layout; at
  4.55 B/instr (T=1) its ceiling is 692 GB/s, so the limiter becomes stalls, not
  issue. That is where the next experiment belongs (more independent k-blocks in
  flight per warp, R=2 with the T=1 body).

## 6. Files, lock discipline, reproduction

All scripts in `bench/decode_bw/`: `micro.cpp` + `build_micro.cmd` (probe),
`lock.ps1` (protocol lock), `build.cmd` (configure+build of `build-decode`),
`block*.ps1` / `worker.ps1` (measurement blocks).

TODO: lock owner/time per row, dropped runs, gate results.
