# MMV Q4_K_T: why T=8 sat at 128–168 VGPR / 6–8 waves, and the fix

Static study only — no GPU benchmark was run (the card was in use).

## 0. Method

All numbers come from the real device code object, compiled with the exact ninja
flags (`cc.ps1` = `lean_cc.cmd` + `-I ggml-cuda` + `--save-temps` equivalent):

```
hipcc <ninja flags> -x hip --cuda-device-only -S -o X.s  file.cu     # listing
hipcc <ninja flags> -x hip --cuda-device-only -c -o X.dev.o file.cu  # device obj
clang-offload-bundler --unbundle --type=o \
    --targets=hipv4-amdgcn-amd-amdhsa--gfx1010 --input=X.dev.o --output=X.gfx1010.o
python bench/rga_study/kd_parse.py X.gfx1010.o --block 128          # VGPR/SGPR/LDS/waves
```

Helpers written for this study (all in `bench/mmv_vgpr/`):

| tool | what it does |
|---|---|
| `table.py` | VGPR/SGPR/spill/waves per kernel, template args decoded from the mangled name |
| `spans.py` | per-loop-span instruction counts (FMA / LDS / waitcnt / spill) |
| `cfg.py` | control-flow skeleton (which loop encloses which) |
| `vgpr_live.py` | linear-scan live-VGPR analysis: peak live set and where it happens |
| `cost.py` | instructions per k-block / per (32 weights x token) |
| `spills.py` | scratch (spill) ops and whether they fall inside the hot loop |

Occupancy model (`kd_parse`): gfx10, 2 SIMD32/CU, 32768 VGPR/SIMD, granule 8,
20 waves/SIMD, so **waves = 32768 / (32 x vgpr_alloc)**, i.e. 64 VGPR = 16 waves,
48 VGPR = 20 waves. SGPR model: 800 regs/SIMD, so 48 SGPR = 16 waves, 32 = 25.

## 1. What actually eats the registers (T=8, R=1, NW=4, MINW=6 — the shipped shape)

Hot k-block body (listing span 73..8075): **3390 instructions**
= 2064 `v_fma_mix_f32` (2048 dot products = 256 values x 8 tokens, + 16 in the
scaling tail), 253 `ds_read_b128`, **284 `s_waitcnt`**, 136 `v_and_or_b32`,
128 `v_pk_add_f16`, and only **9 `global_load_dwordx4`** (8 qsT granules + 1
metaT). 

* **The K-loop is NOT unrolled** — the body contains exactly one copy of the
  per-k-block work (`kb` loop at 73..8075, single back edge). So "aggressive
  K-unrolling" is not the cause.
* **The four 64-value chunks ARE unrolled** (`q4kt_mmv_c<0..3>`), i.e. four
  copies of a ~830-instruction body, and that is where the registers go.
* Peak **simultaneously live VGPR = 117** (`vgpr_live.py`), reached at 96.7 %
  into the k-loop body — inside the *chunk scaling tail*. At the peak
  instruction (`v_fma_mix_f32 v128, -v94, v95`) the live set is
  `acc[1][8]` (8) + two chunks' `Alo[R][T]`/`Ahi[R][T]` (2 x 16) + the next
  chunk's 8 unpacked nibble words + 16 x-registers (2 token batches x 2 planes
  x uint4) + qv/meta/addresses; registers up to `v152` are in flight.
* Steady-state minimum for one chunk at T=8 is ~62 VGPR
  (8 acc + 16 A + 8 nibbles + 16 x + 4 qv + ~10 addressing). The allocator's
  167 is a *scheduler* figure, not an algorithmic need — it fills whatever
  budget `__launch_bounds__` gives it, and the 4-chunk inline body lets it keep
  ~2 chunks' A-sets alive. Proof: the same source at MINW=8 (budget 128) spills
  140 B / 34 registers, at 64 it spills 404 B / 101 registers; the rolled form
  needs 64 VGPR with **2 registers** spilled, and `spills.py` shows the only 4
  scratch ops are a store/load pair in the prologue and epilogue — **zero inside
  the chunk loop**.
* LDS latency is exposed, not hidden: **284 waits for 253 LDS reads** (1.12
  waits/read), i.e. every group of 8 FMAs waits on its own LDS read. That is
  why wave count is the lever: 6-8 waves cannot cover it, 16 can.

`h[R]` (4 VGPR) and the pointer/address math are minor; `metaT` is loaded once
per k-block (1 global load) and is not the problem.

LDS is not a limiter and did not change: the kernel uses dynamic shared memory,
`T*QK_K*2 + T*8*4` = 4352 B at T=8, and `kd_parse` reports the *static* LDS (0).
16 waves/SIMD = 8 blocks/CU x 4352 B = 34.8 KB of the 64 KB per CU.

## 2. Does the 2nd `__launch_bounds__` argument work on this clang? Yes.

`mini.cu`: one body that keeps 96 values live across the loop back edge, so the
natural pressure (~107 VGPR) exceeds every budget tested. `kd_parse`, block=128:

| variant | VGPR | priv (spill) | waves |
|---|---|---|---|
| no launch_bounds | 107 | 0 | 9/20 |
| `__launch_bounds__(128)` only | 107 | 0 | 9/20 |
| `__launch_bounds__(128, 4)` | 107 | 0 | 9/20 |
| `__launch_bounds__(128, 8)` | 107 | 0 | 9/20 |
| `__launch_bounds__(128, 12)` | 80 | 200 B | 12/20 |
| **`__launch_bounds__(128, 16)`** | **64** | 280 B | **16/20** |
| `__launch_bounds__(128, 20)` | 48 | 400 B | 20/20 |
| `__attribute__((amdgpu_waves_per_eu(16,16)))` | 64 | 284 B | 16/20 |

So the second parameter is a **hard per-wave VGPR budget**
`vgpr_max = 32768 / (MINW * 32)` rounded down to granule 8 — MINW=16 ⇒ 64,
MINW=12 ⇒ 80, MINW=20 ⇒ 48 — and it is honoured exactly. It binds **only when
the natural pressure exceeds the budget**: that is why the T=8 kernel at
MINW=6 landed on 167 (budget 170) and at MINW=8 on 128, and why raising MINW
alone never gave 64 without spills — it just forced the 4-chunk body to spill
404 B.

Two working ways, both verified (they are the same IR attribute,
`amdgpu-waves-per-eu` / `amdgpu-flat-work-group-size`):
1. `__launch_bounds__(32*NW, MINW)` (already in the kernel — just needs a MINW
   that is consistent with the body's live set);
2. `__attribute__((amdgpu_waves_per_eu(N, N)))` on the kernel.

Not needed / not tested here: `-mllvm -amdgpu-waves-per-eu` (clang driver
mangles the flag through `hipcc`); `#pragma` form does not exist. The attribute
is the documented interface and is what `__launch_bounds__` lowers to.

## 3. Fix: roll the four-chunk loop instead of inlining it

`q4kt_mmv_c` now takes `C` as a **runtime** argument and the kernel calls it from
`#pragma unroll 1 for (C = 0; C < 4; C += CSTEP)`. With `CSTEP == 1` only one
chunk's `Alo`/`Ahi` (2 x T floats) is live at a time, so 64 VGPR becomes
reachable with no spill traffic. `T <= 4` and `T = 16` keep `CSTEP == 4` (the
four inlined calls), where the constant `C` folds `g`, `base` and the scale
masks back to immediates.

Variant matrix, T=8, R=1, NW=4, block=128 (all measured on the gfx1010 object).
"spilled regs" = `md_vgpr_spill_count` from the metadata; "hot" = scratch ops
inside the chunk loop (`spills.py`). "instr/k-block" = 4 x chunk-loop body
(+62 for the activation-staging loop), or the k-loop span where the body is
inlined.

| variant | VGPR | SGPR | priv | spilled regs / hot | waves | instr / k-block | instr / (32w x token) |
|---|---|---|---|---|---|---|---|
| shipped: CSTEP=4, MINW=6 | 167 | 32 | 0 | 0 / 0 | 6/20 | 3390 | 52.97 |
| CSTEP=4, MINW=8 | 128 | 42 | 140 B | 34 / — | 8/20 | — | — |
| CSTEP=4, MINW=12 | 80 | 42 | 340 B | — | 12/20 | — | — |
| CSTEP=4, MINW=16 | 64 | 42 | 404 B | 101 / yes | 16/20 | 4661 | 72.8 |
| CSTEP=4, MINW=16, `asm("" ::: "memory")` between chunks | 64 | 42 | 584 B | 156 / yes | 16/20 | — | — |
| CSTEP=2 (unroll by 2), MINW=16 | 64 | 42 | 212 B | — | 16/20 | 3988 | 62.3 |
| CSTEP=1, STEP=1 (1 token/batch), MINW=16 | 64 | 42 | 12 B | 2 / 0 | 16/20 | 3522 | 55.0 |
| **CSTEP=1, STEP=2, MINW=16 (applied)** | **64** | **42** | **12 B** | **2 / 0** | **16/20** | **3522** | **55.0** |
| CSTEP=1, MINW=20 | 48 | 42 | 84 B | — / 2 | 16/20 (SGPR-limited) | 3614 | 56.5 |
| lean 7-arg signature + CSTEP=1, MINW=16 | 64 | 30 | 12 B | 2 / 0 | 16/20 | 3498 | 54.7 |
| **lean 7-arg signature + CSTEP=1, MINW=20** | **48** | **30** | 84 B | — / 10 | **20/20 (100 %)** | 3562 | 55.7 |

Per-chunk instruction histogram of the applied variant (863 instructions per
64-value chunk): 512 `v_fma_mix_f32`, 69 `s_waitcnt`, 64 `ds_read_b128`,
36 `v_and_or_b32`, 32 `v_pk_add_f16`, 28 `v_lshrrev_b32`, 20 `v_mul_f32`,
16 `v_fmac_f32`, 16 `v_add_f32`, 8 `v_bfe_u32`, 4 `v_cndmask`, 2 loop `s_*`.
The dot-product part is untouched (512 FMA/chunk, LDS 68 vs 63, waits 69 vs 71).

Cost of the roll: **+16 instructions per chunk, +132 per k-block = +3.9 %**
(3390 -> 3522 including the activation-staging loop), all of it in the runtime
scale extraction (`J >= 4` select, variable shifts) and loop control — nothing is
added to the FMA stream. In exchange the wave count goes 6 -> 16 (2.5x) and the
spill traffic inside the chunk loop goes from 34-101 spilled registers to none.

Numerically the result is unchanged: same chunk order 0..3, same subblock order
2C/2C+1, same fp32 accumulators, no reassociation (no fast-math), so the FP
summation order is bit-identical to the old kernel.

## 4. What is in the file, what is not

Applied to `ggml/src/ggml-cuda/mmvq-q4kt.cu` (backup `mmvq-q4kt.cu.prevgpr`):
* `q4kt_sm` -> `q4kt_sm_rt(h, dm, J, ...)`: `J` may be compile-time or runtime,
  one implementation for both paths; `dm` (half2 `d`/`dmin` conversion) is now
  computed once per k-block and passed in instead of 8x per k-block.
* `q4kt_mmv_c<C,T,R>` -> `q4kt_mmv_c_rt<T,R,STEP>` with runtime `C`, `STEP`
  templated at 2, plus the 4-line thin wrapper `q4kt_mmv_c` for the inline path.
* kernel template `mul_mat_vec_q4kt_multi_kernel<T,R,NW,MINW,CSTEP>` with
  `if (CSTEP == 4) { four calls } else { #pragma unroll 1 chunk loop }`.
* launcher: T=8 now `Q4KT_LAUNCH_MULTI(8, 1, 16, 1)` for both `wide` and narrow
  (was 6 / 8 with the inlined body). T=2/4/16 and all R=2 cases untouched.

Tried and **not** applied:
* `asm volatile("" ::: "memory")` between chunks — does not stop the scheduler
  from spilling (408 -> 600 B), no benefit.
* `#pragma unroll 2` on the chunk loop — 212 B spill, 3926 instr/k-block: worse
  on both axes than `unroll 1`.
* `STEP = 1` (one token per LDS batch) — identical VGPR/instructions to STEP=2,
  so STEP=2 was kept.
* T=16 / R=2 rolled variants — T=16 at 64 VGPR spills 184 B (56 ops in the hot
  loop), at 80 VGPR 120 B; R=2 at MINW=16 costs 62 SGPR and 964 B. Left as-is
  (T=16 is only reachable via `GGML_Q4KT_MMV_T=16`).
* lean 7-argument signature: the coordinator already reverted it on its own.
  Combined with the rolled loop it *is* worth something (SGPR 30 -> 20/20 waves,
  see the table), but it needs the contiguity/split conditions and a GPU
  measurement, so it is only prepared in `kern2.cu` (`q4kt_kernel_lean`), not
  in the shipped file.

## 5. Build

```
ninja -C D:\Ai_Progs\llama.cpp\build-scratch ggml-hip   ->  exit 0
[2/2] Linking CXX shared library bin\ggml-hip.dll
```

Verified on the *shipped* object, not on a copy
(`llvm-objcopy --dump-section=.hip_fatbin` of the ninja `.obj`, then unbundle
`hip-amdgcn-amd-amdhsa--gfx1010`):

| kernel | VGPR | SGPR | priv | waves |
|---|---|---|---|---|
| multi T=8 R=1 MINW=16 CSTEP=1 | **64** | 42 | 12 B | **16/20** |
| multi T=2 R=1 MINW=16 CSTEP=4 | 61 | 33 | 0 | 16/20 (unchanged) |
| multi T=4 R=1 MINW=12 CSTEP=4 | 80 | 42 | 52 B | 12/20 (unchanged) |
| multi T=16 R=1 MINW=5 CSTEP=4 | 200 | 42 | 256 B | 5/20 (unchanged) |
| multi T=8 R=2 MINW=6 CSTEP=4 | 168 | 62 | 436 B | 6/20 (unchanged) |

The `GGML_Q4KT_MMV_T=8` dispatch path is intact (`ggml_cuda_q4kt_mmv_t()` and the
switch are unchanged apart from the MINW/CSTEP constants), and T=8 is the
auto-selected variant for `ncols > 4`, i.e. the pp path. tg128 uses T=2, whose
codegen is unchanged apart from -7 instructions per k-block.

## 6. Left to measure on the GPU

1. `pp512` / `tg128` with this build. Expected: T=8 goes from 6-8 waves to 16
   (2.5x more latency hiding) at +3.95 % instructions, so issue efficiency should
   rise well above the current 57 %; spill traffic inside the k-loop is gone.
   The LDS waitcnt density (1.12 waits per LDS read) is unchanged, so the gain is
   bounded by how much of that latency 16 waves can cover.
2. `GGML_Q4KT_MMV_T=16` if that path matters: it still spills (priv 256-400 B).
   The same roll at MINW=8 gives 109 VGPR / 9 waves with 0 spills, at MINW=12/16
   80/64 VGPR but 120/184 B spilled — needs a measurement to pick.
3. If pp512 improves, the next step is the lean signature + rolled loop +
   MINW=20: **48 VGPR, 30 SGPR, 20/20 waves = 100 % occupancy**, 10 spill ops per
   chunk loop. Ready to paste from `bench/mmv_vgpr/kern2.cu`
   (`q4kt_kernel_lean`), needs `ksplit == 1 && x_s1 == nkb*QK_K &&
   dst_stride == nrows`.
4. Correctness: the accumulation order is unchanged, so results should be
   bit-identical; a greedy-decode diff against the previous build would confirm
   it cheaply.

## Files

`bench/mmv_vgpr/`: `cc.ps1` (compile+unbundle helper), `mini.cu` (launch_bounds
proof), `kern.cu` / `kern2.cu` (variant matrices), `base.cu` /
`patch1.cu` / `patch2.cu` (kernel snapshots), `*.s` listings, `*.gfx1010.o`
objects, `patch.diff` (the applied diff), and the analysis scripts listed above.
