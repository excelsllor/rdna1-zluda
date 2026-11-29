# B6 / Q4_K decode on RX 5700 XT (gfx1010, RDNA1) — MMVQ table study

Re-scoped track: no new kernel. Measure what llama.cpp already ships for gfx1010,
dump the parameter table the RDNA1 path selects, compare with the other arches,
tune it, measure end to end.

## 0. TL;DR

1. **The 133 tok/s figure was measured on the wrong code path.** `.rocmlibs/gemma_bench.ps1`
   runs `build-cuda/bin/llama-bench.exe` through **ZLUDA** (`ZLUDA_CC=8.6`), so ggml
   believes the card is "compute capability 8.6" and selects
   `MMVQ_PARAMETERS_GENERIC` (`nwarps=4, rows=1`), not `RDNA1` (`1,1`).
2. **The native HIP build had never been runnable.** `rocm-sdk\bin\rocblas.dll` is the
   gfx1010-tuned 5/18 drop-in while `hipblas.dll` is 8/22; hipblas imports an export
   the old rocblas does not have → `0xC0000139` at process start. Fix without touching
   the SDK: put `rocm-sdk\bin\rocblas.stock` (stock 8/22 `rocblas.dll` + matching
   `library\`) first on `PATH`.
3. **On the native HIP build decode is 141.9 tok/s (stock table) / 143.7 (tuned),
   i.e. +5.7 % / +7.0 % over 134.25.** Same-compiler control (hipcc, `nwarps=4`
   instead of 1) drops to **123.6 tok/s**, so the RDNA1 table's single-warp choice is
   worth **+14.8 %** on this card; the rest of the table (`rows=2`) is worth ~+1–2 %.
4. Kernel-side (isolated replica, real Q4_K bytes): 279–324 GB/s on the two big K=2048
   shapes = 66–77 % of the 421 GB/s ceiling; the whole model, however, only reaches
   **207 GB/s** effective, i.e. **~30 % of the decode is not the quantized matvec**.
   Getting to 300 GB/s end to end needs a kernel-side change (V_DOT2_F32_F16 instead
   of the 6-instruction dp4a emulation), not a table change.
5. Native HIP prefill is 810 tok/s vs 2029 for ZLUDA: on gfx1010 `should_use_mmq()`
   returns true (no MFMA/WMMA), so prefill runs MMQ, which is slow on RDNA1, while the
   ZLUDA build falls through to ZLUDA's GEMM. This is pre-existing, not caused by the
   table patch, but it means the native path cannot replace ZLUDA for prefill yet.

## 1. Model inventory — `gemma-2b-it.Q4_K_M.gguf`

Read out of the GGUF with my own parser (`q4k_mmvq.exe --list`):

| tensor class | type | N × K | bytes/token | share |
|---|---|---|---|---|
| `token_embd.weight` (= lm_head, tied) | Q4_K | 256000 × 2048 | 294.9 MB | 19.8 % |
| `ffn_gate` + `ffn_up` (18 each) | Q4_K | 16384 × 2048 | 679.3 MB | 45.6 % |
| `ffn_down` (10 layers) | Q4_K | 2048 × 16384 | 188.7 MB | 12.7 % |
| `ffn_down` (8 layers) | Q6_K | 2048 × 16384 | 220.0 MB | 14.8 % |
| `attn_q` + `attn_output` (18 each) | Q4_K | 2048 × 2048 | 84.9 MB | 5.7 % |
| `attn_k` + `attn_v` (18 each) | Q4_K / Q6_K | 256 × 2048 | 10.6 MB | 0.7 % |
| **total per token** | | | **1.489 GB** | 100 % |

Q4_K = 1180 MiB (83 %), Q6_K = 240 MiB (17 %): two vec_dot paths behind one table.
133 tok/s × 1.489 GB = 198 GB/s. `N=1152,K=2048` and `N=2048,K=5632` from the task
description do not exist in gemma-2b (head_dim 256 / 8 heads / 1 KV head →
2048×2048, 256×2048; ffn 16384).

## 2. The tables (`mmvq.cu`, `ncols_dst = 1` = decode)

`vdr = VDR_Q4_K_Q8_1_MMVQ = 2`, `qi = QI4_K = 32` → `blocks_per_iter = 2·nwarps`.

| table | arch | nwarps | rows/block | threads/block | blocks/iter |
|---|---|---|---|---|---|
| `RDNA1` | gfx1010/12/13 (**this card**) | **1** | **1** | 32 | 2 |
| `RDNA2` | gfx103x | 1 | 1 | 32 | 2 |
| `RDNA3_0` | gfx110x | 1 | 1 | 32 | 2 |
| `GENERIC` | CUDA + ZLUDA-8.6 (**the 133 path**) | 4 | 1 | 128 | 8 |
| `TURING` | sm_75/80 | 2 | 1 | 64 | 4 |
| `ORIN` | sm_87 | 4 | 4 | 128 | 8 |
| `RDNA4` | gfx120x | 8 | 8 (`small_k`) | 256 | 16 |
| `GB10` | sm_121 | 8 | 8 (`small_k`) | 256 | 16 |

Suspicious: RDNA1/RDNA2/RDNA3_0 are all `(1,1)` with no measurement comment, while every
newer table uses 4–8 warps and multiple rows. `should_use_small_k()` is hard-disabled
for the whole RDNA family (`GGML_CUDA_CC_IS_RDNA(cc) → use = false`), so the
"rows = nwarps" trick newer archs use for small K never fires on RDNA1.

Also arch-specific in the decode path: `ggml_cuda_dp4a` for RDNA1 is the 6-instruction
`v_mul_i32_i24` emulation (gfx10 has no `sdot4` builtin) — ~3× the instruction count per
Q4_K dot compared with RDNA2+. Nothing else in `vecdotq.cuh` is arch-specific.

## 3. Kernel-side: replica of the real kernel (`q4k_mmvq.cpp`)

Verbatim copy of `mul_mat_vec_q` (Q4_K, `ncols_dst=1`, no fusion) with `NWARPS`/`ROWS`
as template parameters; weights = real Q4_K tensors from the GGUF; CPU reference =
`dequantize_row_q4_K` in double. GB/s on quantized bytes (`N·K·4.5/8`), 100 % = 421.
Median of 3×60 iters, spread < 1 %.

| shape | (1,1) RDNA1 | (2,1) | (4,1) GENERIC | (8,1) | (1,2) | (1,4) | (4,4) |
|---|---|---|---|---|---|---|---|
| lm_head 256000×2048 | 279 GB/s | 256 | 225 | 184 | **321** | 323 | 324 |
| ffn_gate 16384×2048 | **315** | 279 | 242 | 189 | 318 | 300 | 306 |
| ffn_down 2048×16384 | 291 | 318 | **320** | 320 | 297 | 239 | 284 |
| attn_q 2048×2048 (burst=16) | **261** | 244 | 214 | – | – | – | – |
| attn_k 256×2048 | launch-bound, ignore | | | | | | |

Correctness: `rel_fro` = 1.3e-07…2.4e-07, `max_abs` ≤ 2.4e-06 for every `rows=1/2/4`
configuration (rows>1 needs the xor-butterfly reduction, which upstream already has:
`warp_reduce_sum` uses `shfl_xor`), i.e. the replica is numerically identical to the
shipped kernel and `rows=2` is exact.

Kernel-side verdict: for K=2048 (lm_head + gate/up = 65 % of the weights) the RDNA1
table is 24–30 % faster than GENERIC, and `rows=2` adds another +13–15 % on lm_head
(281 MiB, 20 % of weights). For K=16384 more warps win (318–320 vs 291).

Naive burst=1 timing inflates small shapes 3× (attn_q: 32 µs at burst=1 vs 9 µs at
burst=16) — that is host launch latency (~22 µs/call), not GPU time.

## 4. End-to-end (llama-bench, `-ngl 99 -fa 0 -p 512 -n 128 -r 2`)

| build | mmvq table | pp512 tok/s | tg128 tok/s | effective GB/s | vs 134.25 |
|---|---|---|---|---|---|
| `build-cuda` via ZLUDA (asm shipped) | GENERIC (4,1) | **2029 ± 50** | 134.25 ± 0.14 | 200 | 1.000× |
| `build-scratch` native HIP, stock | RDNA1 (1,1) | 817 ± 17 | **141.88 ± 2.32** | 211 | **1.057×** |
| `build-scratch` native HIP, patched | RDNA1 (1,2) | 812 ± 24 | **143.70 ± 1.25** | 214 | **1.070×** |
| `build-scratch`, control: nwarps=4 | (4,1) in hipcc | 810 | 123.60 ± 1.78 | 184 | 0.921× |

Repeatability of the tuned build: 143.70 / 143.00 / 141.02 (three runs, ±2.5 %);
`-fa 1` = 143.96 (no change, pp512 drops to 723). `-ctk/-ctv q8_0` refuses to create
the context on this build (not investigated).

Same-compiler control is the key line: hipcc + `nwarps=4` = 123.6 vs hipcc + `nwarps=1`
= 141.9 → **the RDNA1 single-warp choice alone is +14.8 %**, and `rows=2` adds +1.3 %.
The ZLUDA build with the same (4,1) table reaches 134.25 → ZLUDA's codegen is ~8.6 %
faster than hipcc at equal table parameters, so a ZLUDA build driving an RDNA1-style
table would plausibly land ~150–155 tok/s (needs a launch-flag patch, see §6).

Where the remaining time goes (143.7 tok/s = 6.96 ms/token):

| component | ms/token | note |
|---|---|---|
| Q4_K matvecs, measured kernel-side | 4.05 | lm_head 0.91 + gate/up 2.14 + down 0.64 + q/out 0.33 + k/v 0.04 |
| Q6_K ffn_down + all other ops + gaps | 2.91 | 42 % of the token; only ~0.73 ms of it is the Q6_K matvec at 300 GB/s |

## 5. What was changed (revert instructions)

Only one file changed for the tuning, backup next to it:

* `D:\Ai_Progs\llama.cpp\ggml\src\ggml-cuda\mmvq.cu` (patched, see
  `logs/mmvq.patch.txt`), backup `mmvq.cu.orig` (pristine HEAD copy).
  * `calc_nwarps`: `MMVQ_PARAMETERS_RDNA1`, `ncols_dst==1`: `return 1` (unchanged,
    comment only — measurement says 1 is already right).
  * `calc_rows_per_block`: new dedicated `MMVQ_PARAMETERS_RDNA1` branch returning
    **2 rows/block** for `ncols_dst==1` for Q4_K/Q5_K/Q6_K (`small_k` → `nwarps`);
    RDNA1 removed from the shared GENERIC/GCN/TURING/GB10 branch.
  Revert: `Copy-Item mmvq.cu.orig mmvq.cu` (or `apply_patch.ps1 -Revert`), then rebuild.
* `ggml/cmake/common.cmake` and `ggml/src/ggml-hip/CMakeLists.txt` were **already**
  modified before this track (local HIP build fixes, FA-quants define and
  `--offload-arch` forwarding) — not mine, left untouched.

Build (measured: 50–53 s, one translation unit + link):

```
cmd /c '"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul ^
 && "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe" ^
 -C D:\Ai_Progs\llama.cpp\build-scratch ggml-hip'
```
`build-scratch` is the `GGML_HIP=ON` (hipcc) tree. Full reconfigure is not needed for
`mmvq.cu`-only edits. `build-cuda` (nvcc, `sm_86-virtual`, used through ZLUDA) is a
separate tree and was not rebuilt.

Run (the `rocblas.stock` entry is what makes the HIP build start at all):

```
set PATH=D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\llama.cpp\build-scratch\bin;D:\Ai_Progs\rocm-sdk\bin;%PATH%
llama-bench.exe -m D:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf -ngl 99 -fa 0 -p 512 -n 128 -r 2
```

DLL variants measured are kept in `logs/`: `ggml-hip.rdna1-111.dll` (stock) and
`ggml-hip.rdna1-112.dll` (tuned).

## 6. What this means for the 1.2× goal

Table tuning is exhausted: the best table for gfx1010 is `(nwarps=1, rows=2)` and it is
worth +7 % over the ZLUDA baseline (+14.8 % over the same-table-with-4-warps). The
remaining headroom is *inside* the kernel and *around* the kernel:

1. **Kernel**: RDNA1 pays a 6-instruction emulation per int8 dot. gfx10 does have
   `V_DOT2_F32_F16`; a Q4_K dot built on it (dequant to fp16 in registers, `v_dot2`
   accumulate) removes most of the ALU work and is the plausible route from 279–324
   GB/s to ~380 GB/s (+0.8 ms/token ≈ +12 %). That is the "own kernel with
   llama.cpp's vec_dot as the base" fallback from the original plan.
2. **Q6_K** (17 % of the weights) was never measured in isolation; if it runs at
   ~200 GB/s, fixing it is worth ~0.3 ms.
3. **~30 % of the token is not the quantized matvec** (norm/rope/attention/softmax/
   launch gaps). With 126 matvecs + ~150 other nodes per token, launch/queue overhead
   is a first-order term; HIP graphs (`GGML_CUDA_GRAPHS=ON`) apparently do not remove
   it here.
4. **ZLUDA path**: its codegen is 8.6 % faster than hipcc at equal table parameters.
   Getting the RDNA1-style table into the CUDA/ZLUDA build needs a launch flag (like
   the existing `small_k`), because the device-side table id is compile-time from
   `__CUDA_ARCH__`; an experiment that patches both host and device table ids to
   `RDNA1` for the CUDA build would quantify it.
5. **Prefill on the native path is 2.5× slower** (MMQ on RDNA1) and hipblas is
   unusable together with the tuned rocblas (ABI mismatch, §0.2). Any "switch to the
   HIP backend" decision must handle that separately.

## 7. Files

| file | what |
|---|---|
| `q4k_mmvq.cpp` / `.exe` | replica + minimal GGUF reader + double reference + sweep (`--list`, `--tensor`, `--sweep`, `--only w,r`, `--burst n`) |
| `apply_patch.ps1` | applies/reverts the mmvq.cu table patch and rebuilds `ggml-hip` (`-Nwarps -Rows -SmallK -Revert -NoBuild`) |
| `session.ps1 … session6.ps1` | measurement sessions (lock acquire/release built in) |
| `bench_baseline.ps1`, `run_sweep.ps1` | earlier/standalone variants |
| `dlls/rocblas.dll` | stock 8/22 rocblas copy (see §0.2) |
| `logs/` | raw session logs, `mmvq.patch.txt`, both `ggml-hip` DLL variants |
