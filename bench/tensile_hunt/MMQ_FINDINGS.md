# Which kernel runs the quantized matmul on HIP at ncols=512 (Q4_K / Q2_K), and what ZLUDA does differently

Static-only analysis (no GPU touched), code read at
`D:\Ai_Progs\llama.cpp-hip` (ggml-cuda) and `D:\Ai_Progs\Zluda` (ZLUDA).

> Context: the previous Tensile/rocBLAS track is **closed — wrong path**.
> `bench/tensile_hunt/FINDINGS.md` keeps that work as a record (the cublas GEMM
> for M=512,N=512,K=256,b=8 does 2.81 TFLOPS; it is not the bottleneck).
> This file is the answer to the new question.

## 0. Short answer

`mul_mat_q` (**MMQ**) is what runs — not `mul_mat_vec_q`, not dequantize+hipBLAS.
The reason it is slow is **not** a disabled gate: on HIP the `dp4a` gate in
`should_use_mmq()` is dead code for every AMD GPU (see §1.2), so MMQ is enabled.
gfx1010 then executes MMQ with

* `ggml_cuda_mmq_vec_dot_q4_K_q8_1_dp4a()` → `ggml_cuda_dp4a()`, i.e. an
  **int8 dot4 emulated with 4× `v_mul_i32_i24` + 2× `v_add3_u32`** inline asm
  (RDNA1 has no `v_dot4_i32_i8`), plus a shift+and per call,
* the **RDNA2 tile config** (`mmq-config-rdna2.cuh`) because RDNA1 has no config
  of its own and falls into the `else` branch.

ZLUDA runs the *same MMQ kernel* through the NVIDIA code path: `turing_mma_available(8.6)`
→ `mmq_vec_dot_q4_K_q8_1_mma()` → `mma.sync.aligned.m16n8k16` → ZLUDA's
`fallback_mma_sync_aligned` shim = ~64 `v_fma_mix_f32` + ~28 cross-lane ops per
64 MAC ≈ 1.7 instructions/MAC, i.e. one MAC per VALU instruction, no 4-bit
unpacking in the inner loop.

**So: you cannot "turn MMQ on" — it is on. The lever is the inner dot, and the
cheapest experiments are, in order: (1) `-DGGML_CUDA_FORCE_CUBLAS=ON` A/B,
(2) route Q4_K/Q2_K to an fp16 dot variant, (3) dispatch the already-written
`bench/q4kt_mmq_impl` kernel.** Details and effort in §3.

---

## 1. The exact decision chain on HIP (cc = 0x1001010)

Device init: `info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName)`
→ `GGML_CUDA_CC_OFFSET_AMD + 0x1010` = `0x1001010`
(`ggml-cuda.cu:365`, `common.cuh:81`).
`smpbo = prop.sharedMemPerBlock` — **not** `sharedMemPerBlockOptin`
(`ggml-cuda.cu:363`, HIP branch).

`ggml_cuda_mul_mat()` (`ggml-cuda.cu:2075-2083`), for `Q4_K`, `ne11 = 512`:

| # | gate | line | result |
|---|---|---|---|
| 1 | `ggml_cuda_should_use_mmvf` | `ggml-cuda.cu:2051` | false (F16 `src0` only) |
| 2 | `ggml_cuda_should_use_mmf` | `mmf.cu:133` | false (F16 `src0` only) |
| 3 | `ggml_cuda_should_use_mmvq` | `mmvq.cu:318` | false — `ne11 <= MMVQ_MAX_BATCH_SIZE` = 8 (`mmvq.cuh:3`) |
| 4 | `ggml_cuda_should_use_mmq` | `mmq.cu:386` | **true** |
| → | `ggml_cuda_mul_mat_q` → `launch_mul_mat_q` → `mul_mat_q<...>` | `mmq.cu:164` | MMQ |

### 1.1 Why `should_use_mmq` is true

`mmq.cu:386-518`, in order:

1. `mmq_supported` — `Q4_K`, `Q2_K` are in the switch (`mmq.cu:402-406`) ✓
2. `smpbo < 48*1024` → `return false` (`mmq.cu:430-437`).
   gfx1010 reports 64 KiB ⇒ passes. **This is the only gate that can send the
   call to dequantize + hipBLAS.** ⇒ worth one 10-second check (§4 step 1).
3. `turing_mma_available(cc)` → false (needs `GGML_CUDA_CC_IS_NVIDIA`, `common.cuh:366`).
4. `ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A` — **dead code on HIP**:
   under `GGML_USE_HIP` there is no `__CUDA_ARCH_LIST__`, so
   `highest_compiled_arch()` just returns `arch` (`common.cuh:180-182`), and AMD
   `cc` is offset by `0x1000000`. `0x1001010 < 610` is never true, for any AMD
   card. That is why "no dp4a ⇒ MMQ off" does not happen here.
5. not NVIDIA, `amd_mfma_available` false (CDNA only), `amd_wmma_available` false
   (RDNA3/4 only), not VEGA, not PH1
   → `return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;`
   → **true**.
6. `fallback = ggml_cuda_mmq_needs_fallback(ne01) = (M % 128 != 0)` (`mmq.cuh:374`)
   → `false` for M = 512, so the full-speed (non-fallback) kernel variant is used.
7. `J_best` is the largest J ∈ {8…128} step 8 whose `mmq_get_nbytes_shared()`
   fits in `smpbo` (`mmq.cu:135-162`); `GGML_ASSERT(J_best > 0)`.

### 1.2 Which tile config and which dot — RDNA1 is not special-cased

Tile config (`mmq.cuh:232-249` host / `267-298` device):

```
AMD: GCN -> gcn, CDNA -> cdna, RDNA4 -> rdna4, RDNA3.5 -> rdna3_5,
     RDNA3 -> rdna3,  else -> rdna2
```

RDNA1 has no branch ⇒ **`mmq-config-rdna2.cuh` is used on gfx1010** (a config
tuned for a chip that *does* have `v_dot4` and dual-rate fp16).

Dot (`mmq-vec-dot.cuh`) — per type exactly two implementations, `_dp4a` and `_mma`,
and `_mma` exists only under `AMD_MFMA_AVAILABLE || AMD_WMMA_AVAILABLE`
(`common.cuh:270-281`: CDNA / RDNA3 / RDNA4) or `TURING_MMA_AVAILABLE` (NVIDIA).
gfx1010 matches neither ⇒

```
ggml_cuda_mmq_vec_dot_q4_K_q8_1_dp4a      mmq-vec-dot.cuh:905
  -> vec_dot_q4_K_q8_1_impl_mmq           vecdotq.cuh:537
       for i in 0..8:                     (QR4_K = 8 sub-blocks)
         for j in 0..4:                   (QI8_1)
           ggml_cuda_dp4a((v[j] >> 4*i) & 0x0F0F0F0F, u[4*i+j], sumi_d)
```

`ggml_cuda_dp4a` on RDNA1 (`common.cuh:718`, `#elif defined(RDNA1) || defined(__gfx900__)`)
is inline asm:

```
v_mul_i32_i24 %1, sext(a), sext(b)  src0_sel:BYTE_0 src1_sel:BYTE_0
v_mul_i32_i24 %2, sext(a), sext(b)  src0_sel:BYTE_1 src1_sel:BYTE_1
v_add3_u32    acc, %1, %2, acc
v_mul_i32_i24 %1, ... BYTE_2
v_mul_i32_i24 %2, ... BYTE_3
v_add3_u32    acc, %1, %2, acc
```

= **6 VALU instructions per 4 MACs**, +2 (`v_lshrrev`/`v_and_b32`) for the
`(v[j] >> 4*i) & 0x0F0F0F0F` unpack that feeds it ⇒ ≈ **2 instructions per MAC**
(RDNA2/3 do the same job with one `v_dot4_i32_i8`/`v_dot4c_i32_i8`).

This matches the repo's own ISA dumps: `mul_mat_vec_q4_K` spends ~96 instructions
on 16 dp4a = 6 per dp4a (`bench/zluda_cost/RESULTS.md` §5.3).

---

## 2. What ZLUDA does differently (same llama.cpp, CUDA build)

`GGML_CUDA_ARCHITECTURES=86`, `ZLUDA_CC=8.6` ⇒ `cc = 860`,
`__CUDA_ARCH__ = 860`, `RDNA1` undefined.

* **dispatch**: `should_use_mmq` returns true at `mmq.cu:439-441`
  (`turing_mma_available(860)`), for *any* batch ≥ 2.
* **device code**: `TURING_MMA_AVAILABLE` (`common.cuh:290`) is defined ⇒
  `mmq_vec_dot_q4_K_q8_1_mma` → `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`
  (`mma.cuh`), plus `ldmatrix` and `cp.async` in the load stage.
* **what ZLUDA makes of it** (no matrix cores on gfx1010):
  `replace_instructions_with_functions.rs:520-549` rewrites every `mma.sync` into a
  call to the device shim `__zluda_ptx_impl_mma_sync_aligned_m16n8k16_row_col_f32_f16_f16_f32`
  → `fallback_mma_sync_aligned` (`zluda_ptx_impl.cpp:1058`), and `cp.async`
  becomes a synchronous copy, `ldmatrix` an IR shim.
* **price per MMA** (repo's own count, `docs/PLAN_TRACKS_E_F.md:79`):
  per full `m16n8k16` = 64 MAC/lane → ~64 `v_fma_mix_f32` (**1 MAC per
  instruction**, fp32 accumulate) + ~28 cross-lane ops (12 `v_mov_b32_dpp` +
  16 `ds_bpermute`) + ~15-20 index ops ⇒ **~1.7 instr/MAC**.
* **tile config**: Ampere (`mmq-config-ampere.cuh`) — 4 warps, 128×128-ish tiles,
  tuned for a card with tensor cores.

So both paths run *the same MMQ kernel*, and both end up on VALU, but:

| | HIP / native | ZLUDA / CUDA-on-AMD |
|---|---|---|
| dot primitive | int8 dot4 **emulated in 6 ALU ops** | fp16 MMA **emulated in 1 FMA/MAC** |
| instr per MAC | ≈ 2 (dot part) | ≈ 1.7 (whole MMA incl. cross-lane) |
| 4-bit unpack in the hot loop | yes (per dp4a) | no (dequantised once into fp16 in LDS) |
| tile config | RDNA2 | Ampere |

Side note that closes the apparent paradox "ZLUDA slower on decode but faster on
prefill": ZLUDA's `dp4a` (used by MMVQ at M ≤ 8) is emulated **byte-wise in 16 ALU
ops** (`emit.rs:3661/3691`, `emit_dp4a_software`), i.e. worse than HIP's 6 — hence
134 vs 143 tok/s decode; while for prefill the MMA path beats the dp4a path by
much more than that.

---

## 3. Practical conclusion: can gfx1010 get a fast quantized matmul?

Yes, but not by flipping a gate. Three options, cheapest first.

### (a) Verify + A/B the existing fallback — 20 min, no kernel work

* `-DGGML_CUDA_FORCE_CUBLAS=ON` (`ggml/CMakeLists.txt:203` →
  `GGML_CUDA_FORCE_CUBLAS` → `mmq.cu:387` returns false) forces
  dequantize + hipBLAS. Your own instrumentation says the hipBLAS f16 GEMM runs at
  **2.81 TFLOPS** on this card; the emulated MMQ path is at ~1.07 TFLOPS effective.
  If the dequant pass is not dominant, this alone is a ~2× win on pp512 for
  **zero kernel work**. Must be measured, not assumed.
* Same build system also has `-DGGML_CUDA_FORCE_MMQ=ON` for the opposite sanity check.

### (b) Give MMQ an fp16 dot (what ZLUDA gets for free) — 2-4 days

Add `mmq_vec_dot_q4_K_q8_1_fp16` / `_q2_K_` / `_q6_K_` next to the existing
`_dp4a` ones in `mmq-vec-dot.cuh` (each ~100-150 lines: same tile addressing, but
`v_fma_mix_f32` or `v_pk_fma_f16` against an fp16 `y` tile), select them with
`#elif defined(RDNA1)` in the device-side config dispatch, and keep the Q8_1
activation quantisation only where it pays. Expected: the same 1 MAC/instr floor
ZLUDA hits, i.e. **1.5-2× on the quantized matmul**, if issue efficiency holds.
Risk: the RDNA2 tile config (J/I/occupancy) was tuned for `v_dot4`; expect to
re-tune J ∈ {32,64,128} and `nthreads` on the card.

### (c) Dispatch the already-written kernel — 1-2 days

`bench/q4kt_mmq_impl/` already contains a hand-written **Q4_K_T MMQ for gfx1010**
(`mmq_q4kt_common.h` = the whole block body, `mmq_q4kt.cu` = launcher +
split-K policy, 9 instantiations), verified bit-exactly on CPU against three
independent references (`cpu_proof.txt`), with a static ISA budget:

```
MMQ <128,16,256>   51.2 instr / (32 weights · 1 token)    64 VGPR, 16 waves
MMQ <128,16,128>   53.4                                   64 VGPR, 16 waves
   of which v_fma_mix_f32 = 32.06   <- irreducible, 1 MAC/instr
            ds_read_b128   =  4.00
            unpack         =  2.94   (amortised over 16 tokens)
            epilogue       =  2.00
MMV T=8 (shipped)  61.4 instr, 8 waves, 128 VGPR
=> predicted pp512 ~1180-1250 tok/s vs ~820 now  (bench/q4kt_mmq_impl/RESULTS.md)
```

Caveat it carries itself: the body is 6719 instructions (54 KB > 32 KB L1I), so
the win is contingent on issue efficiency at 16 waves — that is exactly what a
GPU run has to show. Nothing to write, only to wire into the dispatch
(`should_use_q4kt_mmq()` + the existing `q4kt_mmq_launch()` call from
`ggml_cuda_mul_mat`), and it is **Q4_K_T (transposed weights) only** — the q4kt
packer for that layout already exists in this repo.

### Bottom line

* The path is already MMQ; there is no missing gate to flip, and the `dp4a`
  condition people remember is dead code on HIP.
* gfx1010 pays for the missing `v_dot4` **twice**: 6 ALU ops per 4 MACs in the
  dot, and a 4-bit unpack in the same loop. ZLUDA pays ~1 FMA per MAC instead.
* Fastest route to a number: (a) `FORCE_CUBLAS` A/B today; then (c) wire in the
  kernel that is already written and CPU-proven; (b) only if (c) fails.

---

## 4. Minimal experiment on the card (run by you, nothing here touches the GPU)

### Step 1 — is the `smpbo` gate satisfied? (10 s)

```powershell
D:\Ai_Progs\rocm-sdk\bin\hipInfo.exe | Select-String -Pattern 'sharedMem|gcnArch|warp'
```

* `sharedMemPerBlock >= 49152` ⇒ `should_use_mmq` passes ⇒ MMQ is the path
  (everything in §1 holds).
* `< 49152` ⇒ every quantized matmul silently goes dequantize + hipBLAS, and the
  whole §1/§2 story is moot — that would be the bug, and the fix is a one-liner
  (`ggml-cuda.cu:363` should use `sharedMemPerBlockOptin`, as the MUSA/NVIDIA
  branches already do at `:381`/`:388`).

### Step 2 — prove the dispatch with a 5-line patch (3 min rebuild)

In `ggml/src/ggml-cuda/ggml-cuda.cu`, right before the final
`ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);` (line 2083), add:

```c
fprintf(stderr, "[mm] type=%s ne11=%lld mmvq=%d mmq=%d smpbo=%zu cc=0x%x fallback=%d\n",
        ggml_type_name(src0->type), (long long) ne11,
        (int) ggml_cuda_should_use_mmvq(src0->type, cc, ne11),
        (int) ggml_cuda_should_use_mmq(src0->type, cc, ne11, 0),
        ggml_cuda_info().devices[ctx.device].smpbo, cc,
        (int) ggml_cuda_mmq_needs_fallback(ne01));
```

Run `llama-bench -p 512 -n 0 -r 1` once; each quantized layer prints one line.
Expected for Q4_K/Q2_K, `ne11=512`: `mmvq=0 mmq=1 smpbo=65536 cc=0x1001010 fallback=0`.

### Step 3 — the A/B that decides everything (20 min)

```powershell
cd D:\Ai_Progs\llama.cpp-hip
# baseline (current build, MMQ + emulated dp4a)
build\bin\llama-bench.exe -m <MODEL>.gguf -ngl 99 -p 512 -n 128 -r 3 | Tee-Object pp512_mmq.txt

# dequantize + hipBLAS
cmake -S . -B build-cublas -DGGML_HIP=ON -DGGML_CUDA_FORCE_CUBLAS=ON `
      -DCMAKE_HIP_ARCHITECTURES=gfx1010 -DCMAKE_BUILD_TYPE=Release
cmake --build build-cublas -j 16 --target llama-bench
build-cublas\bin\llama-bench.exe -m <MODEL>.gguf -ngl 99 -p 512 -n 128 -r 3 | Tee-Object pp512_cublas.txt

# optional: force MMQ everywhere (MMVQ off) to bound the MMVQ share
cmake -S . -B build-mmq -DGGML_HIP=ON -DGGML_CUDA_FORCE_MMQ=ON `
      -DCMAKE_HIP_ARCHITECTURES=gfx1010 -DCMAKE_BUILD_TYPE=Release
cmake --build build-mmq -j 16 --target llama-bench
build-mmq\bin\llama-bench.exe -m <MODEL>.gguf -ngl 99 -p 512 -n 128 -r 3 | Tee-Object pp512_forcemmq.txt
```

Read only `pp512` (prefill), tokens/s, medians of 3. Cold protocol as usual
(fixed clocks, ≥20 s between runs, `randn`-free weights are irrelevant here but
keep the same model/order).

Interpretation:

| observation | conclusion |
|---|---|
| `pp512_cublas` ≥ `pp512_mmq` | emulated dp4a MMQ is the bottleneck → ship the `FORCE_CUBLAS` build now (~2× available with zero kernel work) |
| `pp512_cublas` << `pp512_mmq` | MMQ is still the better base → go (c), the written gfx1010 MMQ kernel |
| `pp512_forcemmq` ≈ `pp512_mmq` | the MMVQ part is irrelevant at pp512, all the time is in `mul_mat_q` |

### Step 4 — if you want the kernel-level proof

One `rocprof`/`nsys` profile of `llama-bench -p 512 -r 1` and look at the
`mul_mat_q` kernel's achieved `VALUUtilization`/`SQ_INSTS_VALU`. The prediction is
**~2 VALU instructions per MAC**; if it comes out higher, the `J`-tile/occupancy
from the RDNA2 config is wasting issue slots as well and (b)/(c) get easier.
