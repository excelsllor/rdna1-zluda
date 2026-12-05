# RDNA1 MMQ policy on the shipped `pascal_older` build — re-measured with the tuned Tensile library

Task: the shipped default became `pascal_older` (`-DGGML_HIP_MMQ_RDNA1_CFG=pascal_older`), so every
MMQ-side number in `rdna1_mmq_rules[]`'s comment (measured on the `rdna2` family) was stale.
Re-measure **Q3_K, Q5_K, Q6_K, Q8_0** at pp128/512/2048 on the shipped binary, re-confirm the **Q2_K**
crossover, and update `rdna1_mmq_rules[]` if any row crosses 1.0.

Two things changed the answer during the session, and both are reported in full below:

1. **The first pass was invalid** because the stock rocBLAS "library" directory contains only
   `*_fallback_*` kernels for gfx1010; hipBLAS was 2.3–3.2x slower than it should be
   (§3, §4).
2. With the **tuned** gfx1010 Tensile library (`ROCBLAS_TENSILE_LIBPATH=...\bin\rocblas\library`,
   SSD copy) every K-quant row **flips in favour of hipBLAS at large batches**, and the table was
   updated accordingly (§6, §7). Q2_K's threshold stays **48**.

**Final state: `rdna1_mmq_rules[]` changed** — Q3_K/Q4_K/Q5_K/Q6_K/Q8_0 go from `MMQ always` to
`MMQ up to batch 128, hipBLAS above` (pascal_older only); Q2_K stays 48.

---

## 1. Environment

| item | value |
|---|---|
| binary | `D:\Ai_Progs\llama.cpp\build-scratch\bin` — the shipped tree, **not rebuilt** |
| build config | `CMakeCache.txt`: `GGML_HIP_MMQ_RDNA1_CFG:STRING=pascal_older`, `GGML_HIP_MMQ_MFMA:BOOL=ON`; `ggml-hip.dll` built 2026-12-05 18:11:49 |
| settings | `llama-bench.exe -m <model> -ngl 99 -fa 0 -p <sizes> -n 0 -r 2`; base `GGML_CUDA_MMQ_TYPE_OVERRIDE="<T>=mmq"`, cand `"<T>=cublas"` (nothing else differs) |
| models | `F:\models_llm\tmp_q\gemma-2b-pure-<T>.gguf` (byte-identical copies of `D:\models_llm\tmp_q`; F: is the SSD per `GPU_PROTOCOL.md`) |
| harness | `py -3.11 bench\quiet_gate.py --rounds 2 --pairs 2 --gpu-max 85 --cpu-max 95 --wait-timeout 600` (**no `--json`**); one JSON report per series in this directory |
| ratio | hipBLAS / MMQ, median of paired runs, bootstrap 95 % CI, `> 1` = dequant + hipBLAS faster |
| hipBLAS library (primary) | **tuned**: `ROCBLAS_TENSILE_LIBPATH=F:\rocblas_tuned\library` (SSD copy of `D:\Ai_Progs\rocm-sdk\bin\rocblas\library`, 287 files / 55.1 MB, 17 per-type `gfx1010` `.dat`) |
| hipBLAS library (first pass, invalid) | **stock/fallback**: `bin\rocblas.stock\library` (330 files, only 6 non-fallback, all per-type kernels are `*_fallback_*`) |
| lock | owner `policy-pascal`, taken/released per lease, full ledger in §9 |

The shipped binary is `pascal_older` in the measurement itself, not just in the cache: with the
fallback library its Q2_K pp128 ratio is **1.305**, whereas an `rdna2` binary gives ~3.5.

## 2. Why the first pass was wrong (the library finding)

`PATH` starts with `D:\Ai_Progs\rocm-sdk\bin\rocblas.stock` (per `GPU_PROTOCOL.md`), so
`rocblas.dll` resolves its Tensile library to its own sibling directory
`bin\rocblas.stock\library`. For gfx1010 that directory contains **only fallback kernels**: the
per-type `.dat` files there are `TensileLibrary_Type_*_fallback.dat`, with no tuned solution set.

The tuned set — the one with per-type `gfx1010` `.dat`/`.co`/`.hsaco` — is in
`bin\rocblas\library` (55.1 MB). Agent `tensile-gfx1010` proved it: Q4_K pp512 on the hipBLAS route
**597.35 → 1358.08, ratio 2.274 ± 0.027**, 0/8 dropped, and fp16 GEMM 3.20 → 11.56 TFLOPS. I
reproduced the size of the effect on the pure-quant models: hipBLAS pp512 goes 635 → 2023 tok/s
(Q5_K), 640 → 2027 (Q6_K), 647 → 2035 (Q4_K) — **3.1–3.2x** on K-quants, and only ~1.3x on Q2_K
(its hipBLAS route is dequant-bound).

Both columns are reported below. The tuned column is the one encoded in the table.

## 3. First pass — fallback library (invalid for routing, kept for comparison)

0/8 runs dropped in every series.

| type | pp | MMQ tok/s | hipBLAS tok/s | ratio | 95 % CI |
|---|---:|---:|---:|---:|---|
| Q3_K | 128 | 828.65 | 627.34 | 0.757 | 0.7526..0.7649 |
| | 512 | 976.83 | 631.29 | 0.646 | 0.6430..0.6506 |
| | 2048 | 933.99 | 614.82 | 0.658 | 0.6576..0.6596 |
| Q5_K | 128 | 840.59 | 651.05 | 0.775 | 0.7646..0.7921 |
| | 512 | 992.77 | 635.37 | 0.640 | 0.6379..0.6443 |
| | 2048 | 950.15 | 620.74 | 0.653 | 0.6502..0.6548 |
| Q6_K | 128 | 812.87 | 655.92 | 0.807 | 0.7873..0.8212 |
| | 512 | 955.95 | 640.33 | 0.670 | 0.6673..0.6711 |
| | 2048 | 920.25 | 620.65 | 0.674 | 0.6724..0.6763 |
| Q8_0 | 128 | 948.44 | 651.73 | 0.687 | 0.6756..0.7108 |
| | 512 | 1122.77 | 636.07 | 0.567 | 0.5626..0.5675 |
| | 2048 | 1075.86 | 620.62 | 0.577 | 0.5741..0.5780 |

This column says "MMQ wins everywhere", which is exactly the wrong answer for a machine that has the
tuned kernels available. **Do not route from this table**; it describes the broken environment.

## 4. Primary result — tuned Tensile library (shipped binary)

0/8 runs dropped in every series.

| type | pp | MMQ tok/s | hipBLAS tok/s | **ratio** | 95 % CI |
|---|---:|---:|---:|---:|---|
| **Q3_K** | 128 | 828.66 | 740.35 | **0.893** | 0.8503..0.9203 |
| | 512 | 965.51 | 1965.21 | **2.035** | 2.0267..2.0442 |
| | 2048 | 949.15 | 1910.71 | **2.013** | 2.0069..2.0226 |
| **Q4_K** | 128 | 842.74 | 808.37 | **0.959** | 0.9369..1.0533 |
| | 512 | 990.27 | 2034.95 | **2.055** | 2.0495..2.0726 |
| | 2048 | 973.75 | 1977.41 | **2.031** | 2.0274..2.0317 |
| **Q5_K** | 128 | 830.14 | 790.57 | **0.952** | 0.8969..0.9849 |
| | 512 | 984.69 | 2022.62 | **2.054** | 2.0429..2.0574 |
| | 2048 | 968.50 | 1971.33 | **2.035** | 2.0257..2.0402 |
| **Q6_K** | 128 | 807.64 | 821.58 | **1.017** | 0.9889..1.0574 |
| | 512 | 948.24 | 2026.97 | **2.138** | 2.1296..2.1519 |
| | 2048 | 931.91 | 1983.11 | **2.128** | 2.1184..2.1378 |
| **Q8_0** | 128 | 937.80 | 808.53 | **0.862** | 0.8414..0.8819 |
| | 512 | 1120.46 | 2018.11 | **1.801** | 1.7773..1.8063 |
| | 2048 | 1102.04 | 1978.68 | **1.796** | 1.7894..1.8004 |

Reading it:

* **At pp128 MMQ is still the right route** (0.86–0.96; Q6_K is a tie at 1.017 with the CI spanning
  1). At pp512/pp2048 **hipBLAS wins by 1.8–2.1x**. This is not a flat "flip": it is a threshold
  curve, which is exactly what `dense_max_batch` encodes.
* The hipBLAS side is flat across types (1.91–2.04 k tok/s at pp512) — the expected signature of a
  GEMM-bound path with per-type dequant overhead on the other side.
* The MMQ side barely moved relative to the `rdna2` comment (e.g. Q3_K 971 → 966 tok/s, Q8_0 1111 →
  1120); the family mostly did not change these tiles. **What changed the decision is hipBLAS.**

## 5. Crossovers (tuned library)

Prompt-size sweep per type, same paired method, 0/8 dropped in every row:

| type | pp32 | pp64 | pp96 | pp128 | pp160 | pp192 | pp256 | pp384 | pp512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q3_K | – | – | – | **0.877** | – | 1.420 | 1.703 | 1.695 | 2.026 |
| Q4_K | – | – | – | **0.958** | – | 1.493 | 1.782 | 1.704 | 2.062 |
| Q5_K | – | – | – | **0.910** | – | 1.495 | 1.741 | 1.694 | 2.065 |
| Q6_K | 0.566 | 0.874 | 0.818 | **1.062** | 1.592 | 1.571 | – | – | – |
| Q8_0 | – | – | – | **0.838** | 1.338 | 1.326 | 1.572 | 1.545 | – |

* Q3_K/Q4_K/Q5_K/Q8_0 cross **between pp128 and pp192** (0.84–0.96 → 1.33–1.49).
* Q6_K crosses **between pp96 and pp128** (0.818 → 1.02–1.06; two windows gave 1.017 and 1.062).
* **Batch 128 is encoded for all five.** For Q3_K/Q4_K/Q5_K/Q8_0 that is the largest measured
  MMQ-winning batch. For Q6_K it is the lower-penalty end of its range: at pp128 the routes are a
  tie, whereas a threshold of 96 would send pp97–127 to hipBLAS where MMQ is still up to ~18 %
  ahead at pp96.

## 6. Q2_K crossover — 48 is still correct, even with the tuned library

Two sweeps, same window discipline, 0/8 dropped:

| pp | MMQ tok/s | hipBLAS tok/s | ratio |
|---:|---:|---:|---:|
| 8 | 259.92 | 267.69 | 1.030 (MMVQ control: `ne11 <= 8` never reaches this function) |
| 12 | 379.55 | 144.80 | 0.382 |
| 16 | 513.82 | 197.68 | 0.385 |
| 20 | 480.32 | 225.38 | 0.469 |
| 24 | 573.20 | 278.22 | 0.485 |
| 32 | 596.55 | 355.73 | 0.596 |
| 40 | 503.21 | 409.82 | 0.814 |
| **48** | 520.72 | 508.44 | **0.976** |
| **56** | 424.38 | 596.38 | **1.405** |
| 64 | 493.68 | 682.07 | 1.382 |
| 128 | 536.73 | 856.82 | 1.596 |

**The crossover is still between pp48 (0.976, MMQ marginally ahead) and pp56 (1.405)**, so
`RDNA1_Q2K_DENSE_MAX_BATCH = 48` is confirmed under the tuned library as well. This is the one type
the tuned kernels did not move, because its hipBLAS path is dominated by dequantisation: hipBLAS at
pp56 is 596 tok/s vs 2023 tok/s for Q5_K.

## 7. The edit

`ggml/src/ggml-cuda/mmq.cu`, only `rdna1_mmq_rules[]` and its comment:

```cpp
// K-quant / Q8_0 dense threshold, measured with the tuned Tensile library (see the table above).
// Only pascal_older was re-measured; the other families keep MMQ-always.
#if defined(GGML_HIP_MMQ_RDNA1_CFG_PASCAL_OLDER)
static constexpr int64_t RDNA1_KQUANT_DENSE_MAX_BATCH = 128;   // hipBLAS 1.33-2.14x at pp192+
#else
static constexpr int64_t RDNA1_KQUANT_DENSE_MAX_BATCH = INT64_MAX;
#endif

static constexpr rdna1_mmq_rule rdna1_mmq_rules[] = {
    { GGML_TYPE_Q2_K, RDNA1_Q2K_DENSE_MAX_BATCH, 1 },
    { GGML_TYPE_Q3_K, RDNA1_KQUANT_DENSE_MAX_BATCH, 1 },
    { GGML_TYPE_Q4_K, RDNA1_KQUANT_DENSE_MAX_BATCH, 1 },
    { GGML_TYPE_Q5_K, RDNA1_KQUANT_DENSE_MAX_BATCH, 1 },
    { GGML_TYPE_Q6_K, RDNA1_KQUANT_DENSE_MAX_BATCH, 1 },
    { GGML_TYPE_Q8_0, RDNA1_KQUANT_DENSE_MAX_BATCH, 1 },
};
```

* Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_0 keep `moe = 1`: the MoE numbers (4.3–6.2× MMQ) are the morning's and
  were not re-measured; the dense threshold must not leak into `MUL_MAT_ID`.
* `RDNA1_MMQ_ALWAYS` was removed (nothing else used it) to avoid an unused-constant warning.
* The change is scoped to `GGML_HIP_MMQ_RDNA1_CFG_PASCAL_OLDER`, the only family measured with the
  tuned library. The other families were measured with the fallback library and keep their previous
  routing; under a faster hipBLAS they would move the same way, but that is unmeasured.

### 7.1 The caveat that matters for shipping

The new table is correct **only if hipBLAS runs with the tuned Tensile library**. With the stock
`bin\rocblas.stock\library` (fallback kernels) the same measurement gives ratio 0.57–0.81 — i.e.
MMQ is faster at every batch, and this table would send users to the slow route. The table cannot
detect this at runtime; it is a property of the process environment
(`ROCBLAS_TENSILE_LIBPATH`) that the build cannot see.

So the edit must ship together with whatever makes the tuned set the default for the shipped
launcher (set `ROCBLAS_TENSILE_LIBPATH` in the launcher/build-env, or point the default `rocblas.dll`
at a library directory containing the tuned gfx1010 kernels). If that is not part of this change,
the safe alternative is to leave the table at MMQ-always.

## 8. Gates

Run under the GPU lock (`policy-pascal 19:45:33 12`, 19:45:33 → 19:47:01, 1.46 min) on the shipped
`build-scratch` binary:

| gate | command | result |
|---|---|---|
| backend ops | `test-backend-ops.exe test -o MUL_MAT` | **2724/2724 tests passed**, `Backend ROCm0: OK`, 2/2 backends passed |
| Q4_K_T acceptance | `py -3.11 bench\q4kt_accept\run_accept.py` | **110/110 PASS, 0 FAIL** (13.26 s), exit 0 |

Caveat: `build-scratch` was built at 18:11:49, **before** this edit, and rebuilding it is forbidden,
so these gates certify the tree/kernels the change lands in, not the new constant values. The edited
file itself was syntax-checked with the exact compile command from `build-scratch`'s `build.ninja`
(plus `-fsyntax-only`, inside `build-env.cmd`): **exit 0**, only pre-existing `mma.cuh` warnings. A
rebuild (`build-policyp`) and a gate run on the new dispatch would be the next step if the change
ships.

The routing this edit newly enables — Q3_K…Q8_0 through the non-contiguous K-quant hipBLAS converter
at batches above 128 — is already covered on this tree: `bench/policy_hardening` ran
`test-backend-ops -o MUL_MAT` with all five K-quants forced to `cublas` to **2724/2724**, a
configuration that aborted (`0xC0000409`) before the `*_nc_cuda` K-quant fix and is the regression
test for it.

## 9. Windows and GPU-lock ledger

| # | lease | lock line, owner + stamp | acquire → release | length | series | dropped |
|---|---|---|---|---:|---|---:|
| 1 | fallback q2k-cross | `policy-pascal 18:17:28 12` | 18:17:28 → 18:18:11 | 0.71 min | Q2_K ×6 | 0/8 |
| 2 | fallback k35 | `policy-pascal 18:20:45 12` | 18:20:45 → 18:24:41 | 3.94 min | Q3_K, Q5_K | 0/8, 0/8 |
| 3 | fallback k68 — **VOID** | `policy-pascal 18:30:50 12` | 18:30:50 → **TTL overrun**, stale-overwritten by `tensile-gfx1010 18:43:24 12` | 12+ min | Q6_K (12/16 dropped), Q8_0 (aborted) | — |
| 4 | clean Q6_K | `policy-pascal 18:52:31 12` | 18:52:31 → 18:54:26 | 1.91 min | Q6_K | 0/8 |
| 5 | clean Q8_0 | `policy-pascal 18:59:18 12` | 18:59:18 → 19:01:11 | 1.88 min | Q8_0 | 0/8 |
| 6 | gates (1st try) | `policy-pascal 19:01:34 12` | cancelled before any run (library discovery) | — | — | — |
| 7 | tuned Q4_K | `policy-pascal 19:14:37 12` | 19:14:37 → 19:16:04 | 1.46 min | Q4_K | 0/8 |
| 8 | tuned Q5_K | `policy-pascal 19:18:11 12` | 19:18:11 → 19:19:41 | 1.50 min | Q5_K | 0/8 |
| 9 | tuned Q6_K | `policy-pascal 19:22:29 12` | 19:22:29 → 19:24:03 | 1.57 min | Q6_K | 0/8 |
| 10 | tuned Q8_0 | `policy-pascal 19:25:05 12` | 19:25:05 → 19:26:38 | 1.54 min | Q8_0 | 0/8 |
| 11 | tuned Q3_K | `policy-pascal 19:27:58 12` | 19:27:58 → 19:29:25 | 1.44 min | Q3_K | 0/8 |
| 12 | sweep 1 | `policy-pascal 19:30:50 12` | 19:30:50 → 19:34:07 | 3.29 min | Q3_K/Q4_K/Q5_K crosses | 0/8 each |
| 13 | sweep 2 | `policy-pascal 19:36:41 12` | 19:36:41 → 19:39:35 | 2.90 min | Q6_K/Q8_0/Q2_K crosses | 0/8 each |
| 14 | sweep 3 | `policy-pascal 19:40:23 12` | 19:40:23 → 19:41:09 | 0.76 min | Q2_K pp32–128 | 0/8 |
| 15 | gates (2nd try) | `policy-pascal 19:45:33 12` | 19:45:33 → 19:47:01 | 1.46 min | tbo + run_accept | 0 |

Pre-lock condition was checked before every lease (**no `clang`/`hipcc`/`ninja`/`cmake`, CPU < 20 %**,
logged in `run/windows*.log`). Leases waited for foreign owners rather than overwriting them:
`qwen4-ncmoe 18:18:54 12` (92 s), `tensile-gfx1010 18:43:24 12` (~3.5 min), `qwen4-zluda 19:01:24 12`
(~10 min), `qwen4-ncmoe 19:34:13 12` (~2 min). No live foreign lease was ever overwritten.

**Lease 3 is the one failure and it is reported, not hidden.** Mid-window another agent started a
build (`cmake`/`ninja`, PIDs 17412/16964, 18:37:30), CPU hit 100 %, the gate rejected 3 of 4
attempted round-blocks (12 runs) and the retries pushed the lease past its TTL, so
`tensile-gfx1010` correctly took the stale lock at 18:43:24. The Q8_0 gate queued behind it was then
running without a valid lease; I killed it (and its orphaned `llama-bench`) and re-measured both
types with one type per lease and an 8.5-minute watchdog. The contaminated Q6_K round (0.808 /
0.669 / 0.679) agreed with the clean one (0.807 / 0.670 / 0.674) to 0.7 %, which is the gate doing
its job.

## 10. Limits

* **Op-level, single-type models** — a statement about the dispatch decision, not end-to-end chat
  throughput.
* **Only `pascal_older` was measured on the tuned library.** The `rdna2`-family numbers in the old
  comment were taken with the fallback library and are not comparable to §4; they were left alone.
* **The table cannot see `ROCBLAS_TENSILE_LIBPATH`** (§7.1). This is the main open risk of the edit.
* **MoE (`MUL_MAT_ID`) not re-measured**; `moe = 1` is unchanged and the dense thresholds do not
  touch that branch.
* **Decode (`tg`) is untouched by construction**: `ne11 <= 8` never reaches
  `ggml_cuda_should_use_mmq` (MMVQ runs).
* The gates run on the shipped binary, which was built before this edit; a rebuild was forbidden.
  The edited file was syntax-checked with the build's exact command instead.

## 11. Reproduction

```powershell
# tuned library on the SSD (55 MB), so every run reads the same thing
robocopy D:\Ai_Progs\rocm-sdk\bin\rocblas\library F:\rocblas_tuned\library /E

# table, one lease per type (runner checks the quiet condition, takes/releases the lock)
D:\Ai_Progs\Zluda\bench\policy_pascal\measure2.ps1 -Types Q4_K,Q5_K,Q6_K,Q8_0,Q3_K -Tag tuned
D:\Ai_Progs\Zluda\bench\policy_pascal\sweep.ps1 -Series "Q3_K:128,192,256,384,512","Q4_K:128,192,256,384,512","Q5_K:128,192,256,384,512"
D:\Ai_Progs\Zluda\bench\policy_pascal\sweep.ps1 -Series "Q6_K:32,64,96,128,160,192","Q8_0:128,160,192,256,384","Q2_K:8,12,16,20,24,32"
D:\Ai_Progs\Zluda\bench\policy_pascal\sweep.ps1 -Series "Q2_K:32,40,48,56,64,128" -Tag sweep2
D:\Ai_Progs\Zluda\bench\policy_pascal\measure2.ps1 -GatesOnly

# the raw equivalent of one tuned series
py -3.11 bench\quiet_gate.py --rounds 2 --pairs 2 --gpu-max 85 --cpu-max 95 --wait-timeout 600 `
  --report rep_tuned_Q6_K.json `
  --base-env "GGML_CUDA_MMQ_TYPE_OVERRIDE=Q6_K=mmq" --cand-env "GGML_CUDA_MMQ_TYPE_OVERRIDE=Q6_K=cublas" `
  -- D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-bench.exe `
     -m F:\models_llm\tmp_q\gemma-2b-pure-Q6_K.gguf -ngl 99 -fa 0 -p 128,512,2048 -n 0 -r 2

# tables
py -3.11 bench\policy_pascal\summarize.py tuned cross pascal clean
```

Raw data: `rep_tuned_*.json` (primary), `rep_sweep_*.json` / `rep_sweep2_*.json` (crossovers),
`rep_clean_*.json` (first-pass Q6_K/Q8_0 re-runs), `rep_cross_Q2_K.json` (fallback crossover),
`rep_pascal_*.json` (first-pass table, invalid for routing); lease chronology and lock lines in
`run/windows.log`, `run/windows2.log`, `run/windows3.log`.

