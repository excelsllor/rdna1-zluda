# RDNA1 (gfx1010) MMQ policy hardening — re-measured table, K-quant nc fix, new rules table

Owner: `policy-hardening`. GPU: RX 5700 XT, gfx1010, 40 CU, wave32, 8176 MiB, no MFMA/WMMA/dp4a.
Tree: `D:\Ai_Progs\llama.cpp` @ `5a09582-dirty`. Build: **`build-policy`** (my own directory; I never
configured, built or ran `build-scratch`/`build-cuda` beyond running their pre-existing binaries).

---

## 0. TL;DR

1. **The morning table reproduces.** In clean windows the current tree gives, at pp512,
   Q2_K 199.13 / Q3_K 971.36 / Q4_K 821.46 / Q5_K 763.42 / Q6_K 762.86 / Q8_0 1111.12 tok/s MMQ,
   i.e. **0.04–0.75 % away from the morning numbers** (199.21 / 974.32 / 822.90 / 769.18 / 764.33 /
   1104.20). The ratios are 3.246 / 0.654 / 0.788 / 0.840 / 0.848 / 0.576 ± ≤0.020, 0/8 runs dropped.
2. **"MMQ got much faster (Q2_K 199 → 587)" is not a code change and not contention — it is the MMQ
   tile-config family.** On the shipped default (`GGML_HIP_MMQ_RDNA1_CFG=rdna2`) Q2_K MMQ is
   199.13 ± 0.13 tok/s; on the `pascal_older` family the *same tree* gives **585.18 ± 3.4** — which is
   the 587 that was attributed to faster code. Proven twice: a frozen morning binary measured against
   the current tree in one window gives **1.0016 ± 0.002** (Q2_K) and **0.9998 ± 0.002** (Q4_K), and
   the four named switches measure as no-ops for plain K-quants (1.001 ± 0.001 / 0.999 ± 0.003).
3. **The shipped Q2_K policy is right for the shipped family and wrong for the one that is about to
   ship.** rdna2: crossover between pp32 and pp40 → `dense_max_batch = 32` (unchanged). pascal_older:
   crossover between pp48 and pp56 → 48. The table now carries both, selected at compile time by the
   config-family macro.
4. **The nc abort is fixed** (option a, K-quant cases in all three `*_nc_cuda` converters): the
   reproducer goes from `GGML_ASSERT(convert_func != nullptr)` at `ggml-cuda.cu:1967`
   (rc `0xC0000409`) to 21/21 passing, `test-backend-ops -o MUL_MAT` stays **2724/2724** with the
   default policy *and* with every K-quant forced to hipBLAS, `run_accept.py` **110/110**, and PPL on
   gemma-2b Q4_K_M is **bit-identical** before/after (43.4898 both).

---

## 1. Method

### 1.1 What "ratio" means

`ratio = hipBLAS / MMQ` at a given prompt size, from a **paired** A/B in one window
(`bench/quiet_gate.py`, 2 rounds × 2 pairs = 4 pairs, bootstrap 95 % CI over pair medians).
`ratio > 1` means dequant+hipBLAS is faster. Both sides use the same binary and the same weights;
the only difference is `GGML_CUDA_MMQ_TYPE_OVERRIDE="<TYPE>=mmq"` vs `"<TYPE>=cublas"`.

### 1.2 Models and flags

Pure-quantised gemma-2b, one tensor type per file, read from `F:\models_llm\tmp_q` (SSD — `D:` is a
40 MB/s HDD and model load dominates a short run). All six already existed from the morning run
(byte-identical timestamps on `F:`), so nothing was re-quantised:

| file | size | | file | size |
|---|---|---|---|---|
| gemma-2b-pure-Q2_K.gguf | 0.77 GiB | | gemma-2b-pure-Q5_K.gguf | 1.61 GiB |
| gemma-2b-pure-Q3_K.gguf | 1.01 GiB | | gemma-2b-pure-Q6_K.gguf | 1.92 GiB |
| gemma-2b-pure-Q4_K.gguf | 1.32 GiB | | gemma-2b-pure-Q8_0.gguf | 2.49 GiB |

Flags everywhere: `-ngl 99 -fa 0 -p <batch> -n 0 -r 2` (prefill only: `ne11 <= 8` never reaches
`ggml_cuda_should_use_mmq`, it goes to MMVQ, which is why pp8 is the 1.000 sanity row below).

### 1.3 Which build/config each row was measured on

| tag | binary | `GGML_HIP_MMQ_RDNA1_CFG` | `GGML_CUDA_MMQ_J` |
|---|---|---|---|
| `table`, `cross`, `bins*`, `sw*` | `build-policy` (mine, 17:48) | **rdna2** (default; confirmed in the compile line: `-DGGML_HIP_MMQ_RDNA1_CFG_RDNA2=1`) | unset (default heuristic) |
| `pascal`, `pascalcross` | `bench/mmq_rdna1_cfg/bin/pascal_older/llama-bench.exe`, built by agent `mmq-rdna1-cfg` from the same tree with `-DGGML_HIP_MMQ_RDNA1_CFG=pascal_older` | **pascal_older** | unset |
| `bins` "old" side | `bench/mmq_cfg/bin-ref/llama-bench.exe` (frozen 12:14 build, pre-dating the dot16/tokstep/dequant-fast/rdna1-cfg work) | rdna2-equivalent (predates the switch) | unset |

I did not pass `GGML_CUDA_MMQ_J` anywhere, so every row is the default J heuristic; the `J=16`
experiment is `mmq-rdna1-cfg`'s, not mine.

### 1.4 Window conditions

For every series: `foreign_gpu_pct` (mean per run, worst single sample) and `cpu_pct` from
`quiet_gate.py`'s own monitors, `dropped` = `dropped_runs/attempts`. Before each series a helper
(`Wait-QuietMachine` in `ab_route.ps1`/`ab_bins.ps1`) verified that **no** `clang|clang++|hipcc|
ninja|cmake|lld-link` process was alive.

Honest statement about the CPU: **the CPU was not below 20 % in every window.** An unrelated process
(`llama-bench` pid 15652, `zluda-fix`'s ZLUDA PTX→LLVM translation job, alive 16:48–~18:00, up to
28 min of CPU time) plus the desktop held the CPU at a 13–31 % median with single samples up to
74 %. No compiler was running in any window, the foreign **GPU** load stayed at 8–17 % median, and
the results are self-consistent to 0.1–1.5 % with 0/8 dropped — and they reproduce the morning
numbers, which were taken under a different load, to <1 %. So the residual CPU load is not visible
in the result, but it was not zero and I am not going to claim a clean-20 % window that I did not have.

Additionally `quiet_gate.py`'s PDH GPU counter intermittently returned nothing ("-" in its log) after
the first sample of a run, so the GPU-side gate was blind in some runs; the paired design and the
0.1–1.5 % CIs are what carry those windows.

### 1.5 One contaminated block, voided (kept as evidence)

Window 17:08–17:16 collided with agent `mmq-rdna1-cfg` (I released at 17:06:47, slept the protocol
60 s and then wrote my lock line at 17:07:49 **without re-reading the file**, clobbering their
17:07:25 lease — my mistake; `take_lock.ps1` now always re-reads before writing). The numbers from
that block are void and are **not** in any table below: Q2_K came out at pp128 123.62 ± 46.2 and
pp512 173.24 ± 23.1 tok/s (a 37 % CI on an otherwise 1 % measurement), which is exactly the
signature of two agents interleaving on the card. Files are kept as
`rep_void_collision_{Q2_K,Q3_K,Q4_K}.json` / `run_void_collision_*.log`. Everything in §2 was
re-measured from scratch in exclusive windows.

Lock timeline of the quoted blocks (`D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock`, owner `policy-hardening`,
12 min TTL, 60 s gap between leases): 17:19:04, 17:28:33, 17:37:55, 17:48:33, 17:52:04, 17:54:40,
17:57:56. No other agent held a lease during any of those.

---

## 2. Re-measured table (Task 1)

All figures tok/s, `ratio = hipBLAS/MMQ`, CI = bootstrap 95 % over 4 pairs, **0 dropped runs in
every one of the 18 series**. Family: **rdna2** (today's shipped default).

| type | MMQ pp128 | hipBLAS pp128 | ratio pp128 | MMQ pp512 | hipBLAS pp512 | ratio pp512 | MMQ pp2048 | hipBLAS pp2048 | ratio pp2048 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q2_K | 191.48 | 665.33 | **3.475** (3.456–3.520) | 199.13 | 646.32 | **3.246** (3.229–3.270) | 197.75 | 627.57 | **3.174** (3.165–3.180) |
| Q3_K | 822.18 | 625.23 | **0.760** (0.744–0.769) | 971.36 | 635.74 | **0.654** (0.643–0.658) | 933.12 | 619.96 | **0.664** (0.663–0.666) |
| Q4_K | 711.33 | 658.17 | **0.925** (0.920–0.929) | 821.46 | 647.13 | **0.788** (0.781–0.794) | 792.35 | 628.32 | **0.793** (0.792–0.795) |
| Q5_K | 658.09 | 658.02 | **1.000** (0.990–1.010) | 763.42 | 641.55 | **0.840** (0.837–0.847) | 739.92 | 627.35 | **0.848** (0.846–0.851) |
| Q6_K | 658.80 | 657.64 | **0.998** (0.991–1.004) | 762.86 | 647.01 | **0.848** (0.845–0.849) | 738.58 | 627.60 | **0.850** (0.849–0.854) |
| Q8_0 | 916.81 | 651.01 | **0.710** (0.691–0.717) | 1111.12 | 640.05 | **0.576** (0.576–0.582) | 1058.12 | 623.68 | **0.589** (0.588–0.593) |

Window conditions (per series, identical for its three prompt sizes):

| series | dropped | foreign GPU % med(mean)/max(sample) | CPU % med(mean)/max(sample) | window |
|---|---|---|---|---|
| Q2_K | 0/8 | 16.8 / 16.8 | 24 / 62 | 17:19:05–17:23:04 |
| Q3_K | 0/8 | 10.0 / 22.2 | 30 / 74 | 17:23:11–17:25:10 |
| Q4_K | 0/8 | 11.5 / 26.9 | 23 / 62 | 17:25:11–17:27:09 |
| Q5_K | 0/8 | 7.8 / 32.1 | 15 / 54 | 17:28:35–17:30:44 |
| Q6_K | 0/8 | 10.4 / 36.6 | 16 / 59 | 17:30:45–17:32:57 |
| Q8_0 | 0/8 | 11.7 / 45.1 | 16 / 57 | 17:32:58–17:35:02 |

Reading it:

* **Q2_K is the only type where hipBLAS wins**, and it wins by 3.2–3.5× at every prefill size —
  because its MMQ path is pathologically slow on this card (199 tok/s, 5× slower than Q3_K, which
  moves *more* bits). That is a tile-config problem, not a Q2_K problem: see §2.2.
* **Q3_K…Q8_0: MMQ wins at pp512 and pp2048** by 1.18–1.74×, with the single exception of
  **Q5_K/Q6_K at pp128, where the two routes are exactly tied** (1.000 ± 0.010, 0.998 ± 0.006): at
  that batch both are weight-bandwidth bound and the compute side does not decide anything. I state
  that rather than encoding it — a `dense_max_batch` cannot express "tie only at 128" and their
  pp512/2048 ratio is a clear 0.84–0.85.
* Every pp2048 CI is tighter than its pp512 CI: the longer kernel amortises launch jitter.

### 2.1 Morning table vs today (same family, same models)

| type | MMQ pp512 morning | MMQ pp512 now | Δ | ratio morning | ratio now | Δ |
|---|---:|---:|---:|---:|---:|---:|
| Q2_K | 199.21 | 199.13 | −0.04 % | 3.203 | 3.246 | +1.3 % |
| Q3_K | 974.32 | 971.36 | −0.30 % | 0.650 | 0.654 | +0.7 % |
| Q4_K | 822.90 | 821.46 | −0.17 % | 0.777 | 0.788 | +1.4 % |
| Q5_K | 769.18 | 763.42 | −0.75 % | 0.828 | 0.840 | +1.5 % |
| Q6_K | 764.33 | 762.86 | −0.19 % | 0.836 | 0.848 | +1.4 % |
| Q8_0 | 1104.20 | 1111.12 | +0.63 % | 0.576 | 0.576 | 0.0 % |

The morning numbers were **not** measurably damaged by the compiles that were running beside them:
they reproduce to within 0.75 % a day of tree changes later. The +1.3–1.5 % on the ratios is a small
systematic drift of the hipBLAS side (637→647 tok/s), not of MMQ.

### 2.2 The same table on `pascal_older`, the family that is about to become the default

| type | MMQ pp128 | ratio pp128 | MMQ pp512 | ratio pp512 | MMQ pp2048 | ratio pp2048 |
|---|---:|---:|---:|---:|---:|---:|
| Q2_K | 518.17 | **1.291** (1.275–1.303) | 585.18 | **1.105** (1.094–1.111) | 570.92 | **1.097** (1.096–1.098) |
| Q4_K | 855.06 | **0.767** (0.752–0.784) | 996.66 | **0.645** (0.644–0.647) | 957.25 | **0.652** (0.650–0.653) |

(0/8 dropped in all six series; hipBLAS side unchanged, 642–669 tok/s, which is the expected sanity
check — the family only changes MMQ tile shapes.)

* Q4_K: 821.46 → 996.66 (+21.3 %), ratio 0.788 → 0.645 — matches `mmq-rdna1-cfg`'s 1.215 ± 0.002.
* Q2_K: 199.13 → 585.18 (**+194 %**), ratio 3.246 → 1.105. The family is worth **2.9× on Q2_K** and
  only 1.2× on Q4_K, so it does not just shift all rows, it changes the answer for Q2_K: on
  `pascal_older` hipBLAS is only 10–29 % ahead of MMQ instead of 3.2×.

**Conclusion for the policy:** every "MMQ always" row stays correct under a faster MMQ (making MMQ
faster cannot make hipBLAS win). Only Q2_K's threshold moves, and it moves *right*.

---

## 3. Q2_K crossover (Task 1b)

`ratio = hipBLAS/MMQ` per prompt size; 0/8 dropped in both sweeps. pp8 is MMVQ on both sides by
construction (`ne11 <= 8` never reaches `should_use_mmq`) and is included as the 1.000 control.

| pp | **rdna2** MMQ | hipBLAS | ratio | **pascal_older** MMQ | hipBLAS | ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 260.67 | 261.73 | 1.004 | 260.06 | 261.57 | 1.006 |
| 9 | 249.87 | 85.08 | 0.340 | 281.19 | 83.03 | 0.295 |
| 16 | 421.67 | 147.06 | 0.349 | 496.93 | 148.19 | 0.298 |
| 32 | 320.23 | 296.19 | 0.925 | 574.15 | 289.69 | 0.505 |
| 40 | 311.58 | 357.19 | **1.146** | 504.56 | 358.33 | 0.710 |
| 48 | 250.28 | 424.89 | 1.698 | 507.16 | 428.40 | 0.845 |
| 56 | 136.57 | 491.71 | 3.600 | 416.26 | 491.39 | **1.181** |
| 64 | 156.21 | 560.24 | 3.587 | 473.25 | 557.50 | 1.178 |
| 128 | 192.00 | 671.74 | 3.499 | 537.43 | 672.43 | 1.251 |
| 256 | — | — | — | 574.30 | 757.18 | 1.318 |
| 512 | — | — | — | 597.24 | 646.94 | 1.083 |

* **rdna2: crossover between pp32 (0.925) and pp40 (1.146)** — exactly the morning result
  (0.904 / 1.306), so `dense_max_batch = 32` is still correct for the shipped family.
* **pascal_older: crossover between pp48 (0.845) and pp56 (1.181)** → threshold 48.
* Both curves have the same non-monotone cliff at pp56–64 on the MMQ side (rdna2 250 → 137 tok/s,
  pascal 507 → 416): a wave/tile quantisation effect that no "MMQ until N" threshold can express.
  It makes the two crossover candidates 48 and 56; I encode the conservative end of the measured
  range (48) so the rule never sends a batch to MMQ that was measured to prefer hipBLAS.

---

## 4. Code vs measurement conditions (Task 1c)

### 4.1 Same configuration twice: frozen morning binary vs current tree

Both sides forced to MMQ, same model, same flags, same window, alternating:

| series | base (12:14 binary) | cand (17:48 binary) | ratio | 95 % CI | dropped |
|---|---:|---:|---:|---|---:|
| Q2_K pp512 | 199.18 | 199.50 | **1.0016** | 1.0002–1.0037 | 0/8 |
| Q4_K pp512 | 821.84 | 821.67 | **0.9998** | 0.9987–1.0018 | 0/8 |
| Q2_K pp512 (repeat) | 199.92 | 199.44 | **0.998** | 0.995–1.001 | 4/12 |

The second Q2_K row is the same series re-run in a later window (it dropped 4/12 runs and repeated
the round, which is the gate doing its job); it agrees.

**Nothing the tree gained since 12:14 changes MMQ throughput for plain K-quants — the total effect
of the dot16 / tokstep / dequant-fast / rdna1-cfg work on this path is ≤0.2 %.**

### 4.2 The four named switches, measured instead of argued

| experiment | measurement | result |
|---|---|---|
| `GGML_Q4KT_MMQ_DOT=0`, `GGML_Q4KT_MMQ_TOKSTEP=1`, `GGML_CUDA_DEQUANT_FAST=0` vs current defaults, MMQ route | Q2_K pp512 199.10 → 199.31, Q4_K 821.60 → 820.59 | **1.001 ± 0.001** and **0.999 ± 0.003**, 0/8 dropped |
| `GGML_CUDA_DEQUANT_FAST=1` vs default, **hipBLAS** route, Q2_K | pp128 669.54 → 662.20, pp512 645.54 → 643.39, pp2048 628.16 → 626.73 | **0.989 / 0.997 / 0.998** — the optional fast dequant buys nothing on this card (as its own report says), and it cannot touch the MMQ side at all |
| `GGML_HIP_MMQ_RDNA1_CFG` | compile-time (`-DGGML_HIP_MMQ_RDNA1_CFG=<family>`, `ggml/src/ggml-hip/CMakeLists.txt:125`); the build-policy compile line is `-DGGML_HIP_MMQ_RDNA1_CFG_RDNA2=1`; there is no runtime variable | A/B needs two binaries (§2.2 uses `mmq-rdna1-cfg`'s) |

Static reason (why the above had to come out as it did): every `mmq-q4kt.cu` entry point begins with
`if (src0->type != GGML_TYPE_Q4_K_T) return false;` (`ggml-cuda.cu:2364,2602`, `mmq-q4kt.cu:347`), and
`Q4_K_T` is a *different type* from `Q4_K`. A pure-quantised gemma-2b `Q4_K` tensor never reaches the
dot/tokstep code. `GGML_CUDA_DEQUANT_FAST` defaults to 0 and only ever affected the hipBLAS side.

### 4.3 Verdict

> The morning-vs-now difference is **not** code and **not** contention. There is no difference at all
> on the shipped configuration: the same binary pair differs by 0.2 % and the morning table
> reproduces to 0.75 %. The 199 → 587 observation is the **`GGML_HIP_MMQ_RDNA1_CFG` family** — 587 is
> what Q2_K does under `pascal_older` (measured here: 585.18 ± 3.4). Contention did exist on this box
> and it did void one of my windows (§1.5), but it never produced a 3× shift on a 0.1 % measurement.

---

## 5. Non-contiguous K-quant abort (Task 2)

### 5.1 Root cause

`ggml_cuda_mul_mat_cublas_impl()` has two conversion paths for `src0`
(`ggml/src/ggml-cuda/ggml-cuda.cu:1952-1975`):

* `ggml_is_contiguously_allocated(src0)` → `traits::convert()` (`ggml_get_to_fp16_cuda`, …), which
  covers every quant type;
* otherwise → `traits::convert_nc()` (`ggml_get_to_fp16_nc_cuda`, …), a **row-strided** dequantise
  with cases only for `Q1_0/Q2_0/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/F32/F8_E4M3/BF16`.

For a K-quant weight that is not contiguously allocated, `convert_nc()` returns `nullptr` and the
caller hits `GGML_ASSERT(convert_func != nullptr)` at `ggml-cuda.cu:1967` → abort. This is upstream
code, but our shipped `Q2_K -> hipBLAS` rule makes it reachable: the policy only sends a tensor to
the hipBLAS route above the MMVQ batch threshold, so the abort appears exactly there.

### 5.2 Reproducer (pre-fix binary, all K-quants forced to the hipBLAS route)

```
test-backend-ops.exe test -o MUL_MAT -p "type_a=q4_K.*k_v=[1-9]"
  GGML_CUDA_MMQ_TYPE_OVERRIDE="Q2_K=cublas,Q3_K=cublas,Q4_K=cublas,Q5_K=cublas,Q6_K=cublas"

MUL_MAT(type_a=q4_K,...,n=2,k=1024,...,k_v=1280,...): OK      <- n <=  8: MMVQ, never reaches the policy
MUL_MAT(type_a=q4_K,...,n=3,...): OK
MUL_MAT(type_a=q4_K,...,n=5,...): OK
MUL_MAT(type_a=q4_K,...,n=8,...): OK
D:/Ai_Progs/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu:1967:
  GGML_ASSERT(convert_func != nullptr) failed          <- n = 9: first case past the MMVQ threshold
rc = -1073740791 (0xC0000409)
```

`k_v = 1280 > k = 1024` is the test suite's "`k` is longer in memory than the tensor uses" view, i.e.
`nb[1] > ne[0]*type_size`: exactly the non-contiguous-but-row-perfect case the nc converter is for.
The same filter run against the full K-quant set (`type_a=q[235689].*k_v=[1-9]`) aborts too:
`before` rc = `0xC0000409`, `after` **21/21 passed**.

### 5.3 Fix (option a: add the K-quant cases to the nc converter)

`ggml/src/ggml-cuda/convert.cu`, new `dequantize_block_nc_k()` + `dequantize_block_nc_k_cuda()`:
one group of `nthreads` threads per **256-element super-block**; `blockIdx.y/z` walk the
`(ne01, ne02*ne03)` dimensions exactly like the existing `dequantize_block()` nc kernel (same
`fast_div_modulo(ne02)` decomposition, same block-unit `s01/s02/s03`, same contiguous output index
`(i0203*ne01 + i01)*ne00 + i00`). The device body is the **same** `dequantize_q*_K()` from
`dequantize.cuh` that the contiguous `dequantize_row_q*_K_cuda()` path uses, so the values are
identical to the contiguous path by construction — only the row origin differs. `nthreads` is 32 for
`Q4_K` and 64 for `Q2_K/Q3_K/Q5_K/Q6_K`, matching the layout those functions require
(`dequantize.cuh:124`).

Registered in **all three** nc converters (fp16, bf16, fp32) because the compute type is chosen per
device and per `GGML_PREC_*` (`ggml-cuda.cu:2130-2151`); fixing only fp16 would leave the same abort
one `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32` away.

Why not option (b): making the source contiguous first costs a full-size allocation plus a copy per
call on the hipBLAS side — the side that is supposed to be cheaper; and routing to MMQ when the
conversion is unavailable would make *which algorithm runs* depend on a memory-layout accident,
which is precisely the hidden coupling this task exists to remove.

**No results change for paths that work today**: the added `case` labels were `default: return
nullptr` before, so a contiguous tensor takes byte-identical code, and the nc path only exists for
tensors that previously aborted.

### 5.4 Gates (all on the final tree, after the table change)

| gate | result |
|---|---|
| `test-backend-ops.exe test -o MUL_MAT` | **2724/2724** (68.7 s) — unchanged count |
| same with all five K-quants forced to `cublas` | **2724/2724** — this run aborts pre-fix, so it is both the proof and the regression test |
| `py -3.11 bench\q4kt_accept\run_accept.py` | **110/110 PASS**, 0 FAIL (12.2 s) |
| PPL, gemma-2b Q4_K_M, `-b 512 --chunks 16`, before (build-scratch 13:22) vs after (build-policy) | **43.4898 ± 2.78847** both, delta **0.000000** |

---

## 6. New rules table (Task 3)

`ggml/src/ggml-cuda/mmq.cu`, `rdna1_mmq_rules[]` rewritten with the numbers above, same struct, same
comment format, every row citing its measured ratio; the only structural addition is that the Q2_K
threshold is now a named constant selected by the config family, because that is what the
measurement says it is:

```cpp
#if defined(GGML_HIP_MMQ_RDNA1_CFG_PASCAL_OLDER)
static constexpr int64_t RDNA1_Q2K_DENSE_MAX_BATCH = 48;   // crossover between pp48 and pp56
#else
static constexpr int64_t RDNA1_Q2K_DENSE_MAX_BATCH = 32;   // crossover between pp32 and pp40
#endif

static constexpr rdna1_mmq_rule rdna1_mmq_rules[] = {
    { GGML_TYPE_Q2_K, RDNA1_Q2K_DENSE_MAX_BATCH, 1 },
    { GGML_TYPE_Q3_K, RDNA1_MMQ_ALWAYS, 1 },
    { GGML_TYPE_Q4_K, RDNA1_MMQ_ALWAYS, 1 },
    { GGML_TYPE_Q5_K, RDNA1_MMQ_ALWAYS, 1 },
    { GGML_TYPE_Q6_K, RDNA1_MMQ_ALWAYS, 1 },
    { GGML_TYPE_Q8_0, RDNA1_MMQ_ALWAYS, 1 },
};
```

What changed and what did not:

* **Q2_K**: routing unchanged on the shipping `rdna2` family (32); becomes 48 if the build uses
  `pascal_older`. Both values are measured crossovers, not interpolation.
* **Q3_K/Q4_K/Q5_K/Q6_K/Q8_0**: routing unchanged (`MMQ always`). Their re-measured ratios
  (0.654/0.788/0.840/0.848/0.576 at pp512, all CIs ≤0.020) confirm the existing rule with today's
  numbers, and the rule is additionally robust: making MMQ faster can only widen its win.
* **No type is within noise of 1.0 at pp512**, so no "tie" rule had to be invented. The two
  genuine ties (Q5_K 1.000, Q6_K 0.998 at **pp128**) are documented in the comment and deliberately
  not encoded — a `dense_max_batch` cannot express a tie at one batch size, and both types are a
  clear MMQ win at pp512/pp2048 where the decision actually matters.
* **Types I did not measure** (Q4_0/Q4_1/Q5_0/Q5_1, all IQ-quants, MXFP4/NVFP4) keep exactly the
  routing they had: they fall through to `mmq.cu:655`, which on RDNA1 returns "MMQ".
* **MoE (`n_experts > 0`)**: the `moe = 1` column keeps the morning's 4.3–6.2× measurements. The
  Q2_K threshold cannot leak into the expert path — `should_use_mmq()` returns on `rule.moe` before
  it looks at `dense_max_batch` — and the comment now says explicitly that those MoE numbers were
  not re-measured here.

Note for whoever flips the default: since `pascal_older` changes MMQ by +21 % (Q4_K) to +194 %
(Q2_K), it re-opens *every* row. The safe, measured statement is the one encoded above — nothing
regresses with the faster family, and Q2_K's threshold becomes 48. If the family flips, the Q3_K…
Q8_0 rows should be re-confirmed on it (I measured only Q2_K and Q4_K there).

---

## 7. What I did not measure

* **MoE / `MUL_MAT_ID`** — the `moe = 1` column is the morning's numbers, not re-measured (no
  real-size MoE model fits this card; `.rocmlibs/GPU_PROTOCOL.md` and the morning report both cover
  why). Only static reasoning is offered for the Q2_K threshold not affecting that branch.
* **`pascal_older` for Q3_K, Q5_K, Q6_K, Q8_0** — only Q2_K and Q4_K were re-measured on the faster
  family. Their `MMQ always` rule cannot flip under a faster MMQ, but their exact ratios on that
  family are unmeasured.
* **The other config families** (`pascal_dp4a`, `gcn`, `ampere`, `rdna3`) and the `GGML_CUDA_MMQ_J`
  heuristic — `mmq-rdna1-cfg`'s task; I only verified that `rdna2` is what `build-policy` compiled.
* **Decode (`tg`)** — `ne11 <= 8` never reaches `ggml_cuda_should_use_mmq` (MMVQ runs instead), so
  decode is untouched by this policy by construction; I did not measure it.
* **End-to-end model prefill** (a real chat model's pp/tg) — the table is an op-level statement about
  the dispatch decision at a given batch, measured on single-type models.
* **IQ-quants and the non-K quant types** — not measured, not routed to hipBLAS, and therefore their
  nc converter case is still `nullptr` (that abort predates this task and is unreachable through the
  shipped policy; it would need the same treatment if a policy ever sends them to hipBLAS).
* **The ZLUDA (`build-cuda`) path** — out of scope; `zluda-fix` was running its own job on the card
  during part of my session and is reported in §1.4 only as a load source.

---

## 8. Reproduction

```powershell
# build (own directory; run_accept/test-backend-ops/PPL only — never build-scratch)
cmd /c 'D:\Ai_Progs\Zluda\build-env.cmd cmake -S . -B build-policy -G Ninja -DCMAKE_BUILD_TYPE=Release
  -DGGML_HIP=ON -DGGML_HIP_MMQ_MFMA=ON -DGGML_HIP_NO_VMM=ON -DGGML_HIP_GRAPHS=ON
  -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON -DGGML_NATIVE=ON -DCMAKE_HIP_ARCHITECTURES=gfx1010
  -DCMAKE_PREFIX_PATH=D:\Ai_Progs\rocm-sdk
  -DCMAKE_C_COMPILER=D:/Ai_Progs/rocm-sdk/bin/hipcc.exe
  -DCMAKE_CXX_COMPILER=D:/Ai_Progs/rocm-sdk/bin/hipcc.exe
  -DCMAKE_AR=D:/Ai_Progs/rocm-sdk/lib/llvm/bin/llvm-ar.exe
  -DCMAKE_RANLIB=D:/Ai_Progs/rocm-sdk/lib/llvm/bin/llvm-ranlib.exe'
cmd /c 'D:\Ai_Progs\Zluda\build-env.cmd ninja -C build-policy llama-bench llama-perplexity test-backend-ops'

# per-type paired A/B (rdna2 family, own lock); Tag picks the report files
cd D:\Ai_Progs\Zluda\bench\policy_hardening
.\take_lock.ps1 -Owner policy-hardening -TtlMin 12
.\ab_route.ps1 -Tag table -Types Q2_K,Q3_K,Q4_K,Q5_K,Q6_K,Q8_0 -Prompts "128,512,2048"
.\ab_route.ps1 -Tag cross -Types Q2_K -Prompts "8,9,16,32,40,48,56,64,128"
# same table on the faster family (binary built by agent mmq-rdna1-cfg)
.\ab_route.ps1 -Tag pascal -BinDir D:\Ai_Progs\Zluda\bench\mmq_rdna1_cfg\bin\pascal_older -Types Q2_K,Q4_K
.\ab_route.ps1 -Tag pascalcross -BinDir D:\Ai_Progs\Zluda\bench\mmq_rdna1_cfg\bin\pascal_older -Types Q2_K `
    -Prompts "8,9,16,32,40,48,56,64,128,256,512"
# code vs contention: frozen morning binary vs current tree, and the named switches
.\ab_bins.ps1 -Tag bins  -Route mmq -Types Q2_K,Q4_K -Prompts 512
.\ab_bins.ps1 -Tag sw    -BinBase D:\Ai_Progs\llama.cpp\build-policy\bin -BinCand D:\Ai_Progs\llama.cpp\build-policy\bin `
    -Route mmq -Types Q2_K,Q4_K -Prompts 512 -EnvNew "GGML_Q4KT_MMQ_DOT=0;GGML_Q4KT_MMQ_TOKSTEP=1;GGML_CUDA_DEQUANT_FAST=0"
Remove-Item D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock

# nc abort, before vs after (uses the GPU)
.\nc_gate.ps1 -Mode narrow                       # before: abort, after: pass
# gates
cd D:\Ai_Progs\llama.cpp\build-policy\bin
$env:GGML_CUDA_MMQ_TYPE_OVERRIDE="Q2_K=cublas,Q3_K=cublas,Q4_K=cublas,Q5_K=cublas,Q6_K=cublas"
.\test-backend-ops.exe test -o MUL_MAT            # 2724/2724 (also without the override)
py -3.11 D:\Ai_Progs\Zluda\bench\q4kt_accept\run_accept.py   # 110/110
cd D:\Ai_Progs\Zluda\bench\policy_hardening; .\ppl_gate.ps1   # 43.4898 both sides

# report tables straight from the gate JSONs
py -3.11 summarize.py table pascal cross pascalcross bins bins2 sw sw2
```

Files in `bench/policy_hardening/`: `ab_route.ps1`, `ab_bins.ps1`, `nc_gate.ps1`, `ppl_gate.ps1`,
`take_lock.ps1`, `summarize.py`, `rep_*.json` (gate reports), `run_*.log` (gate console logs),
`tbo_*.txt` (test-backend-ops runs), `ppl_*.log.txt`, `rep_void_collision_*.json` (§1.5 evidence).
