# Tensile on gfx1010: which kernel set actually runs, and what the other one is worth

Date: 2026-12-05. Card: RX 5700 XT (`gfx1010:xnack-`, 40 CU, 8 GB). Agent `tensile-gfx1010`.
Trees: `D:\Ai_Progs\Zluda` (lab), `D:\Ai_Progs\llama.cpp\build-scratch` (production HIP binary, not
rebuilt). **Nothing in the ROCm SDK was modified**: every experiment either set
`ROCBLAS_TENSILE_LIBPATH` or pointed a *scratch copy* of `rocblas.dll` at scratch copies of the
libraries (`bench/tensile_gfx1010/libs/`).

---

## 1. TL;DR

1. **The plateau is the Tensile library, not a kernel we lack.** Today's runtime loads
   `D:\Ai_Progs\rocm-sdk\bin\rocblas.stock\library`, and **every per-type `.dat` in that directory is a `*_fallback_*` file** — generic fallback kernels, no tuned gfx1010 kernel at all. The tuned pack
   (207 / 464 / 559 solutions for fp16 / fp16-f32acc / fp32) has been sitting in
   `bin\rocblas\library` all along, unused, because the DLL that loads looks in `<dll_dir>\library`
   first and the tuned pack sits one directory further up.
2. **A better Tensile kernel is available, and reaching it costs one environment variable** — no
   download, no rebuild, no DLL swap:
   `ROCBLAS_TENSILE_LIBPATH=D:\Ai_Progs\rocm-sdk\bin\rocblas\library`.
   End-to-end on `gemma-2b-it.Q4_K_M` pp512 with `GGML_CUDA_MMQ_TYPE_OVERRIDE=Q4_K=cublas` it is
   worth **2.274x ± 0.027** (597.4 -> 1358.1 tok/s, 0/8 runs dropped) and, against the previous best
   workaround (`GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32`), **1.892x ± 0.006** (716.5 -> 1355.8 tok/s).
3. fp16 GEMM goes **3.20 -> 11.56 TFLOPS** at `512x2048x2048` (3.6x), **3.51 -> 11.32** at
   `512x8192x2048` (3.2x), **2.14 -> 12.59** at `2048^3` (5.9x), and **0.17 -> 3.88** (22x) on the
   batched attention shape `512x512x256, batch 8`.
4. With the tuned library the `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32` trick becomes **counter-productive**
   (fp16 compute 1374 tok/s vs fp32 compute ~1000).
5. The tuned pack performs the same under **both** installed DLLs (11.56 TF under the 5.7.0 that is
   on `PATH`, 11.90 under the 5.1.1 it was built for — 3%, i.e. noise). So the DLL question is moot:
   only the library matters. (An earlier, cold-window measurement suggested a 2.3x DLL gap; it does
   not reproduce — see §6. Nothing was built or fetched on the strength of it.)
6. On the **default** (MMQ + flash-attn) route the library choice changes nothing: default `pp512`
   issues **zero** cublas calls (`GGML_CUDA_MMDEBUG` prints no line), so the variable must not be
   sold as a general win — it only pays on routes that actually call rocBLAS.
7. `fekoester/gfx1010-tuned-rocblas` is **not needed**: its fp32 7.2-7.9 TF and fp16-f32acc 5.3-6.6 TF
   claims already reproduce with the pack we have (7.04-7.25 TF, 6.78-7.35 TF). Its fp16-fp16acc
   15-15.8 TF is 1.27x above our 12.36-12.59 TF and would need an artifact built for the exact
   installed rocBLAS — theirs is 5.8.0.8faffed0f, Linux/TheRock. §7.

---

## 2. Inventory: what is on disk

Two complete rocBLAS installations plus two snapshots inside one of them:

| path | DLL | Tensile library | files |
|---|---|---|---|
| `bin\rocblas.dll` | rocBLAS **5.1.1.** built from `D:\rocm\rocBLAS-rocm-7.1.1` (source tree no longer on disk; `TensileManifest.txt` records the build paths) | `bin\rocblas\library` | 287: 89 `.dat`, 165 `.hsaco`, 32 `.co`, 1 `.txt` |
| `bin\rocblas.stock\` | rocBLAS **5.7.0.416eae89** (CI build, `C:/home/runner/_work/rockrel/...`) | `bin\rocblas.stock\library` | 330: 165 `.dat`, 165 `.hsaco` |
| `bin\rocblas\library.pre-m1` | — | snapshot of `TensileLibrary_lazy_gfx1010.dat` | 1 file |
| `bin\rocblas\library.pre-bf16` | — | snapshot + rollback recipe for a bf16 (`BB_HPA`) experiment | 2 files |

Sizes: tuned pack 55.1 MB, stock pack 27.6 MB. `PATH` puts `...\bin\rocblas.stock` first, so the
**5.7.0 DLL** is what loads (verified with `rocblas_get_version_string` on both files).

### 2.1 Tuned pack (`bin\rocblas\library`, built for the 5.1.1 DLL)

Tuned (non-`fallback`) gfx1010 libraries exist for exactly the three families this task needs, plus
fallback twins and an inert bf16 addition:

| family (gfx1010) | solutions | benchmark points | macro tiles present | nearest-key pick at `512x2048x2048` |
|---|---|---|---|---|
| `HH` (f16 in/out, **f16 acc**) | 207 | 1597 | `128x128x16` x30, `128x64x16`, `64x64x16`, `128x256x16`, `256x256x16` ... | `MT128x128x16`, sol `1077939066` |
| `HH_HPA` (f16 in/out, **f32 acc**) | 464 | 5791 | `128x128x16` x48, `32x32x8`, `128x64x16` ... | exact key, `MT128x128x16`, sol `1077939297` |
| `SS` (f32) | 559 | 10445 | `128x128x16` x53, `64x64x8`, `128x128x8` ... | exact key, `MT128x128x8`, sol `1077940074` |
| `BB_HPA` (bf16) | 90 | **none** | `128x128x{8,16,32}` | **not selectable** — no benchmark table |
| `HH`/`HH_HPA`/`SS` `_fallback` | 12 / 24 / 4 | 16 / 148 / 4 | `64x64x8`, `64x32x8`, `128x64x12` | fallback kernels |

`TensileManifest.txt` plus the `library.pre-*` snapshots and the Tensile benchmark-client logs in
`D:\Ai_Progs\TensileLab\` (dated 2026-11-29) show this pack came from a local rocBLAS-7.1.1 source
build, not from AMD's package. The 8 `BB_HPA_*_gfx1010.dat` files are a later bf16 experiment; they
carry no benchmark table, so no problem can ever match them — inert, not harmful.

### 2.2 Stock pack (`bin\rocblas.stock\library`, built for the 5.7.0 DLL)

165 `.dat` = 3 lazy index files + 162 per-type files = 54 family/transpose combinations x 3 architectures (gfx1010/1011/1012), and the file
names say it outright: **every one carries `_fallback_` plus an arch suffix**, e.g.
`TensileLibrary_Type_HH_Contraction_l_Alik_Bljk_Cijk_Dijk_fallback_gfx1010.dat`. There is no
`..._HH_..._gfx1010.dat` (tuned) for any family. Contents confirm it:

| family (gfx1010) | solutions | benchmark points | key lattice | pick at `512x2048x2048` |
|---|---|---|---|---|
| `HH` | 12 | 16 | `(1,5504)` only | `MT64x64x8`, 32-bit loads |
| `HH_HPA` | 24 | 148 | `(1,127,128,129)` x `(1,63,64,65)` | `MT64x32x8` |
| `SS` | 4 | 4 | `(5504,5504,5504)` only | `MT128x64x12` |
| `BB_HPA` | 28 | 148 | as `HH_HPA` | `MT64x32x8` |

This is a *correctness* library: it can solve everything, quickly nowhere.

### 2.3 The `-xnack-` question

The tuned pack's code objects are `Kernels.so-000-gfx1010-xnack-.hsaco` and
`TensileLibrary_Type_HH_..._gfx1010.co`; the stock pack uses plain `..._gfx1010.hsaco`. This is
**not** why the tuned pack is unused, and not a device mismatch:

* `-xnack-` is how Tensile names the code object when built for the `gfx1010:xnack-` feature target —
  exactly this card's device string (llama-bench prints `gfx1010:xnack-`).
* the loader never matches that suffix against the device: it looks for
  `TensileLibrary_lazy_<processor>.dat` with `processor` = `gcnArchName` truncated at `:`
  (`tensile_host.cpp:1195` `getLazyLoadingArch`, lookup at `:794-801`) = `gfx1010`; module names then
  come from inside the `.dat`, so both naming styles work.
* both packs are internally consistent and load correctly under both DLLs (§4.4 numerics).

So the library we use is **not** "the one matching the xnack suffix" — and that was never the
discriminator. The discriminator is tuned-vs-fallback.

---

## 3. Which library loads today (verified, not assumed)

**Result: `bin\rocblas.stock\library` — the fallback-only pack.**

1. **Timing signature.** With no `ROCBLAS_TENSILE_LIBPATH`, throughput matches the *stock* library
   explicitly and differs from the tuned one by 3.2-5.9x on every prefill shape (§4.1). fp16 TFLOPS:
   `512x2048x2048` default 3.204 / stock 3.228 / tuned 11.564; `512x8192x2048` 3.506 / 3.443 / 11.324;
   `2048^3` 2.142 / — / 12.585.
2. **Static.** Every gfx1010 `.dat` in that directory is a `*_fallback_*` library (§2.2), so there is
   nothing tuned for the loader to pick even in principle.
3. **Loader source** (`tensile_host.cpp:719-772` of the 7.1.1 tree the pack was built from; the 5.7.0
   DLL behaves the same by measurement):
   ```
   ROCBLAS_TENSILE_LIBPATH if set, else from the loaded rocblas.dll's directory:
       <dll_dir>/../../Tensile/library
       <dll_dir>/library              <-- exists: bin\rocblas.stock\library   => WINS
       <dll_dir>/../rocblas/library   <-- would have found bin\rocblas\library
       <dll_dir>/../Tensile/library
       <dll_dir>/rocblas/library
   ```
   For the DLL that loads, `<dll_dir>` is `...\bin\rocblas.stock`, so candidate 2 shadows the tuned
   pack at candidate 3. For the *other* DLL (`...\bin\rocblas.dll`), candidates 1-3 do not exist and
   candidate 5 (`<dll_dir>/rocblas/library`) resolves to `bin\rocblas\library` — which is exactly why
   the 5.1.1 DLL finds the tuned pack by default and the 5.7.0 DLL never does.
4. **Scratch-DLL experiment** (measured, `libs/`):
   * scratch copy of the 5.7.0 DLL in `libs\app\`, with **both** `libs\app\library` (stock copy) and
     `libs\rocblas\library` (tuned copy) present -> **3.217 TFLOPS** = stock signature
     (`<dll_dir>\library` wins).
   * rename `libs\app\library` away, leaving only the tuned copy at the `<dll_dir>\..\rocblas\library`
     candidate -> **11.622 TFLOPS** = tuned signature (the next candidate is reached).
   * restored afterwards; the SDK never entered into it.

Consequence: today's GEMMs are the fallback `MT64x64x8` / `MT64x32x8` / `MT128x64x12` micro-tiles
selected through the `(1,5504,5504)` / `(129,129,65)` nearest-neighbour holes — the same mechanism
`bench/tensile_hunt/FINDINGS.md` diagnosed for the attention shape.

---

## 4. GEMM throughput (plain rocBLAS, no ggml)

Method: `t_gemm.py` (ctypes -> rocBLAS, no build step). ggml's convention: `A` = weights `[K][M]` with
`K` contiguous, `transA=T`, `transB=N`, `ldc=M` — the `l_Alik_Bljk` family that
`ggml_cuda_mul_mat_cublas_impl` calls. `hipEvent` timing, best of 4 samples x 3 launches, 2 warmup
launches, fresh process per configuration, **all runs back-to-back with the packs warm** (see §6 for
why that qualifier matters).

- H = fp16 in/out, fp16 accumulate (today's default compute type)
- HPA = fp16 in/out, fp32 accumulate
- S = fp32 in/out (what `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32` selects)
- "tuned DLL" = `bin\rocblas.dll` (5.1.1) with its own default library

### 4.1 Prefill shapes (TFLOPS)

| shape `M x N x K` | H: **today** | H: tuned lib | H: tuned DLL | HPA: today | HPA: tuned | S: today | S: tuned |
|---|---|---|---|---|---|---|---|
| 512 x 2048 x 2048 | 3.204 | **11.564** | 11.896 | 2.744 | 5.930 | 4.048 | 5.775 |
| 512 x 8192 x 2048 | 3.506 | **11.324** | 11.466 | 2.630 | 6.742 | 4.222 | 3.606 |
| 512 x 16384 x 2048 | 3.478 | **10.754** | 10.735 | 2.644 | 7.351 | 4.036 | 6.539 |
| 512 x 2048 x 16384 | 2.517 | **8.573** | 9.011 | 2.575 | 2.343 | 3.321 | 5.614 |
| 2048 x 2048 x 2048 | 2.142 | **12.585** | 12.356 | 2.333 | 6.784 | 3.211 | 7.040 |

### 4.2 Batched / decode shapes

| shape | H: today | H: tuned lib | S: today | S: tuned |
|---|---|---|---|---|
| `512x512x256`, batch 8, broadcast A (attention Q·Kᵀ) | 0.171 (6.29 ms/call) | **3.879** (0.276 ms/call) — 22x | 0.075 | 0.460 |
| `M=1..8, N=2048, K=2048` (decode) | 0.029 / 0.058 / 0.120 / 0.225 | 0.036 / 0.074 / 0.145 / 0.313 | 0.025 / 0.051 / 0.100 / 0.201 | 0.037 / 0.072 / 0.146 / 0.303 |

Decode shapes are memory-bound in every configuration (0.21-0.34 ms regardless); the library moves
them <40%, and llama.cpp does not route them through cublas anyway.

Caveat on the batched row: measured **alone in a fresh process** the tuned library gives 3.879 / 3.897
TFLOPS (0.276 ms) on two consecutive runs, but measured as the 9th shape of a multi-shape process it
gives 0.355 TFLOPS (3.02 ms) — a state dependence of the same kind as §6a and unexplained. The
fallback library is slow either way (0.171). The batched path is not on llama.cpp's cublas route
(with `-fa` on, attention never reaches rocBLAS), so this is flagged, not resolved.

### 4.3 Reading of the table

* fp16 — the route that matters: tuned is **3.6x** at `N=2048`, **3.2x** at `N=8192`, **3.1x** at
  `N=16384`, **3.4x** at `K=16384`, **5.9x** at `2048^3`.
* fp32 — the previous workaround: tuned is +43% at `N=2048`, **-15% at N=8192** (the tuned `SS`
  table's nearest key there is `(35,8457,2048)`, landing on a 64x64 tile), +62% at `N=16384`.
  The tuned pack is **not** uniformly better per shape — do not read this as "tuned = always faster".
* fp16 + fp32 accumulate: +116% / +156% / +178% at N=2048/8192/16384, but **-9% at K=16384**.
* the batched attention-shaped call improves 22x: the same fallback-micro-tile story as
  `bench/tensile_hunt/FINDINGS.md`, now measured.

### 4.4 Accuracy (nothing is being faked)

`t_num.py`: `A=B=1` must give exactly `K`; a random case is compared against a float64 CPU reference.

| configuration | ones `512x2048x2048` | ones `512x8192x2048` | random `128x256x256`, max abs / rel |
|---|---|---|---|
| today (fallback), fp16 acc | 2048.0000 | 2048.0000 | 0.110 / 5.06e-3 |
| today, fp32 | 2048.0000 | 2048.0000 | 1.0e-5 / 5.8e-7 |
| tuned lib + 5.7.0 DLL, fp16 acc | 2048.0000 | 2048.0000 | 0.092 / 4.23e-3 |
| tuned lib + 5.1.1 DLL, fp16 acc | 2048.0000 | 2048.0000 | 0.092 / 4.23e-3 |

`test-backend-ops.exe test -o MUL_MAT` with `ROCBLAS_TENSILE_LIBPATH=<tuned>`:
**2724/2724 tests passed, Backend ROCm0 OK** (the protocol's expected count for this build).

---

## 5. End-to-end

Model `F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf`, binary `build-scratch\bin\llama-bench.exe`
(build `5a09582`), `-ngl 99 -p 512 -n 0 -r 1`, `py -3.11 bench\quiet_gate.py --rounds 2 --pairs 2
--gpu-max 85 --cpu-max 95 --wait-timeout 600` (no `--json`), paired alternating windows.

| gate | base | candidate | base tok/s | cand tok/s | ratio (95% CI) | dropped |
|---|---|---|---|---|---|---|
| 1 | today (fallback lib, f16 compute) | `ROCBLAS_TENSILE_LIBPATH=<tuned>` | 597.35 ± 1.5 | 1358.08 ± 13.7 | **2.274 ± 0.027** | 0/8 |
| 2 | `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32` (previous best) | tuned lib, f16 compute | 716.49 ± 2.2 | 1355.83 ± 8.1 | **1.892 ± 0.006** | 0/8 |

Both gates ran with `GGML_CUDA_MMQ_TYPE_OVERRIDE=Q4_K=cublas`, i.e. the forced dequant->fp16->GEMM
route the plateau is about. Independent single runs bracket the same numbers (599 / 1357, and a warm
repeat 601.8 / 1373.8 = 2.28x), so the ratio is stable across windows.

Further facts, same route:

* with the tuned library, **fp16 compute (1374) beats fp32 compute (~1000)** by ~1.36x: the
  `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32` workaround exists only to dodge the fallback kernels and should
  be dropped once the library is fixed.
* **the default route is unaffected**: without the MMQ override, `pp512` makes *zero* cublas calls
  (`GGML_CUDA_MMDEBUG=1` prints no `MMDBG` line at all), so the library cannot change the arithmetic;
  interleaved runs give base 853-876 vs candidate 862-876 tok/s (1.01x). One window read
  822 -> 425 (0.518x) — contaminated, and mechanically impossible given zero cublas calls; see §6.
* effective throughput of the winning configuration is ~6.9 TFLOPS over the whole pass
  (2 x 2.51e9 params x 512 tokens / 0.373 s) against a measured 11.5-12.6 TF fp16 GEMM peak. The
  remainder is the dequantisation pass (4.3% of the pass per the lead's instrumentation), input/output
  conversions, memory traffic and the small shapes — not a kernel-selection gap (§6).

---

## 6. Two measurement traps worth recording

**(a) A cold first process can read 2.3x low.** The very first `t_gemm.py` process in the first lock
window gave 5.001 TFLOPS for the tuned library at `512x2048x2048`; every warm repeat gives
11.2-11.6 (11.513, 11.564, 11.245-with-override, 11.622-with-scratch-DLL, 11.896-with-5.1.1-DLL).
The same class of artefact produced 0.905 vs 2.142 TFLOPS at `2048^3` and 7.281 vs 11.245 in the
`ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH` test. So:

* the apparent "5.7.0 selects a 2.3x worse kernel than 5.1.1 from the same table" that an earlier
  draft of this report carried **is not real** — warm, the two DLLs are 3% apart (11.564 vs 11.896),
  and the override CSV changes nothing (11.245 pinned vs 11.564 unpinned), i.e. the selector already
  lands on `MT128x128x16` under both DLLs;
* the pack is 55 MB on an HDD (`D:`), and a fresh process that is the first to touch it pays for
  reading code objects; the effect is large enough to poison a microbenchmark whose first shape is
  measured a few milliseconds after start. All numbers in §4 are from warm back-to-back runs, and the
  raw cold-window file (`matrix1.txt`) is kept next to the warm one (`matrix2.txt`) so the
  discrepancy is auditable. Copying the pack to `F:` would remove the effect outright.

**(b) A 0.518x reading in a contaminated window.** Gate 3 (default route, no MMQ override) once read
822 -> 425 tok/s for the candidate. It cannot be real: the call trace shows cublas is never entered on
that route. The repeat with warm cache gives 1.01x. Recorded here so nobody quotes the 0.518x.

---

## 7. Prior art verdict: `fekoester/gfx1010-tuned-rocblas`

Their README claims (RX 5700, torch 2.15 + TheRock, rocBLAS 5.8.0.8faffed0f, Linux only):

| claim | our measurement with the pack already on disk | verdict |
|---|---|---|
| fp32 7.2-7.9 TF (peak ~7.95) | **7.040-7.250 TF** at `2048^3`, 5.78 at `512x2048x2048` | **reproduced** (within 1-10% of their range) |
| fp16 with fp32 accumulation 5.3-6.6 TF | 5.93 / 6.74 / 7.35 (N=2048/8192/16384), 6.78 at `2048^3` | **reproduced**, at or above the top of their range |
| fp16 with fp16 accumulate 15-15.8 TF (peak 15.9) | **12.356-12.585 TF** at `2048^3`, 11.564 at `512x2048x2048` | **not reached** — we get 78-80% of it |
| TunableOp adds 10-12% | not applicable (no PyTorch here); the rocBLAS-side equivalent (a per-shape override CSV) gave **nothing** — the selector already picks the right kernel | not reproducible here, and not needed |

So the claim is not fantasy: two of the three numbers reproduce on our card with a library we already
have. Their 15.8 TF is only 1.27x above our best fp16 number; the plausible explanation is better
tuning of the `HH` family (navi21 tile/parameter choices retargeted, plus per-shape TunableOp
selection), not a different class of kernel.

**Do we need their artifact? No.**

* their releases are built against `rocBLAS 5.8.0.8faffed0f` and require `library/BUILT_FOR.txt` to
  match the installed rocBLAS exactly ("kernel indices and the file format change between versions").
  Our DLLs are 5.7.0 and 5.1.1; a 5.8.0 pack would not be index-compatible.
* reproducing their build needs Linux + their TheRock ROCm SDK (`scripts/build.sh`); there is no
  Windows path, and the payoff is at most ~1.27x on the `HH` family on top of what we already have.
* **license**: MIT for the scripts (`LICENSE`), and the generated kernel library is MIT-derived from
  AMD Tensile/rocBLAS (`NOTICE`, `licenses/`) — no *license* blocker to downloading it. The blocker is
  ABI/version compatibility plus a Linux-only build path. If it were ever worth chasing, the right
  move is not to fetch their `library/` but to build a tuned pack with **our** rocBLAS 5.7.0
  (needs a Windows-capable 5.7.0 source build), which is the only way to beat 12.6 TF here.

---

## 8. Verdict

* **A better Tensile kernel is available to us — it is already on the disk, and the fix is one
  variable.** The fallback library was the plateau. `ROCBLAS_TENSILE_LIBPATH=<tuned pack>` turns
  597 tok/s into 1358-1374 tok/s on the forced-cublas route (**2.274x ± 0.027**), is worth
  **1.892x ± 0.006** over the `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32` workaround, and makes that
  workaround counter-productive.
* **Scope**: only routes that actually call rocBLAS. With default settings (MMQ for Q4_K,
  flash-attn attention) `pp512` issues **zero** cublas calls, so nothing changes there.
* **Kernel selection is *not* the remaining problem.** Warm, the installed 5.7.0 DLL and the 5.1.1 DLL
  it was built for pick the same kernel and land within 3% (11.56 vs 11.90 TF); the per-shape override
  CSV changes nothing. The gap between the end-to-end 6.9 TF and the 12.6 TF GEMM peak is the
  dequantisation pass, conversions, memory traffic and small shapes.
* Nothing was installed, moved or rebuilt; the SDK is untouched (env var + scratch copies only), and
  llama-bench still runs normally afterwards (the last gates and `test-backend-ops` ran through the
  untouched `PATH`).

---

## 9. What to do with it (concrete)

```bat
:: today's 597 tok/s route (dequant + fp16 GEMM) -> 1358-1374 tok/s with one variable
set ROCBLAS_TENSILE_LIBPATH=D:\Ai_Progs\rocm-sdk\bin\rocblas\library
set GGML_CUDA_MMQ_TYPE_OVERRIDE=Q4_K=cublas
llama-bench -m gemma-2b-it.Q4_K_M.gguf -ngl 99 -p 512 -n 0 -r 1
```

Do **not** also set `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32` (costs ~1.36x once the good kernels are in
use). If a permanent fix without an environment variable is wanted: either (a) set the variable in
whatever launches llama-bench, (b) put the tuned pack *where the loaded DLL looks* —
`bin\rocblas.stock\library` — which means replacing the SDK's fallback pack (destructive, not
recommended), or (c) copy `bin\rocblas.stock\rocblas.dll` into a directory that contains the tuned
pack as its `library` subdirectory (`libs\app\` in this tree is exactly that shape; the scratch-DLL
probe in §3.4 shows it resolves to the tuned pack once the stock copy is out of the way). Also worth
doing regardless: copy the tuned pack to `F:` (SSD) — 55 MB on an HDD is what makes cold processes
slow (§6a).

---

## 10. Measurement log (lock discipline)

| block | lock | contents |
|---|---|---|
| 1 | `tensile-gfx1010`, taken 18:25:13, released 18:30:48 | 9-config GEMM matrix (cold, `matrix1.txt`), batched shape, tuned-DLL point, end-to-end gates 1 & 2 |
| — | `policy-pascal 18:30:50 12` (other agent) — waited, did static work | inventory, kernel tables, loader source, DLL string analysis |
| 2 | `tensile-gfx1010`, taken 18:43:24, released 18:52:25 | numerics, peak shapes, override test, gate 3 + interleaved repeats, `test-backend-ops` |
| 3 | `tensile-gfx1010`, taken 18:54:35, released 18:59:12 | scratch-DLL precedence probes, warm matrix (`matrix2.txt`), warm end-to-end repeat, batched-shape repeats |

All gates: paired alternating base/cand inside one window, 0 of 8 runs dropped, no `--json`.
Every quoted number is a heat/lock-consistent measurement; the two known artefacts are documented in
§6 rather than silently dropped.

## 11. Artifacts

```
bench/tensile_gfx1010/
  REPORT.md          this report
  t_gemm.py          GEMM throughput probe (ctypes -> rocBLAS): --dll/--libpath/--compute/--out/--only
  t_num.py           numeric check (ones -> K, random vs float64 CPU reference)
  t_inv.py           .dat inventory (msgpack): solutions, keys, lattices, per-family counts
  t_kernels.py       static nearest-key selection per family/library/shape
  t_lazy*.py         lazy-library predicate/placeholder walkers
  t_tags.py          which Tensile predicate names each DLL knows (both know all of them)
  t_override.py      override-CSV generator (dat index + 1, 18-field form)
  override_hh.csv    the pin used in §6a
  t_gate.py          quiet_gate report reader
  t_dll.py, t_load.py  DLL version strings + which dependency each needs before it can load
  inv_stock.txt, inv_tuned.txt   raw .dat inventories per library
  matrix1.txt        raw throughput matrix, block 1 (cold window)
  matrix2.txt        raw throughput matrix, block 3 (warm, quoted in §4)
  kernels.txt        raw static selection report
  libs/              scratch copies: app\{rocblas.dll, library}, rocblas\library  (SDK untouched)
  mmdbg_default.err, mmdbg_tuned.err   cublas-call traces for the default route (zero MMDBG lines)
```

