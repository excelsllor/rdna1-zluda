# IQ types on RDNA1: does the tuned-Tensile hipBLAS threshold extend to `iq3_xxs` / `iq3_s` / `iq4_xs` / `iq4_nl`?

Task: `rdna1_mmq_rules[]` in `ggml/src/ggml-cuda/mmq.cu` routes the K-quants and Q8_0 to
dequant + hipBLAS above batch 128 **when `ROCBLAS_TENSILE_LIBPATH` points at a tuned Tensile
pack**, and keeps MMQ below that / without the variable. The IQ types are not in the table at
all, so they always take MMQ. Qwen4-35B-A3B (the model we actually run) is mostly `iq3_xxs`,
`iq3_s` and `iq4_xs`, so this task measures whether those types should get the same threshold,
and where their crossover is — in both library worlds.

Agent `iq-policy`, 2026-12-05. Card RX 5700 XT (`gfx1010:xnack-`, 40 CU). Production binary
`D:\Ai_Progs\llama.cpp\build-scratch\bin` **rebuilt once** in this session (see §7 for why and
what it means for numbers measured before/after).

---

## 1. TL;DR

1. **Yes — all four measured IQ types should go to hipBLAS above batch 128 with the tuned pack**,
   and the crossover is the same place as the K-quants: `pp128` is still an MMQ win (0.82–0.87),
   `pp192` is already a hipBLAS win (1.22–1.31), and at `pp512`/`pp2048` hipBLAS is
   **1.73–1.82x** faster. Ratios below, all paired, 0/8 runs dropped in every series.
2. The win is again **conditional on the tuned Tensile library**: with the fallback pack (no
   `ROCBLAS_TENSILE_LIBPATH`) hipBLAS is slower at every batch for every IQ type, so the same
   runtime `getenv` gate is the correct encoding — MMQ-always without the variable.
3. `rdna1_mmq_rules[]` **was changed**: `iq3_xxs`, `iq3_s`, `iq4_xs`, `iq4_nl` get the K-quant
   dense threshold (`rdna1_iq_dense_max_batch()`, 128 with the env var, `INT64_MAX` without) and
   keep `moe = 1` (MMQ) for `MUL_MAT_ID`, exactly like the existing rows. No existing function
   was modified and the production binary was rebuilt.
4. Four pure-quantised gemma-2b models were built (`IQ3_XXS` 3.0625 bpw, `IQ3_S` 3.4384,
   `IQ4_XS` 4.2508, `IQ4_NL` 4.5008). `IQ2_XS` could **not** be built and is reported as dropped,
   with the reason (§3.2), not faked.
5. Caveat that matters for Qwen4: the dense threshold only touches dense `MUL_MAT` tensors. The
   expert tensors of Qwen4 (`MUL_MAT_ID`) stay on MMQ, as the table already specifies for every
   type (`moe = 1`), because MMQ wins there by 4–6x. So this change speeds up the attention and
   shared-expert projections, **not** the MoE FFNs that dominate Qwen4's prefill (§8).

---

## 2. Environment and method

| item | value |
|---|---|
| binary | `D:\Ai_Progs\llama.cpp\build-scratch\bin` (`llama-bench.exe`, `test-backend-ops.exe`) |
| build config | `CMakeCache.txt`: `GGML_HIP_MMQ_RDNA1_CFG:STRING=pascal_older`, `GGML_HIP_MMQ_MFMA:BOOL=ON`, `GGML_HIP_GRAPHS:BOOL=ON` |
| settings | `llama-bench.exe -m <model> -ngl 99 -fa 0 -p <sizes> -n 0 -r 1`; base `GGML_CUDA_MMQ_TYPE_OVERRIDE="<type>=mmq"`, cand `"<type>=cublas"`, nothing else differs |
| main sweep | `-p 96,128,192,256,384,512,2048` (one process per run, all sizes in one table) — gives the whole crossover curve plus the three requested points |
| fallback sweep | `-p 128,512,2048` |
| harness | `py -3.11 bench\quiet_gate.py --rounds 2 --pairs 2 --gpu-max 85 --cpu-max 95 --wait-timeout 300 --max-attempts 2` (**no `--json`**), one JSON report per series in this directory |
| ratio | hipBLAS / MMQ, median of 4 paired runs, bootstrap 95 % CI, `> 1` = dequant + hipBLAS faster |
| tuned library | `ROCBLAS_TENSILE_LIBPATH=F:\rocm\tensile-tuned` (SSD copy of `D:\Ai_Progs\rocm-sdk\bin\rocblas\library`, 17 per-type gfx1010 `.dat`) |
| fallback library | `ROCBLAS_TENSILE_LIBPATH` unset -> the DLL resolves `bin\rocblas.stock\library`, where every gfx1010 `.dat` is `*_fallback_*` |
| models | `F:\models_llm\tmp_iq\gemma-2b-pure-<TYPE>.gguf` (byte-identical copies of the `D:\models_llm\tmp_iq` originals; `F:` is the SSD) |
| lock | owner `iq-policy`, leases in §9 |

The override parser was verified to accept these names: it matches `ggml_type_name(type)` in a
comma-separated, case-insensitive list (`mmq.cu:434`), and `ggml.c` names the types
`"iq3_xxs"`, `"iq3_s"`, `"iq4_xs"`, `"iq4_nl"`. A direct control confirms the route really
changes — `iq3_xxs`, `pp128`, same window, same binary:

| forced route | pp128 tok/s |
|---|---:|
| `GGML_CUDA_MMQ_TYPE_OVERRIDE=iq3_xxs=mmq` | 860.16 |
| `GGML_CUDA_MMQ_TYPE_OVERRIDE=iq3_xxs=cublas` | 482.80 |

(a 1.78x difference; a no-op override would give a ratio of 1.00).

---

## 3. Models

### 3.1 Built

Source `F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf` (4.7532 bpw),
`llama-quantize --allow-requantize --pure <src> <dst> <type>`, options before positionals.
`--pure` bypasses the per-tensor type mixture so every quantisable tensor gets the target type;
it is the right tool for a per-type dispatch measurement.

| type | file | size | bpw | quantize wall | file (D:) |
|---|---|---:|---:|---:|---|
| `IQ3_XXS` | `gemma-2b-pure-IQ3_XXS.gguf` | 915.21 MiB | 3.0625 | 164 s (with imatrix) | yes |
| `IQ3_S` | `gemma-2b-pure-IQ3_S.gguf` | 1027.24 MiB | 3.4384 | 78 s | yes |
| `IQ4_XS` | `gemma-2b-pure-IQ4_XS.gguf` | 1269.98 MiB | 4.2508 | 50 s | yes |
| `IQ4_NL` | `gemma-2b-pure-IQ4_NL.gguf` | 1344.66 MiB | 4.5008 | 49 s | yes |

`IQ3_XXS` needs an importance matrix (`tensor_requires_imatrix()` in
`src/llama-quant.cpp:3130` lists IQ3_XXS / IQ2_XXS / IQ2_XS / IQ2_S). An imatrix was cheap enough
to make properly rather than drop the type:

```
llama-imatrix -m gemma-2b-it.Q4_K_M.gguf -f bench\dequant_fast\ppl_corpus.txt \
              -o gemma-2b.imatrix.gguf --chunks 24 --no-ppl -ngl 99 -c 512 -b 512 -fa off
# 126 entries, 24 chunks, 0.58 min wall
llama-quantize --allow-requantize --pure --imatrix gemma-2b.imatrix.gguf <src> <dst> IQ3_XXS
```

Note: `--pure` + imatrix leaves `token_embd.weight` at `q4_K` (the imatrix has no entry for it —
it is not a matmul input), so the IQ3_XXS file is 915 MiB of which ~282 MiB is the q4_K token
embedding. Every tensor in the transformer blocks is `iq3_xxs`, which is what the routing
decision is about; the log-odds projection is a separate (q4_K) matmul and is identical on both
sides of every comparison.

### 3.2 Dropped: `IQ2_XS`

`IQ2_XS` also requires an imatrix, and with `--pure` it is applied to `token_embd.weight` too.
The imatrix made above has no value for that tensor, so `llama-quantize` aborts:

```
llama_model_quantize_impl: did not find imatrix data for token_embd.weight
ggml/src/ggml.c:8163: GGML_ASSERT(imatrix != NULL) failed
```

This is fixable (re-run `llama-imatrix --process-output`, or quantise without `--pure` and
filter), but `iq2_xs` is not in Qwen4 and was explicitly optional, so it was **dropped** rather
than faked. `IQ4_NL` and `IQ4_XS` need no imatrix; `IQ3_S` does not either.

---

## 4. Tuned Tensile library — the routing measurement

`ROCBLAS_TENSILE_LIBPATH=F:\rocm\tensile-tuned`, 0/8 runs dropped in every series. `ratio` =
hipBLAS / MMQ; **bold** where hipBLAS wins.

| type | pp96 | pp128 | pp192 | pp256 | pp384 | pp512 | pp2048 |
|---|---:|---:|---:|---:|---:|---:|---:|
| IQ3_XXS | 0.717 | 0.837 | **1.254** | **1.457** | **1.495** | **1.729** | **1.772** |
| IQ3_S | 0.702 | 0.861 | **1.272** | **1.511** | **1.511** | **1.770** | **1.792** |
| IQ4_XS | 0.691 | 0.823 | **1.218** | **1.464** | **1.482** | **1.755** | **1.747** |
| IQ4_NL | 0.713 | 0.866 | **1.309** | **1.571** | **1.577** | **1.792** | **1.821** |

Absolute tok/s and the 95 % CIs for the three requested batch sizes (full table in §4.1):

| type | pp | MMQ tok/s | hipBLAS tok/s | ratio | 95 % CI |
|---|---|---:|---:|---:|---|
| IQ3_XXS | 128 | 871.49 | 729.42 | 0.837 | 0.7855..0.8587 |
| IQ3_XXS | 512 | 1080.06 | 1867.21 | 1.729 | 1.7027..1.7646 |
| IQ3_XXS | 2048 | 1069.84 | 1896.12 | 1.772 | 1.7658..1.7830 |
| IQ3_S | 128 | 870.27 | 748.95 | 0.861 | 0.7496..0.8781 |
| IQ3_S | 512 | 1062.29 | 1880.28 | 1.770 | 1.7597..1.7804 |
| IQ3_S | 2048 | 1058.25 | 1895.97 | 1.792 | 1.7879..1.7948 |
| IQ4_XS | 128 | 875.54 | 720.18 | 0.823 | 0.8040..0.8557 |
| IQ4_XS | 512 | 1076.34 | 1889.08 | 1.755 | 1.7443..1.7869 |
| IQ4_XS | 2048 | 1075.77 | 1879.80 | 1.747 | 1.7428..1.7485 |
| IQ4_NL | 128 | 882.27 | 764.43 | 0.866 | 0.8383..0.8852 |
| IQ4_NL | 512 | 1102.52 | 1975.31 | 1.792 | 1.7652..1.8388 |
| IQ4_NL | 2048 | 1082.99 | 1971.98 | 1.821 | 1.8133..1.8271 |

Reading it:

* The crossover is **between batch 128 and 192 for every IQ type**, i.e. the same place as
  Q3_K/Q4_K/Q5_K/Q8_0 (0.84–0.96 → 1.33–1.50) and numerically very close to them.
* The hipBLAS side is flat (1.87–1.98 k tok/s at pp512/2048 for all four types): dequantisation
  is not the bottleneck at these batches, the GEMM is.
* MMQ is also flat at 1.02–1.10 k tok/s, so the ratio is essentially the GEMM speedup. hipBLAS
  costs 0.82–0.87x at pp128 — the price of the wide-but-short GEMM — which is why the threshold
  cannot simply be "always hipBLAS".
* `128` is the largest measured MMQ-winning batch for all four, so `128` is what the table
  encodes (same choice, same justification as Q3_K/Q5_K: at pp128 the two routes are within
  15–22 % of each other, and routing pp129–191 to hipBLAS is worth +22–31 %).

### 4.1 Full tuned table

| type | pp | MMQ tok/s | hipBLAS tok/s | ratio | 95 % CI |
|---|---|---:|---:|---:|---|
| IQ3_XXS | 96 | 772.54 | 554.11 | 0.7173 | 0.6842..0.7832 |
| IQ3_XXS | 128 | 871.49 | 729.42 | 0.8370 | 0.7855..0.8587 |
| IQ3_XXS | 192 | 985.53 | 1235.71 | 1.2539 | 1.2303..1.3201 |
| IQ3_XXS | 256 | 1030.15 | 1500.97 | 1.4570 | 1.4218..1.4931 |
| IQ3_XXS | 384 | 1042.12 | 1557.93 | 1.4950 | 1.4849..1.5240 |
| IQ3_XXS | 512 | 1080.06 | 1867.21 | 1.7288 | 1.7027..1.7646 |
| IQ3_XXS | 2048 | 1069.84 | 1896.12 | 1.7723 | 1.7659..1.7830 |
| IQ3_S | 96 | 768.39 | 539.31 | 0.7019 | 0.6899..0.7251 |
| IQ3_S | 128 | 870.28 | 748.95 | 0.8606 | 0.7496..0.8781 |
| IQ3_S | 192 | 973.54 | 1237.94 | 1.2716 | 1.2380..1.2775 |
| IQ3_S | 256 | 1000.69 | 1512.33 | 1.5113 | 1.4726..1.5263 |
| IQ3_S | 384 | 1035.64 | 1564.72 | 1.5109 | 1.4872..1.5294 |
| IQ3_S | 512 | 1062.29 | 1880.28 | 1.7700 | 1.7597..1.7804 |
| IQ3_S | 2048 | 1058.25 | 1895.97 | 1.7916 | 1.7879..1.7948 |
| IQ4_XS | 96 | 792.76 | 547.51 | 0.6906 | 0.6536..0.7169 |
| IQ4_XS | 128 | 875.55 | 720.19 | 0.8226 | 0.8040..0.8557 |
| IQ4_XS | 192 | 1017.72 | 1239.76 | 1.2182 | 1.1932..1.2356 |
| IQ4_XS | 256 | 1018.92 | 1491.69 | 1.4640 | 1.4446..1.4779 |
| IQ4_XS | 384 | 1049.48 | 1555.08 | 1.4818 | 1.4758..1.5085 |
| IQ4_XS | 512 | 1076.34 | 1889.08 | 1.7551 | 1.7443..1.7869 |
| IQ4_XS | 2048 | 1075.77 | 1879.80 | 1.7474 | 1.7428..1.7485 |
| IQ4_NL | 96 | 783.31 | 558.45 | 0.7129 | 0.6711..0.7509 |
| IQ4_NL | 128 | 882.27 | 764.43 | 0.8664 | 0.8383..0.8852 |
| IQ4_NL | 192 | 1017.46 | 1331.91 | 1.3091 | 1.2853..1.3368 |
| IQ4_NL | 256 | 1037.81 | 1630.84 | 1.5714 | 1.5550..1.6270 |
| IQ4_NL | 384 | 1059.09 | 1670.31 | 1.5771 | 1.5464..1.6141 |
| IQ4_NL | 512 | 1102.52 | 1975.31 | 1.7916 | 1.7652..1.8388 |
| IQ4_NL | 2048 | 1082.99 | 1971.98 | 1.8209 | 1.8133..1.8271 |

### 4.2 Window conditions

All series: 2 rounds x 2 pairs accepted, `--gpu-max 85 --cpu-max 95`, no `--json`. During the
accepted runs the foreign-GPU mean was 5.8–11.2 % (median over runs) and CPU 25–29 % in the tuned
world, 11.5–12.1 % / 17–20 % in the fallback world — the box is shared: the animated
wallpaper/DWM floor is ~6 % GPU, and a compiler-free CPU idle on this machine reads ~17–29 %
depending on what else is running. Thresholds are the protocol's (`--gpu-max 85 --cpu-max 95`),
not relaxed.

---

## 5. Fallback library — the other world the routing must be correct in

`ROCBLAS_TENSILE_LIBPATH` unset, i.e. the DLL resolves `bin\rocblas.stock\library` and every
gfx1010 `.dat` there is a `*_fallback_*` kernel. 0/8 runs dropped in every series.

| type | pp | MMQ tok/s | hipBLAS tok/s | ratio | 95 % CI |
|---|---|---:|---:|---:|---|
| IQ3_XXS | 128 | 849.65 | 602.87 | 0.710 | 0.6795..0.7263 |
| IQ3_XXS | 512 | 1084.08 | 631.69 | 0.583 | 0.5776..0.5837 |
| IQ3_XXS | 2048 | 1054.57 | 618.67 | 0.587 | 0.5840..0.5885 |
| IQ3_S | 128 | 867.62 | 601.69 | 0.694 | 0.6650..0.7124 |
| IQ3_S | 512 | 1074.79 | 629.51 | 0.586 | 0.5790..0.5887 |
| IQ3_S | 2048 | 1043.11 | 617.78 | 0.592 | 0.5896..0.5929 |
| IQ4_XS | 128 | 855.47 | 591.66 | 0.692 | 0.6878..0.7130 |
| IQ4_XS | 512 | 1089.48 | 622.84 | 0.572 | 0.5683..0.5729 |
| IQ4_XS | 2048 | 1059.86 | 609.66 | 0.575 | 0.5730..0.5767 |
| IQ4_NL | 128 | 867.48 | 627.42 | 0.723 | 0.6913..0.7413 |
| IQ4_NL | 512 | 1102.36 | 633.87 | 0.575 | 0.5722..0.5778 |
| IQ4_NL | 2048 | 1068.02 | 626.66 | 0.587 | 0.5861..0.5890 |

**hipBLAS loses at every batch in this world** (0.57–0.72), the same qualitative result as the
K-quants (0.57–0.81) and for the same reason: the fallback pack tops out at ~630 tok/s on these
shapes while MMQ does 0.85–1.10 k. This is why the threshold is gated on
`ROCBLAS_TENSILE_LIBPATH` rather than compiled in — with the fallback pack, `MMQ always` is the
correct routing and the new rows produce exactly that (`INT64_MAX`).

The MMQ side is the same here as in §4 to within 1–2 % (iq3_xxs pp512 1084.1 vs 1080.1,
iq4_xs 1089.5 vs 1076.3, iq4_nl 1102.4 vs 1102.5), i.e. the MMQ route does not care which Tensile
pack is present; only the hipBLAS side moves, by 3.0–3.1x. That is the same signature the K-quant
measurement reported.

---

## 6. Decision and the edit

All four types win on hipBLAS above batch 128 with the tuned pack (1.73–1.82x at pp512/pp2048),
and none of them wins at pp128. That is the same shape as the K-quant rows that already ship, so
they are encoded the same way: **`MMQ up to batch 128, hipBLAS above`, gated at runtime on
`rdna1_tuned_tensile_lib()`.**

`ggml/src/ggml-cuda/mmq.cu`, inside the `rdna1_mmq_rules` region only:

1. `rdna1_iq_dense_max_batch()` added next to `rdna1_kquant_dense_max_batch()`, same shape
   (`128` when `ROCBLAS_TENSILE_LIBPATH` is set, `INT64_MAX` otherwise, `INT64_MAX` for the other
   `GGML_HIP_MMQ_RDNA1_CFG` families because only `pascal_older` was measured), with the measured
   ratio table in the comment;
2. four rows in `rdna1_mmq_rules[]` (`moe = 1`, i.e. MoE keeps MMQ);
3. the four case labels added to the existing `switch (type)` in `ggml_cuda_should_use_mmq()` so
   they reach the new function — the loop and its structure are unchanged.

The diff is +4 table rows, +1 function, +4 case labels, +comment. Nothing else in the file was
touched by this task (`git diff` on the file also shows the *pre-existing* uncommitted work of the
earlier agents — the `GGML_CUDA_MMQ_TYPE_OVERRIDE` knob, the `GGML_CUDA_MMQ_J` knob and the
K-quant rows — which was already in the 20:01 production binary).

```cpp
// IQ-type dense threshold.  Measured on the same card and harness as the K-quants, pure-quantised
// gemma-2b (ratio = hipBLAS / MMQ, 4 paired runs, 0/8 dropped), tuned Tensile library:
//   type      pp96   pp128   pp192   pp512   pp2048
//   iq3_xxs   0.717  0.837   1.254   1.729   1.772
//   iq3_s     0.702  0.861   1.272   1.770   1.792
//   iq4_xs    0.691  0.823   1.218   1.755   1.747
//   iq4_nl    0.713  0.866   1.309   1.792   1.821
// The crossover is between batch 128 and 192 for all four (128 is the largest measured MMQ-winning
// batch), so they share the K-quant threshold.  Like the K-quants this is a property of the Tensile
// kernel set, not of the card: without ROCBLAS_TENSILE_LIBPATH the pre-existing MMQ-always routing
// is kept (bench/iq_policy/REPORT.md has the fallback-library column).
#if defined(GGML_HIP_MMQ_RDNA1_CFG_PASCAL_OLDER)
static int64_t rdna1_iq_dense_max_batch(void) {
    return rdna1_tuned_tensile_lib() ? 128 : INT64_MAX;
}
#else
static int64_t rdna1_iq_dense_max_batch(void) {
    return INT64_MAX;
}
#endif

static rdna1_mmq_rule rdna1_mmq_rules[] = {
    ... existing K-quant / Q8_0 rows ...
    // IQ types: dense_max_batch is unused (rdna1_iq_dense_max_batch() decides), moe = 1 keeps the
    // pre-existing MMQ routing for MUL_MAT_ID, which the 2026-12-05 morning sweep covers for
    // iq4_xs explicitly (MMQ 6.2x at 256 experts) and which must not fall into the dense rule.
    { GGML_TYPE_IQ3_XXS, INT64_MAX, 1 },
    { GGML_TYPE_IQ3_S,   INT64_MAX, 1 },
    { GGML_TYPE_IQ4_XS,  INT64_MAX, 1 },
    { GGML_TYPE_IQ4_NL,  INT64_MAX, 1 },
};
```

and in the dispatch loop, the existing `switch (type)` gains:

```cpp
                case GGML_TYPE_IQ3_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                case GGML_TYPE_IQ4_NL:
                    return ne11 <= rdna1_iq_dense_max_batch();
```

The comment table above the struct (`//   type   pp128  pp192 ...`) also gained the four IQ rows,
so the table and the data live in one place.

Because `mmq.cu` changed, the production tree was **rebuilt** (`build-env.cmd ninja ... ggml-hip
llama-bench test-backend-ops`, §10). The exact build steps: a CMake regeneration invalidated all
160 `ggml-hip` objects, so the rebuild was a full one; it failed once at the link because a
foreign `test-backend-ops` (PID 24512, another agent's gate) still had `bin\ggml-hip.dll` mapped,
and succeeded after that process exited. No source file in the `llama.cpp` tree other than
`mmq.cu` was edited by this task.

Build caveat other agents should know: `CMakeCache.txt` was untouched (`pascal_older`, MFMA on,
timestamps 18:03), and the only sources newer than the previous 20:01 build were `mmq.cu` and
`ggml-cuda-fa-quants.h` (the latter already compiled into that build) — yet ninja decided to
regenerate and recompile everything. The cause was not identified. The *result* is certified by
the gates in §7 (2724/2724 in both library worlds, 110/110), but the pre-20:01 numbers in other
agents' reports were produced by a binary built in a separate invocation, so if a number has to
be compared across that boundary, re-measure it rather than assume the binary is bit-identical.


---

## 7. Gates

All on the **rebuilt** `build-scratch` binary (`ggml-hip.dll` 21:06:11, `llama-bench.exe` 21:06:30,
`test-backend-ops.exe` 21:06:18), inside lease 5.

| gate | library world | result |
|---|---|---|
| `test-backend-ops.exe test -o MUL_MAT` | tuned (`ROCBLAS_TENSILE_LIBPATH=F:\rocm\tensile-tuned`) | **2724/2724 tests passed**, `Backend ROCm0: OK`, 2/2 backends passed |
| `test-backend-ops.exe test -o MUL_MAT` | fallback (`ROCBLAS_TENSILE_LIBPATH` unset) | **2724/2724 tests passed**, `Backend ROCm0: OK`, 2/2 backends passed |
| `py -3.11 bench\q4kt_accept\run_accept.py` | n/a (CPU) | **110/110 PASS, 0 FAIL** (12.72 s), `VERDICT: PASS`, exit 0 |

`test-backend-ops -o MUL_MAT` covers the routing this change enables: its quantised `MUL_MAT`
cases include the IQ types at batch sizes on both sides of 128, so a wrong threshold or a broken
dequant->hipBLAS path for `iq3_xxs/iq3_s/iq4_xs/iq4_nl` would show up as a failure, not only as
a slow number. The full `test-backend-ops` still dies on `CONV_2D` (`hipErrorInvalidKernelFile`,
pre-existing, documented in the protocol), so only `-o MUL_MAT` was used, as prescribed.

No `run_accept` or `test-backend-ops` failure was observed in either library world.

### 7.1 The shipped table does the routing by itself (no override)

Last check: with the rebuilt binary, `ROCBLAS_TENSILE_LIBPATH` set, and **no** override anywhere in
the candidate environment, the same `iq3_xxs` model routes itself: `pp128` stays on MMQ, `pp512`
and `pp2048` go to hipBLAS.

| pp | base (`iq3_xxs=mmq` forced) tok/s | cand (**shipped table, no override**) tok/s | ratio | 95 % CI |
|---|---:|---:|---:|---|
| 128 | 776.25 | 785.13 | 1.011 | 0.8810..1.0252 |
| 512 | 1028.39 | 1763.81 | 1.715 | 0.8214..2.1260 |
| 2048 | 913.83 | 1777.72 | 1.945 | 1.7733..2.4638 |

Read it as a **routing** proof, not as a throughput measurement: the candidate lands on the
hipBLAS numbers of §4 (1.76–1.78 k tok/s vs 1.08 k for forced MMQ), and at pp128 both sides are
MMQ (785 vs 776, ratio 1.01) exactly as the threshold prescribes. That window was noisy (foreign
GPU peaked at 45.9 %, CPU at 100 % — another agent's build), which is why the CIs are wide
(0/8 runs were dropped because the *median* stayed under threshold); the quotable ratios are the
ones in §4, measured in clean windows.



---

## 8. What this does and does not do for Qwen4

The change is about **dense** `MUL_MAT` tensors. In Qwen4-35B-A3B the IQ types appear both in
dense tensors (attention projections, shared expert, embeddings) and in the expert tensors that
go through `MUL_MAT_ID`; the second group keeps MMQ (`moe = 1` in the table, unchanged, and the
existing comment already records MMQ winning there by 4.3x for `q2_K` up to 6.2x for `iq4_xs` at
256 experts / top-8 / 2048x2048 / 512 tokens). So:

* **Every dense IQ matmul above batch 128 gets 1.7–1.8x faster** with the tuned pack — this is
  what the measurement above shows, per type.
* **The MoE FFNs do not change**, and they carry the bulk of Qwen4's weights and most of its
  prefill work. An end-to-end prefill gain on Qwen4 is therefore bounded by the dense share of
  its FLOPs and must be measured end-to-end (`llama-bench -m <Qwen4> -p 512`), which this task
  did **not** do — the numbers here are op-level, on gemma-2b.
* The guard that makes this safe is exactly the one the K-quants use: nothing changes when
  `ROCBLAS_TENSILE_LIBPATH` is unset, and MoE routing is untouched.

---

## 9. Lock ledger

Every measurement quoted above ran under the GPU lock (`D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock`),
one lease per block, never renewing a lease:

| # | lease | lock line | hold | series |
|---|---|---|---:|---|
| 1 | imatrix | `iq-policy 20:31:22 12` | 0.30 min | `llama-imatrix`, 24 chunks |
| 2 | control (MMDEBUG) | `iq-policy 20:31:42 12` | 0.18 min | 2 runs — **crashed**, see below |
| 3 | control (graphs off) | `iq-policy 20:40:41 12` | 0.14 min | iq3_xxs pp128, mmq vs cublas |
| 4 | tuned types | `iq-policy 20:40:51 12` | 5.30 min | IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, 7 prompts each |
| 5 | gates | `iq-policy 21:12:37 12` | 2.59 min | `test-backend-ops -o MUL_MAT` x2 worlds + `run_accept.py` |
| 6 | fallback types | `iq-policy 21:15:15 12` | 5.58 min | IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, pp128/512/2048 |
| 7 | shipped proof | `iq-policy 21:35:56 12` | 1.31 min | iq3_xxs pp128/512/2048, no override on the candidate side |

Waits (never overwritten): `qwen4-vram 20:18:42 12` (~10 min, before the first lease),
`tensile-regress 20:23:07 12`, `qwen4-vram 20:30:19 12`, `tensile-regress 20:32:06 12` (~8 min,
during which the imatrix/control gates queued), `qwen4-zluda 20:46:22 12`, `qwen4-vram
20:48:47 12`, `tensile-regress 21:06:15 12`, `qwen4-longctx 21:20:59 12`, `qwen4-mtp 21:22:07 12`,
`qwen4-vram 21:23:40 12` (12 min, the longest wait), `qwen4-probe 21:35:45 12` (10 s). No foreign
lock was ever removed or overwritten; the lock was taken only when the file was absent.

One honest failure: the first control run (lease 2) had `GGML_CUDA_MMDEBUG=1` with CUDA graphs
enabled, which aborts inside graph capture (`ROCm error: operation not permitted when stream is
capturing`). It was re-run in lease 3 with `GGML_CUDA_DISABLE_GRAPHS=1`, which is the run quoted
in §2. No measurement used the crashed window.

---

## 10. Reproduction

```powershell
# 1. models (D: per the task, F: is the SSD the benchmarks read from)
llama-quantize.exe --allow-requantize --pure F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf `
    D:\models_llm\tmp_iq\gemma-2b-pure-IQ3_S.gguf IQ3_S
# IQ3_XXS additionally needs --imatrix (see §3.1); IQ4_XS / IQ4_NL need nothing

# 2. one tuned-world series, exactly as run
py -3.11 bench\quiet_gate.py --rounds 2 --pairs 2 --gpu-max 85 --cpu-max 95 --wait-timeout 300 `
  --max-attempts 2 --progress off --report rep_tuned_IQ3_XXS.json `
  --base-env "GGML_CUDA_MMQ_TYPE_OVERRIDE=iq3_xxs=mmq" `
  --cand-env "GGML_CUDA_MMQ_TYPE_OVERRIDE=iq3_xxs=cublas" `
  -- D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-bench.exe `
     -m F:\models_llm\tmp_iq\gemma-2b-pure-IQ3_XXS.gguf -ngl 99 -fa 0 `
     -p 96,128,192,256,384,512,2048 -n 0 -r 1
# with ROCBLAS_TENSILE_LIBPATH=F:\rocm\tensile-tuned for the tuned world, unset for the fallback one

# 3. the driver used here (one lease per block, watchdog, quiet pre-check, no lease renewal)
D:\Ai_Progs\Zluda\bench\iq_policy\measure.ps1 -Tag tuned -Types IQ3_XXS,IQ3_S,IQ4_XS,IQ4_NL
D:\Ai_Progs\Zluda\bench\iq_policy\measure.ps1 -Tag fallback -FallbackLib -Prompts 128,512,2048 -Types IQ3_XXS,IQ3_S,IQ4_XS,IQ4_NL
D:\Ai_Progs\Zluda\bench\iq_policy\measure.ps1 -GatesOnly
D:\Ai_Progs\Zluda\bench\iq_policy\measure.ps1 -Tag shipped -Prompts 128,512,2048 -CandOverride "" -Types IQ3_XXS

# 4. tables
py -3.11 bench\iq_policy\summarize.py tuned fallback shipped
```

Rebuild (only because `mmq.cu` changed; the production tree, announced):

```
D:\Ai_Progs\Zluda\build-env.cmd ninja -C D:\Ai_Progs\llama.cpp\build-scratch ggml-hip llama-bench test-backend-ops
```

---

## 11. Artifacts

```
bench/iq_policy/
  REPORT.md            this report
  measure.ps1          lease runner (quiet pre-check, lock acquire/release, 9-min per-gate watchdog)
  summarize.py         quiet_gate JSON -> markdown table
  rep_tuned_IQ*.json   tuned-world series (primary)
  rep_fallback_*.json  fallback-library series
  rep_shipped_*.json   shipped-table proof (no override on the candidate side)
  run/windows.log      every lease, every gate, every dropped run
  run/tbo_mulmat_*.out test-backend-ops output, both library worlds
  run/accept.out       run_accept.py output
D:\models_llm\tmp_iq\  the four pure-quant GGUFs + gemma-2b.imatrix.gguf + quantize logs
F:\models_llm\tmp_iq\  byte-identical copies used for benchmarking (F: is the SSD)
```

