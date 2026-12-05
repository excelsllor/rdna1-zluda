# ZLUDA gaps: `-fa 1` "named symbol not found" and Qwen4 `MUL_MAT failed`

Date: 2026-12-05. GPU: RX 5700 XT (gfx1010, RDNA1, 40 CU, wave32), shared with 3 other
agents. Trees: `D:\Ai_Progs\Zluda` (branch `RDNA1_Doman`, uncommitted work left in place),
`D:\Ai_Progs\llama.cpp` `build-cuda` (CUDA build that runs on top of ZLUDA, commit `5a09582`).
GPU lock was held for every run quoted here; owner/times are given per run.

## 0. TL;DR

Both blockers have the **same root cause**, and it is not "MMA is missing on RDNA1":

> A PTX top-level directive (`.entry`, i.e. one kernel) that the PTX parser cannot
> parse is **silently dropped** in release builds. The kernel therefore does not exist
> in the ELF that ZLUDA hands to HIP, and cudart then reports
> `CUDA_ERROR_NOT_FOUND` = "named symbol not found" when it resolves the kernel
> for `cudaFuncSetAttribute` / launch.

The parser gap is one unsupported instruction per kernel. Two are in the flash-attention
MMA kernels, one is in the MMQ matmul kernels:

| # | missing instruction | kernels lost | effect |
|---|---|---|---|
| 1 | `mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16` (f16 **accumulate**) | all `flash_attn_ext_f16<...,ncols2>=2>` | **blocker 1**: `-fa 1` aborts at `fattn-mma-f16.cuh:2146` |
| 2 | `movmatrix.sync.aligned.m8n8.trans.b16` | all `flash_attn_ext_f16<...,ncols2==1>` | same blocker, the ncols2=1 half of the FA kernel set |
| 3 | `mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32` (int8, **k16** tile) | all `mul_mat_q<Q2_K|Q3_K|Q6_K|IQ2_XS>` | **blocker 2**: Qwen4 `MUL_MAT failed` |

160 kernels are silently absent from the translated modules of the measured set
(54 in `mmq-instance-q6_k`, 32 each in `q2_k`/`q3_k`/`iq2_xs`, 24 in the two fattn
MMA template-instance files).

What I changed (both in the ZLUDA tree, no codegen change):

1. `zluda/src/impl/module.rs`: when `hipModuleGetFunction` fails, ZLUDA now prints the
   **name of the missing kernel**. Before, the app only ever saw
   `CUDA error: named symbol not found` with no hint (that is why this sat in
   `COMPAT_MATRIX.md` as "a specific fattn kernel variant is not translated").
2. New diagnostics tool `ptx_parser/examples/ptx_lint.rs` + scripts in this directory:
   it reproduces the release-mode parser over a cuobjdump/nvcc PTX dump and lists exactly
   which kernels ZLUDA will drop and which instruction caused it. This is the reusable
   gap-finder (`ptx_lint <tuidump.ptx>`) for the whole tree.

No fix was attempted for the three missing instructions: each needs a new **impl bitcode
function**, and `ptx/lib/zluda_ptx_impl.bc` can only be regenerated with a build of
`ext/llvm-project`, which is not present in this checkout (`ext/llvm-project/build` does
not exist). Section 4 gives the exact recipe; it is ~1 function + 1 parser rule per gap.

## 1. Method

* Flags for the offline PTX: taken verbatim from `build-cuda/build.ninja`
  (`--generate-code=arch=compute_86,code=[compute_86]`, `-extended-lambda`, the same
  `GGML_CUDA_FA_*` defines, `-DGGML_CUDA_FORCE_CUBLAS`), script `ptx_of_tu.cmd`.
* `ptx_lint` splits a PTX module into top-level directives, parses each one the way
  release ZLUDA does (`parse_module_unchecked`), and reports the directives that vanish
  plus the parse error. It keeps the module preamble (`.extern .func`, globals) in scope,
  otherwise calls to `vprintf` (device `assert`) look undefined — that was a false
  positive in the first version of the tool and is fixed.
* Runtime reproducers use `target\release\zluda.exe -- llama-bench ...` with
  `ZLUDA_HIP_PATH=D:\Ai_Progs\rocm-sdk`, `ZLUDA_CC=8.6`.

## 2. Blocker 1 — `-fa 1` aborts with `named symbol not found`

### 2.1 Reproducer (3 s, no 20 GiB model needed)

`-fa 1` with **any** model that has 256-wide heads reproduces the Qwen3.6 failure:

```bat
set ZLUDA_HIP_PATH=D:\Ai_Progs\rocm-sdk
set ZLUDA_CC=8.6
target\release\zluda.exe -- D:\Ai_Progs\llama.cpp\build-cuda\bin\llama-bench.exe ^
    -m D:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf -ngl 99 -fa 1 -p 8 -n 4 -r 1
```

Full output (log `bench/zluda_gaps/probe/gemma_fa1_zluda.log`, GPU lock `zluda-gaps 15:41:0x 12`,
exit code `0xC0000409`):

```
ggml_cuda_init: found 1 CUDA devices (Total VRAM: 8176 MiB):
  Device 0: AMD Radeon RX 5700 XT [ZLUDA], compute capability 8.6, VMM: no, VRAM: 8176 MiB
zluda: kernel "_Z18flash_attn_ext_f16ILi256ELi256ELi8ELi8ELb0ELb0ELb0EL9ggml_type1ELS0_1EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiixiixiiiixx" is not present in the translated module (hipErrorCode_t(500)); the PTX module declares it, so the translation dropped it
CUDA error: named symbol not found
  current device: 0, in function ggml_cuda_flash_attn_ext_mma_f16_case at D:\Ai_Progs\llama.cpp\ggml\src\ggml-cuda\template-instances\../fattn-mma-f16.cuh:2146
  cudaFuncSetAttribute(reinterpret_cast<fattn_kernel_ptr_t>(fattn_kernel), cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes_shared_total)
D:\Ai_Progs\llama.cpp\ggml\src\ggml-cuda\ggml-cuda.cu:121: CUDA error
```

The first `zluda: kernel "..."` line is the new diagnostic from this task; without it the
only visible message is the three-line `named symbol not found` block that
`docs/COMPAT_MATRIX.md` records. The identical failure on Qwen3.6-35B-A3B / Qwen4-35B-A3B
was captured earlier in `.rocmlibs/zq36.log` (`-fa 1` fails, `-fa 0` runs: pp32 9.84,
tg16 6.74 with `-ncmoe 99`).

Requested kernel: `flash_attn_ext_f16<DKQ=256, DV=256, ncols1=8, ncols2=8, logit_softcap=false, ...>`
for f16/f16 K/V — i.e. the *dense* MMA variant, not the sparse one.

### 2.2 Why the symbol is missing

1. The kernel is present in the fatbin: `.entry _Z18flash_attn_ext_f16ILi256E...` is in
   the PTX of `template-instances/fattn-mma-f16-instance-f16-f16-ncols1_8-ncols2_8.cu`.
2. That kernel body contains
   `mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16` (f16 accumulate). `ptx_parser`
   (ptx_parser/src/lib.rs:4212-4250) has rules for only three MMA shapes
   (`m16n8k16 f32.bf16.bf16.f32`, `m16n8k16 f32.f16.f16.f32`, `m16n8k32 s32.s8.s8.s32`)
   plus `ldmatrix`/`cp.async`; anything else is an "Unrecognized statement".
3. A statement error inside a kernel fails the whole `.entry` directive. The module
   grammar recovers per *directive* (`repeat_without_none_and_count(directive)`,
   ptx_parser/src/lib.rs:935): the directive is skipped and counted in
   `Module::invalid_directives`.
4. Release builds call `ptx_parser::parse_module_unchecked` (zluda/src/impl/module.rs:200),
   which returns the module with the invalid directive simply missing. Only
   `parse_module_checked` (debug builds) turns `invalid_directives != 0` into an error —
   so in the shipped DLL nothing is logged and no error is raised at translation time.
5. `hipModuleGetFunction` on the now-absent symbol returns 500; cudart maps CUresult 500
   to `cudaErrorSymbolNotFound` (500, "named symbol not found") and the abort happens at
   the first `cudaFuncSetAttribute` for that kernel.

Proof by `ptx_lint` on the two template-instance TUs that produce the requested kernel:

| TU | directives | dropped | instruction responsible |
|---|---|---|---|
| `fattn-mma-f16-instance-f16-f16-ncols1_8-ncols2_8.cu` | 65 | **14** | `mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16` (56 statements) |
| `fattn-mma-f16-instance-f16-f16-ncols1_8-ncols2_1.cu` | 57 | **10** | `movmatrix.sync.aligned.m8n8.trans.b16` (28 statements) |

Every dropped directive is a `flash_attn_ext_f16` instantiation; all other directives parse.
So all 24 FA-MMA kernels in these two TUs are absent from the module, which is exactly the
`-fa 1` kernel set for head_dim 256. (Other head sizes live in the other
`ncols1_*-ncols2_*` TUs and are dropped the same way; only these two were compiled here.)

Logs: `probe/lint_fattn_ncols2_8.txt`, `probe/lint_fattn_ncols2_1.txt`.

### 2.3 What a fix needs (precise)

`mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16` — three edits:

1. **Parser**: one rule next to the existing ones (ptx_parser/src/lib.rs:~4248):
   `mma.sync.aligned.m16n8k16.alayout.blayout.f16.f16.f16.f16 d, a, b, c => Instruction::Mma {
   data: MmaDetails { alayout, blayout, cd_type_scalar: ScalarType::F16, ab_type_scalar:
   ScalarType::F16 }, arguments: MmaArgs { dst: d, src1: a, src2: b, src3: c } }`.
   The AST already carries `cd_type_scalar` as a `ScalarType`, so `F16` accumulators are
   representable; only the grammar rule is missing.
2. **Emission** (ptx/src/pass/replace_instructions_with_functions.rs:520-538) already builds
   the impl name from the types, so it will ask for
   `__zluda_ptx_impl_mma_sync_aligned_m16n8k16_row_col_f16_f16_f16_f16`.
3. **Implementation**: add that function to `ptx/lib/zluda_ptx_impl.cpp` next to
   `mma_sync_aligned_m16n8k16_row_col_f32_f16_f16_f32` (line 1119). The existing
   `fallback_mma_sync_aligned<Acc, T>` (line 1059) is generic over the accumulator type, so
   `fallback_mma_sync_aligned<half, f16x2>` with a 2-register `d` is the natural body.
   Then regenerate `ptx/lib/zluda_ptx_impl.bc` **and** `zluda_ptx_impl_constrained.bc` with
   the command in the header of that file — which needs
   `ext/llvm-project/build/bin/clang`, and that LLVM build does **not** exist in this
   checkout (`ext/llvm-project` is source only). That is the real cost of the fix:
   a multi-hour LLVM build, not the code.

`movmatrix.sync.aligned.m8n8.trans.b16` (ncols2==1 kernels) needs the same three parts plus
a correct lane permutation. Semantics for the 8x8 b16 tile, one 32-bit register per lane
holding 2 elements (lane `t` holds `(row t/4, col 2*(t%4))` and `(row t/4, col 2*(t%4)+1)`):
after the transpose lane `t` must hold
`old[2*(t%4) + s][t/4]` in half-slot `s`, which lives in lane
`8*(t%4) + (t/4)/2` (for `s=0`) and `8*(t%4) + 4 + (t/4)/2` (for `s=1`) at half-slot
`(t/4)&1`. That is two 32-bit shuffles (`shfl.sync.idx` / `ds_bpermute`) plus shifts and
`or`, and the wave32/wave64 split needs the same treatment as the existing
`ldmatrix` shims (zluda_ptx_impl.cpp:847-895, "RDNA1 A3 (wave64)").

### 2.4 Second-order blocker: even with the symbols, part of `-fa 1` does not fit in LDS

Not a ZLUDA bug, but it must be known before anyone spends the bitcode rebuild:
`cudaFuncSetAttribute(MaxDynamicSharedMemorySize, nbytes_shared_total)` must be obeyed by
`hipFuncSetAttribute`, and this device reports **`shared/block = 65536`** (measured,
`docs/CUDA_STACK_COMPAT.md`; RDNA1 LDS = 64 KiB).

From `fattn-mma-f16.cuh` (`nbatch_*` tables for the turing path, `sizeof(half2)=4`):

| shape selected at runtime | config | dynamic shared memory | fits 64 KiB? |
|---|---|---|---|
| pp8/pp512, gemma 256-wide, gqa 8 → ncols1=8, ncols2=8, ncols=64 | (128,2,**32**,128,128,128,2,true) | `max(16896, max(33792, 32768+640))` = **33 792 B** | yes |
| decode, Q->ne[1]=1 → ncols1=1, ncols2=8, ncols=8 | (128,2,**64**,128,128,128,2,true) | `max(16896, max(4224, 65536+144))` = **65 680 B** | **no, +144 B over** |
| Qwen 128-wide, decode ncols=8 | (128,2,**128**,64,64,64,2,true) | `max(8704, max(2176, 65536+272))` = **65 808 B** | **no, +272 B over** |

`nstages = cp_async_available(cc) && ncols2 >= 2 ? nstages_target : 0`, and the KV tile is
2-staged exactly in the `ncols2 >= 2` case (llama.cpp pads KV to 256, so `use_gqa_opt` is
true and ncols2=8 for GQA models). With `ncols2 == 1` the KV tile is single-stage and
everything fits (≤ 33 920 B), which is why the ncols2=1 kernels are worth having.

Consequence: implementing both instructions makes `-fa 1` work for prefill-shaped calls and
still abort for the decode-shaped ones (`hipFuncSetAttribute` → invalid value). A complete
`-fa 1` also needs either `nstages=1` for this device or `nbatch_fa` scaled down — a
llama.cpp change, not a ZLUDA one.

## 3. Blocker 2 — Qwen4-35B-A3B `MUL_MAT failed`

### 3.1 Reproducer

The model-level repro is in `.rocmlibs/zq4b.log` (Qwen4 `-ngl 99 -ncmoe 99 -fa 0`):

```
ggml_cuda_compute_forward: MUL_MAT failed
CUDA error: named symbol not found
  current device: 0, in function ggml_cuda_compute_forward at D:\Ai_Progs\llama.cpp\ggml\src\ggml-cuda\ggml-cuda.cu:3229
```

Same error code as blocker 1 (500), same mechanism (step 5 above). The failing kernel is
one of `mul_mat_q` for a K-quant; that set is missing from the translated module.

Re-running Qwen4 Q2_K_XL on **today's** tree under ZLUDA
(`probe_qwen4.ps1`: `-ngl 99 -ncmoe 30 -lm none -fa 0 -p 8 -n 4 -r 1`, lock `zluda-gaps
15:40:58`, dumps in `probe/dumps_qwen4`) did **not** reproduce the message: the process
exited with code 1 and no output beyond `ggml_cuda_init`, after ZLUDA had compiled 5
modules. So the clean `MUL_MAT failed` / `named symbol not found` in `.rocmlibs/zq4b.log`
(12/04 build) is the evidence for the model-level symptom; the current tree fails earlier
and silently, which is a separate (un-chased) difference — possibly the other agents'
in-flight `ggml/src/ggml-cuda/*` changes. The mechanism and the missing symbols below do
not depend on that: they are read straight out of the PTX of the current `build-cuda`.

### 3.2 Why: the int8 MMA tile of Q2_K/Q3_K/Q6_K/IQ2_XS

`ptx_lint` over every matmul TU of the CUDA build (batch scripts `lint_batch.cmd`,
`lint_batch2.cmd`, logs `probe/lint_batch.txt`, `probe/lint_batch2.txt`):

| TU | directives | dropped |
|---|---|---|
| `mmq-instance-q4_k.cu` | 144 | 0 |
| `mmq-instance-q5_k.cu` | 144 | 0 |
| `mmq-instance-iq4_xs.cu` | 144 | 0 |
| `mmq-instance-q8_0.cu` | 144 | 0 |
| `mmq-instance-q6_k.cu` | 144 | **54** |
| `mmq-instance-q2_k.cu` | 112 | **32** |
| `mmq-instance-q3_k.cu` | 112 | **32** |
| `mmq-instance-iq2_xs.cu` | 112 | **32** |
| `mmvq.cu` | 328 | 0 |
| `mmq.cu`, `mmid.cu`, `mmf.cu`, `mmvf.cu` | 11/19/11/451 | 0 |
| `gated-delta-net-mma.cu`, `lightning-indexer.cu`, `top-k.cu`, `ssm-conv.cu`, `dsv4-hc.cu`, `set-rows.cu`, `cumsum.cu`, `fwht.cu`, `conv-transpose-1d.cu` | 14/69/81/39/18/53/81/27/12 | 0 |

**Every** dropped kernel (600 statements, 100 % of them) fails on exactly one instruction:

```
Unrecognized statement "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%rN,%rN,%rN,%rN}, {%rN,%rN}, {%rN}, {%rN,%rN,%rN,%rN};"
```

i.e. the **int8 MMA with the Turing k16 tile**. ZLUDA implements only the Ampere-shaped
`m16n8k16`/`m16n8k32` variants listed in 2.2 — the s8 set it knows is `m16n8k32` only, and
`replace_instructions_with_functions` derives the impl name from the *shape*, so the k16
form would need its own impl function.

The dropped kernel names are `_Z9mul_mat_qIL9ggml_type{10,11,14,17}ELi{nwarps}ELb{0,1}EL9ggml_prec{30,50}ELb{0,1}ELb{0,1}EE...`
with `nwarps ∈ {8,16,24,32,40,48,64,80,96,112,128}` and both tile variants — that is the
whole `mul_mat_q` MMA family for `q2_K` (10), `q3_K` (11), `q6_K` (14) and `iq2_xs` (17).
Q4_K, Q5_K, IQ4_XS and Q8_0 are clean: they take the `dp4a`/MMVQ path, not the int8 MMA
tile, which is why gemma-2b Q4_K_M works and Qwen4 does not.

Which types Qwen4 actually uses (from `bench/qwen4_audit/meta_shard1.txt`): the
`UD-Q2_K_XL` file is q2_K/q3_K/q6_K/iq4_xs/q8_0 — three of the four broken families.
Qwen4's own new ops are *not* the problem: `gated-delta-net`, `lightning-indexer`, `top-k`,
`top-k-mask`, `ssm-conv`, `dsv4-hc`, `set-rows`, `cumsum`, `fwht` all translate 100 %.

The exact dispatcher line: `ggml_cuda_mul_mat` → `ggml_cuda_mul_mat_q` when
`ggml_cuda_should_use_mmq()` selects MMQ (large-enough batch, no `FORCE_CUBLAS`), and
`mul_mat_q` for these types is the int8-MMA tile. Batches that fit MMVQ (`mul_mat_vec_q`)
still work — verified: gemma-2b Q2_K `pp8` runs (pp8 169.74 t/s, tg4 35.10 t/s, lock
`zluda-gaps 15:32:48`), the same model at `pp32`/`pp256` dies inside the MMQ path.

### 3.3 What a fix needs

Same shape of fix as 2.3, one level harder: the k16 int8 fragment layout has to be mapped
onto the k32 implementation, i.e. `m16n8k16.s8 d, {a0,a1}, {b0}, c` ==
`m16n8k32.s8 d, {a0,a1,0,0}, {b0,0}, c` **if** the k32 A fragment keeps the k16 halves in
`a0/a1` and B keeps k 0..15 in `b0` (the PTX layouts nest this way, but it must be checked
against `fallback_mma_sync_aligned<int32_t, s8x4>`, zluda_ptx_impl.cpp:1152, which is the
code that would run on gfx1010 — there is no hardware int8 MMA on RDNA1). Two viable
routes:

* cheap: a new impl function `mma_sync_aligned_m16n8k16_row_col_s32_s8_s8_s32` that calls
  the existing k32 fallback with zeroed high halves (one function, no new math);
* also acceptable: teach `replace_instructions_with_functions` to rewrite the k16 Mma into
  a k32 Mma with two synthetic zero registers, which keeps the impl library untouched —
  but it is a PTX-AST pass, not a table entry, and the id space has to be extended.

Either way the `.bc` rebuild (2.3) is still required for the first route.

## 4. What I changed

| file | change |
|---|---|
| `zluda/src/impl/module.rs` | `ModuleMutable::get_function`: on `hipModuleGetFunction` failure, print `zluda: kernel "<mangled name>" is not present in the translated module (<hip error>); the PTX module declares it, so the translation dropped it` before returning the error. Error path only, no effect on success paths and none on generated code. |
| `ptx_parser/examples/ptx_lint.rs` | new offline tool: release-mode-parser emulation per PTX directive, lists dropped kernels + the offending statement. `cargo build --release -p ptx_parser --example ptx_lint`. |
| `bench/zluda_gaps/ptx_of_tu.cmd` | compiles one ggml-cuda TU to PTX with the exact `build-cuda` flags. |
| `bench/zluda_gaps/lint_batch.cmd`, `lint_batch2.cmd` | run `ptx_of_tu` + `ptx_lint` over the matmul/attention/op TUs and print the per-TU drop counts. |
| `bench/zluda_gaps/probe_min.ps1`, `probe_qwen4.ps1` | lock-aware runtime reproducers (`test-backend-ops`, Qwen4 `llama-bench`). |

Rebuilt with `build-fast.cmd -p zluda` (never touched `build-scratch`; `build-cuda` was
**not** rebuilt).

## 5. Measurements

No before/after benchmark: neither change can affect generated code (one is an `eprintln!`
on an error path, the other is a new example binary that is not part of any DLL), so there
is nothing a paired window could measure. Sanity check that the rebuilt DLL is healthy:
one run of gemma-2b-pure-Q2_K `-fa 0 -p 8 -n 4` under ZLUDA (lock `zluda-gaps 15:32:48`)
gave `pp8 169.74 t/s`, `tg4 35.10 t/s` (log `probe/gemma_q2k_zluda.log`), i.e. the DLL
loads, compiles and runs kernels normally. Single unpaired run on a shared card — not a
result, just a health check.

The `-fa 1` measurement is impossible today: the run aborts before the first benchmark line.

## 6. What is still broken (honest status)

1. `-fa 1` still fails exactly as documented; root cause is now identified down to the
   instruction and the exact fix is written down in 2.3, but not implemented — it needs
   the LLVM build that produces `zluda_ptx_impl.bc`.
2. Even with those two instructions implemented, the decode-shaped MMA configs need
   65 680 / 65 808 B of dynamic LDS against a 65 536 B limit (2.4), so `-fa 1` would still
   abort for `ncols2>=2, ncols1==1`. A whole `-fa 1` needs a llama.cpp config change
   (`nstages=1` for this device) on top.
3. Qwen4 `MUL_MAT failed` is explained (3.2) but not fixed; same bitcode constraint.
   Q2_K/Q3_K/Q6_K/IQ2_XS models under ZLUDA are broken for any MMQ-sized batch, which is
   a much wider blast radius than Qwen4.
4. `test-backend-ops -o FLASH_ATTN_EXT` on ZLUDA is not clean even without MMA: with
   `nb=1` shapes it produced NaN vs CPU for `hsk=40` and later
   `unspecified launch failure` (log `probe/probe_fa.log`; process had to be killed).
   That is the *vector/non-MMA* FA path and is a separate bug from the two blockers —
   it was not investigated. Any `-fa 1` work should start from that.
5. `test-backend-ops -o MUL_MAT -p type_a=q6_K` passes for `n=1..8` (MMVQ path) and did not
   reach the broken MMQ kernels, so the matmul part of the matrix is only covered by the
   Qwen4 log plus the static analysis.

## 7. Reproduce everything from scratch

```bat
rem 1. parser gap map (offline, no GPU)
cargo build --release -p ptx_parser --example ptx_lint
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
bench\zluda_gaps\lint_batch.cmd          rem matmul/op TUs -> per-TU dropped counts
bench\zluda_gaps\ptx_of_tu.cmd template-instances\fattn-mma-f16-instance-f16-f16-ncols1_8-ncols2_8.cu out.ptx
target\release\examples\ptx_lint.exe out.ptx
rem (the TUs' .ptx dumps are ~120 MB and were deleted after the runs; the commands above
rem  regenerate them, only probe/fattn_n1_8.ptx is kept as a sample)

rem 2. blocker 1 runtime repro (~3 s)
set ZLUDA_HIP_PATH=D:\Ai_Progs\rocm-sdk
target\release\zluda.exe -- D:\Ai_Progs\llama.cpp\build-cuda\bin\llama-bench.exe -m D:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf -ngl 99 -fa 1 -p 8 -n 4 -r 1

rem 3. blocker 2 runtime repro (26 GiB, Qwen4 on F:)
powershell -NoProfile -ExecutionPolicy Bypass -File bench\zluda_gaps\probe_qwen4.ps1
```
