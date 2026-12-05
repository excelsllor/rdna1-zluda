# ZLUDA: the three missing PTX instructions — implemented, and what they unblock

Date: 2026-12-05. GPU: RX 5700 XT (gfx1010, RDNA1, 40 CU, wave32), shared with other
agents (GPU lock held for every run quoted; owner/times per run below).
Trees: `D:\Ai_Progs\Zluda` (branch `RDNA1_Doman`, uncommitted work left in place),
`D:\Ai_Progs\llama.cpp\build-cuda` (CUDA/ZLUDA build, **not** modified).
Follows the diagnosis in `bench/zluda_gaps/REPORT.md` (that report's §2.3/§3.3 recipe,
including its wrong conclusion that a build of `ext/llvm-project` is required).

## 0. TL;DR

`rebuild-shims.cmd gfx1010` works — no LLVM source build is needed. All three
instructions are now parsed, lowered, and numerically correct on gfx1010:

| # | instruction | parser | impl | numeric proof |
|---|---|---|---|---|
| 1 | `mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16` | ✅ | ✅ | max rel err **4.75e-4** (≤ f16 rounding) |
| 2 | `movmatrix.sync.aligned.m8n8.trans.b16` | ✅ | ✅ | **0/64 halves wrong** |
| 3 | `mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32` (k16) | ✅ | ✅ | **128/128 elements exact** |

`ptx_lint` drop counts on the same dumps as `bench/zluda_gaps`:

| TU | directives | dropped before | dropped after | cause before |
|---|---|---|---|---|
| `fattn-mma-f16-instance-f16-f16-ncols1_8-ncols2_8.cu` | 65 | **14** | **0** | f16-accumulate MMA |
| `fattn-mma-f16-instance-f16-f16-ncols1_8-ncols2_1.cu` | 57 | **10** | **0** | movmatrix |
| `mmq-instance-q6_k.cu` | 144 | **54** | **0** | int8 k16 MMA |
| `mmq-instance-q2_k.cu` | 112 | **32** | **0** | int8 k16 MMA |
| `mmq-instance-q3_k.cu` | 112 | **32** | **0** | int8 k16 MMA |
| `mmq-instance-iq2_xs.cu` | 112 | **32** | **0** | int8 k16 MMA |
| **total** | 602 | **174** | **0** | |

(The 160-kernel figure in the first report counted only the kernels of the measured set;
these six TUs alone account for 174 dropped directives.)

At kernel level the blocker is gone: the previously-missing symbols now resolve.
`cuModuleLoadData` + `cuModuleGetFunction` on a single extracted FA kernel
(`flash_attn_ext_f16<40,40,8,8,…>`, 470 KB PTX) returns **success**; the same for a
single `mul_mat_q<q6_K,…>` kernel containing the int8 k16 MMA. Before the change the
same kernels were absent from the translated module and `hipModuleGetFunction`
returned 500.

`-fa 1` **runs end to end for prefill** on gemma-2b Q4_K_M (pp8/pp512/pp2048, exit 0,
paired numbers in §6.3). Decode (`tg`) still needs the `nstages=1` change (§6.2) —
that is the llama.cpp-side second-order blocker, unchanged and not applied here.

Paired measurement (prefill only, `quiet_gate.py`, 0/8 dropped):

| config | `-fa 0` | `-fa 1` | ratio |
|---|---|---|---|
| pp512 | 2033.83 ± 4.6 t/s | 1839.41 ± 9.1 t/s | **0.904 ± 0.007** |
| pp2048 | 1879.50 ± 2.3 t/s | 1498.01 ± 3.1 t/s | **0.797 ± 0.002** |

Qwen4 gets **past** the K-quant `MUL_MAT failed` wall (the mmq kernel set loads and
resolves, §6.1/§6.4) and stops on a *different* missing kernel,
`mul_mat_f<float,32,8,8>` — a new, identified-but-unfixed gap (§6.4).

The cost that dominated this session: ZLUDA translates the whole `fattn` TU
(49 kernels × ~42 s, measured 34 min wall) before the first token. That is
pre-existing (the 51 kernels that always parsed are the same size), but it is what a
user sees. A warmed module cache makes later runs take seconds.


## 1. Was the shims path real? (first thing done, unchanged)

`rebuild-shims.cmd gfx1010`, run untouched *before* any edit:

* exit 0, both bitcodes regenerated;
* byte-identical to the shipped bitcode except `; ModuleID` and the LLVM
  attribute-group numbering: `llvm-dis` of old vs new,
  `Compare-Object` → 30 differing lines, **0** of them outside
  `ModuleID`/`attributes #N` (8138 lines each, same size 84 044 B).

So the ROCm SDK's clang 23 + `ocml.bc` reproduce ZLUDA's shipped shims exactly, and
the previous report's "multi-hour LLVM build" conclusion was wrong. `build-fast.cmd -p
zluda` then rebuilt `target\release\nvcuda.dll` (3m29s) and the correctness gate passed
(§5).

## 2. What was implemented

### 2.1 `ptx_parser/src/ast.rs` — the m16n8k16/m16n8k32 ambiguity

`MmaDetails` had no shape field and the pass guessed the k-dimension from the
accumulator type (`Float` → k16, else k32). That is exactly wrong for the missing
instruction: int8 **k16**. Added:

```rust
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MmaShape { M16n8k16, M16n8k32 }

pub struct MmaDetails {
    pub alayout: MatrixLayout,
    pub blayout: MatrixLayout,
    pub shape: MmaShape,          // new
    pub cd_type_scalar: ScalarType,
    pub ab_type_scalar: ScalarType,
}
```

and the fragment types now follow the shape/type instead of the old float/int guess:

| operand | before | now |
|---|---|---|
| `dtype()/ctype()` f16 accumulate | 4×f32 | `Vector(2, U32)` (4 halves) |
| `atype()` int8 k16 | 4 regs | `Vector(2, U32)` |
| `btype()` int8 k16 | 2 regs | `Vector(1, U32)` |

`Vector(1, U32)` is not cosmetic: nvcc writes the one-register B operand as
`{%rN}` (a one-element vector), and the first build failed `ptx -> llvm translation
failed: MismatchedType` until the type matched. This is the same convention
`LdMatrixDetails::get_loaded_type()` already uses for x1.

Also added the instruction variant (no `data`, one `b32` in, one out — same shape as
`Prmt`/`Activemask`):

```rust
Movmatrix {
    type: Type::Scalar(ScalarType::B32),
    arguments<T>: { dst: T, src: T }
},
```

### 2.2 `ptx_parser/src/lib.rs` — three grammar rules

```rust
mma.sync.aligned.m16n8k16.alayout.blayout.f16.f16.f16.f16 d, a, b, c => {
    Instruction::Mma {
        data: MmaDetails { alayout, blayout, shape: MmaShape::M16n8k16,
                           cd_type_scalar: ScalarType::F16,
                           ab_type_scalar: ScalarType::F16 },
        arguments: MmaArgs { dst: d, src1: a, src2: b, src3: c }
    }
}

mma.sync.aligned.m16n8k16.alayout.blayout.s32.s8.s8.s32 d, a, b, c => {
    Instruction::Mma {
        data: MmaDetails { alayout, blayout, shape: MmaShape::M16n8k16,
                           cd_type_scalar: ScalarType::S32,
                           ab_type_scalar: ScalarType::S8 },
        arguments: MmaArgs { dst: d, src1: a, src2: b, src3: c }
    }
}

movmatrix.sync.aligned.m8n8.trans.b16 d, a => {
    Instruction::Movmatrix { arguments: MovmatrixArgs { dst: d, src: a } }
}
```

The three pre-existing `mma` rules only gained `shape: MmaShape::M16n8k16` /
`M16n8k32` (the two float rules and the s8 k32 rule).

### 2.3 `ptx/src/pass/replace_instructions_with_functions.rs` — names

The name is now derived from `data.shape` instead of the accumulator kind, so the
int8 k16 rule asks for a *different* impl than k32:

* `mma_sync_aligned_{m16n8k16|m16n8k32}_{row|col}_{row|col}_{cd}_{ab}_{ab}_{cd}`
* new: `movmatrix_sync_aligned_m8n8_trans_b16`

`emit.rs` and `insert_post_saturation.rs` only needed the new variant added to their
"replaced by a call / no saturation" arms; `instruction_mode_to_global_mode` treats
`Movmatrix` like `LdMatrix`/`Mma`.

### 2.4 `ptx/lib/zluda_ptx_impl.cpp` — three impl functions

Generated LLVM signatures (verified with `llvm-dis` on the rebuilt `.bc`), which match
exactly what the PTX→LLVM pass emits:

```llvm
define <2 x i32> @__zluda_ptx_impl_mma_sync_aligned_m16n8k16_row_col_f16_f16_f16_f16(<4 x i32>, <2 x i32>, <2 x i32>)
define <4 x i32> @__zluda_ptx_impl_mma_sync_aligned_m16n8k16_row_col_s32_s8_s8_s32(<2 x i32>, <1 x i32>, <4 x i32>)
define i32       @__zluda_ptx_impl_movmatrix_sync_aligned_m8n8_trans_b16(i32)
```

1. **f16 accumulate** — `fallback_mma_sync_aligned<float, f16x2>` (the same code path
   the amd64/`bf16` shims use) with the four `c` halves unpacked from two registers,
   the result rounded to f16 once and packed back into two registers
   (`f16x2{(f16)acc[0], (f16)acc[1]}` …). fp32 accumulation + one final rounding is
   what Turing's HMMA.16816.F16 does internally; PTX leaves the accumulation
   precision unspecified.
2. **int8 k16** — the k16 fragment is the low half of the k32 fragment
   (`A={a0,a1}`, `B={b0}` cover k 0..15; the fallback's `mma_load_col` uses
   `a_reg[0..1]`/`b_reg[0]` for k 0..15 and `a_reg[2..3]`/`b_reg[1]` for k 16..31), so
   the existing k32 body runs unchanged with `{a0,a1,0,0}` and `{b0,0}` — including
   the `llvm.zluda.mma.m16n8k32` fast path on gfx11.
3. **movmatrix** — two cross-lane reads + a funnel shift, with the same wave32/wave64
   base handling as the `ldmatrix` shims:

```cpp
uint32_t laneid = sreg_laneid(); int32_t base = laneid & ~31; uint32_t t = laneid & 31;
uint32_t quad = t % 4, row_pair = t / 4;          // row_pair = row of the transposed tile
uint32_t src_lo = base + 8*quad + row_pair/2, src_hi = src_lo + 4;
v_lo = ds_bpermute(src_lo << 2, a); v_hi = ds_bpermute(src_hi << 2, a);
lo = (row_pair & 1) ? v_lo >> 16 : v_lo & 0xFFFF;
hi = (row_pair & 1) ? v_hi >> 16 : v_hi & 0xFFFF;
return lo | (hi << 16);
```

The permutation is the one in the first report's §2.3 and — independently — exactly
the fallback llama.cpp ships for `CUDART_VERSION < 11080`
(`ggml/src/ggml-cuda/mma.cuh:43-59`: `src_laneid_low = 8*(t%4) + (t/4)/2`,
`shift_low = (t/4 % 2)*16`, etc.).

`rebuild-shims.cmd gfx1010` was re-run after **each** change and the `.bc` files are
consistent with the `.cpp` in the tree (`zluda_ptx_impl.bc` 85 328 B,
`_constrained.bc` 84 624 B, 16:38).

## 3. ptx_lint before/after

`ptx_lint` (release-parser emulation) over freshly generated PTX with the exact
`build-cuda` flags (`bench/zluda_gaps/ptx_of_tu.cmd`), run twice: with
`ptx_lint_before.exe` (the binary built at 15:09, i.e. the old parser) and
`ptx_lint_after.exe` (new parser). Script `bench/zluda_fix/lint_all.ps1`, summary
`bench/zluda_fix/lint_summary.txt`, per-TU logs in `bench/zluda_fix/lint/`.

| TU | directives | before | after | first offending statement (before) |
|---|---|---|---|---|
| fattn ncols1_8-ncols2_8 | 65 | 14 dropped | 0 | `mma…f16.f16.f16.f16 {%r1478,%r1479}, {%r122,123,124,125}, …` |
| fattn ncols1_8-ncols2_1 | 57 | 10 dropped | 0 | `movmatrix.sync.aligned.m8n8.trans.b16 %r1029, %r1030;` |
| mmq-instance-q6_k | 144 | 54 dropped | 0 | `mma…s32.s8.s8.s32 {%r357-360}, {%r341,%r342}, {%r363}, …` |
| mmq-instance-q2_k | 112 | 32 dropped | 0 | same |
| mmq-instance-q3_k | 112 | 32 dropped | 0 | same |
| mmq-instance-iq2_xs | 112 | 32 dropped | 0 | same |

All six TUs also report `0 parse-with-diagnostics`, i.e. nothing parses into a
silently mis-translated kernel either. Before-numbers reproduce
`bench/zluda_gaps/REPORT.md` exactly.

## 4. Numeric validation on the GPU

`bench/zluda_fix/probe/probe_mma.cu` — one 32-thread warp, three kernels, hand-built
fragments in the PTX ABI layout, CPU reference in the host part; run under ZLUDA
(`run-zluda.cmd probe_mma.exe`, GPU lock `zluda-fix 16:36:42`, then re-run on the
final build):

```
device: AMD Radeon RX 5700 XT [ZLUDA]
mma f16.f16.f16.f16 : max relative error 4.750e-04  OK      (f16 rounding is 4.9e-4)
mma s32.s8.s8.s32 k16 : 128/128 elements exact, worst |diff| 0  OK
movmatrix m8n8.trans.b16 : 0/64 halves wrong  OK
PROBE PASS
```

This validates the fragment layouts, not just "it links": the f16 case checks
`D=A·B+C` element by element, the int8 case exact integer arithmetic, and
movmatrix against `D[t][s] = A[2*(t%4)+s][t/4]`.

## 5. Correctness gate (unchanged behaviour)

With the new shims + new `nvcuda.dll`, under the GPU lock:

* `bench\zluda_oracle\run.cmd` → `ORACLE PASS: 17 case/world combinations matched`,
  exit 0 (lock `zluda-fix 16:04:32`, re-run on the **final** build at
  `zluda-fix 17:51:33`: same result, logs `bench/zluda_fix/oracle_final.log`).
* `bench\zluda_oracle\run.cmd --defect` → exit 2, `ORACLE FAIL: 1 … diverged`
  (the planted defect is still caught) — same locks,
  `bench/zluda_fix/oracle_defect_final.log`.

## 6. End-to-end status

### 6.1 Kernel level (fast, proven)

Two single-kernel modules extracted from the dumps with `bench/zluda_fix/split_ptx.py`
and loaded through ZLUDA's own driver API (`bench/zluda_fix/ptx_load.py`):

| kernel | PTX size | `cuModuleLoadData` | `cuModuleGetFunction` |
|---|---|---|---|
| `flash_attn_ext_f16<40,40,8,8,…>` (f16 MMA) | 470 KB | 97.4 s (contended) | **success** |
| `mul_mat_q<q6_K,8,…>` (int8 k16 MMA) | ~80 KB | 2.3 s | **success** |

Before the change both symbols were absent from the translated module and
`hipModuleGetFunction` returned 500 (`named symbol not found`).

### 6.2 `-fa 1` on gemma-2b Q4_K_M — it runs

The reported failure (`named symbol not found` at `cudaFuncSetAttribute`,
`fattn-mma-f16.cuh:2146`) is **gone**. Same command as the 3-second reproducer in
`bench/zluda_gaps/REPORT.md` §2.1, after the FA module cache is warm:

```
$ ... llama-bench.exe -m gemma-2b-it.Q4_K_M.gguf -ngl 99 -fa 1 -p 8 -n 4 -r 1
| gemma 2B Q4_K - Medium | 1.39 GiB | 2.51 B | CUDA | 99 | 1 | pp8 | 46.27 t/s |
```
then it continues into `tg4`, which needs the *decode* kernel set
(`ncols1=1, ncols2=8`, a third `fattn` TU) and is blocked on the LDS limit below; the
run was stopped there rather than spending another ~35 min of translation to reach a
known `cudaFuncSetAttribute` failure.

Prefill-shaped runs are clean and repeatable (`-p 8/512/2048 -n 0`, exit 0):
pp8 50.56 t/s (cold-ish), pp512 1827.58 t/s, pp2048 works; the paired numbers are in
§6.3.

First-run cost (measured, not inferred): the `ncols1_8-ncols2_8` TU has 49 kernels and
took **34 min** wall (~42 s/kernel, one core) before the first benchmark line; the
`mmq-instance-q6_k` module (144 kernels) takes **11 min** (~4.6 s/kernel). Both are
cached per PTX-text hash afterwards, so a repeated run starts in seconds. Before the
fix the same TUs lost 14/10/54/… directives but still translated 35–130 kernels, so
this cost is pre-existing, not introduced here — the new kernels are simply the
largest ones.

Second-order blocker, unchanged and confirmed by arithmetic (§2.4 of the first
report): decode-shaped `-fa 1` needs 65 680 B (D=256) / 65 808 B (D=128) of dynamic
LDS against 65 536 B, so a full `-fa 1` (pp **and** tg) still needs the `nstages=1`
change in `ggml/src/ggml-cuda/fattn-mma-f16.cuh`. Prefill-shaped configs (33 792 B)
fit — which is exactly what the runs above show.

The exact change, for the next agent (not applied — see below):

```cpp
// fattn-mma-f16.cuh:398 (host, decides the LDS reservation)
static __host__ int ggml_cuda_fattn_mma_get_nstages(...) {
    return cp_async_available(cc) && ncols2 >= 2 ? ggml_cuda_fattn_mma_get_nstages_target(...) : 0;
}
// fattn-mma-f16.cuh:403 (device, must agree with the host)
static constexpr __device__ int ggml_cuda_fattn_mma_get_nstages(...) {
    const int nstages_target = ncols2 >= 2 ? ggml_cuda_fattn_mma_get_nstages_target(...) : 0;
    return use_sparse && nstages_target > 1 ? 1 : nstages_target;
}
```

Both must return 1 (not 0: `nstages == 1` selects the synchronous `flash_attn_load_tile`
variant, `nstages == 0` is the "no cp.async at all" variant) for cc 10.1, or the KV
tile stays 2-staged and the 65 680 B reservation remains. `cp_async_available(8.6)` is
true, which is why nstages_target=2 is chosen today.

I did **not** modify `build-cuda`: the FA PTX is hashed into ZLUDA's module cache key
(`compiler_inputs_version()`), so rebuilding `ggml-cuda.dll` would throw away the 34-min
translation that had just finished and require it again (plus ~30–60 min for the ~40
`fattn` TUs) — the wrong order of operations inside this time-box. The right order is:
apply `nstages=1` → rebuild `build-cuda` → warm the cache once with
`zluda_precompile.exe` → measure.

For reference (single unpaired runs, `-fa 0`, the box shared with another agent):

| config | this run |
|---|---|
| `-fa 0 -p 8 -n 4` | pp8 102.69, tg4 125.19 t/s |
| `-fa 0 -p 512 -n 128` | pp512 1987.14, tg128 130.93 t/s |

### 6.3 Measurements that *are* possible: paired prefill, `-fa 0` vs `-fa 1`

Decode (`tg`) cannot be measured without the `nstages` change, but prefill can, and
prefill is where flash attention is supposed to pay. Paired, interleaved,
`bench/quiet_gate.py`, one lock window per block, 0/8 runs dropped, same binary
`build-cuda` (commit 5a09582), gemma-2b Q4_K_M, `-n 0` (prefill only):

| config | `-fa 0` | `-fa 1` | ratio (cand/base) | lock |
|---|---|---|---|---|
| pp512 | 2033.83 ± 4.6 t/s | 1839.41 ± 9.1 t/s | **0.904 ± 0.007** | `zluda-fix 17:27:38` |
| pp2048 | 1879.50 ± 2.3 t/s | 1498.01 ± 3.1 t/s | **0.797 ± 0.002** | `zluda-fix 17:36:39` |

So on gfx1010 the FA path is now *correct but slower*: −9.6 % at 512, −20.3 % at 2048.
That is the expected direction while `mma` is emulated by `fallback_mma_sync_aligned`
(≈50 GCN instructions per 16×8×16 MMA, no matrix hardware on RDNA1) instead of the
regular `mul_mat` path, which uses rocBLAS. The gap grows with context length because
the FA path re-reads K/V per tile in software while the non-FA path is a plain GEMM.
Reports `bench/quiet_gate/reports/gate-20261205-172828.json` and
`gate-20261205-173751.json`; logs `bench/zluda_fix/gate_pp512.log`,
`gate_pp2048.log`.


### 6.4 Qwen4-35B-A3B — it gets past the K-quant MMQ wall, then hits a new gap

Run under the lock (`zluda-fix 17:47:07`, 26 GiB from `F:`, `-ngl 99 -ncmoe 30 -lm none
-fa 0 -p 8 -n 4 -r 1`), after warming the four mmq modules through
`cuModuleLoadData` (q6_K 144 kernels / iq2_xs 112 / q2_K 112 / q3_K 112, ~11 min each,
one core each; cache keys identical to the ones the runtime computes because the PTX is
the same `nvcc -ptx` output). Result, `bench/zluda_fix/qwen4_probe1.log`:

```
zluda: kernel "_Z9mul_mat_fIfLi32ELi8ELi8EEvPKT_PKfPfiiiiiiiiiiii" is not present in the translated module (hipErrorCode_t(500)); ...
ggml_cuda_compute_forward: MUL_MAT failed
CUDA error: named symbol not found
```

Reading: **no `mul_mat_q<Q2_K|Q3_K|Q6_K|IQ2_XS>` failure occurs any more** — the model
gets through the quantized MoE matmuls that used to abort immediately and now stops at a
*float* matmul kernel, `mul_mat_f<float,32,8,8>` (+`_ids` variant, `mmf.cuh:52`).
The kernel is requested from a module that does not declare it. It is **not** a parser
drop:

* `mmf.cu` compiled with the exact `build-cuda` flags emits **no kernels at all**
  (96 KB of `.global` arrays only) and lints 0 dropped;
* `mmvf.cu` (which also includes `mmf.cuh`) lints 451 directives, **0 dropped**, and its
  dump contains no `mul_mat_f` either.

So this is a fourth gap of a different shape (the kernel exists in the runtime fatbin
but not in the PTX that ZLUDA parses for that module — possibly a `static __global__`
instantiation in `ggml-cuda.cu`, whose TU was not dumped). Next step: rerun Qwen4 with
`ZLUDA_DUMP_DIR` set and look at `zluda_*_opt.ll` for the module that was being resolved
when the call failed. This is written down as an open item, not fixed.

Time-box note: the Qwen4 end-to-end pp512/tg128 comparison against the HIP numbers
(pp512 236, tg128 19.36) still has not been measured — the run above never reached a
benchmark line.

## 7. What still does not work / what the next agent should do

1. **Translation time is the remaining cost.** ~42 s per FA kernel (34 min for the 49-kernel
   FA TU), ~4.6 s per MMQ kernel (11 min for the 144-kernel q6_K TU), single-threaded per
   module, paid on the first run after any change to `ptx/lib/*.bc` (the cache key hashes
   those blobs — `compiler_inputs_version()` in `zluda/src/impl/module.rs`). Options:
   (a) `target\release\zluda_precompile.exe <dir>` warms the cache in parallel (rayon, one
   task per fatbin) — point it at `build-cuda\bin\ggml-cuda.dll` once and every later
   `llama-bench` run starts warm; (b) splitting a TU across processes does not help (the
   cache key is the whole module text); (c) reduce the fallback's inline cost (the
   f16-accumulate fallback is ~50 GCN instructions per MMA and these kernels have
   288–480 MMAs each).
2. **`nstages=1` for gfx1010** is still needed for decode-shaped `-fa 1`
   (65 680/65 808 B vs 65 536 B) — exact edit in §6.2. Until then `-fa 1` is prefill-only,
   so there is **no tg (decode) number** for it; the tg side of `-fa 1` remains unmeasured.
3. **`mul_mat_f<float,…>` gap blocks Qwen4** (and any model that does an f32 matmul on
   CUDA): `_Z9mul_mat_fIfLi32ELi8ELi8EEvPKT_PKfPfiiiiiiiiiiii`, §6.4. It is not a parser
   drop in `mmf.cu`/`mmvf.cu`; the next step is a `ZLUDA_DUMP_DIR` run to see which module
   was being resolved.
4. **FA is slower than non-FA on this device** (0.904 at pp512, 0.797 at pp2048). Making
   it pay would need a cheaper 16×8×16 emulation than `fallback_mma_sync_aligned`
   (e.g. `v_dot2_f32_f16`-based dot products with less DPP traffic, or `v_mfma`-free
   `v_pk_fma_f16` pairs), not more instructions.
5. `test-backend-ops -o FLASH_ATTN_EXT` is still known-bad (NaN at nb=1, then a launch
   fault — a separate vector-FA bug, `bench/zluda_gaps/probe/probe_fa.log`); nothing
   in this change touches the vector path.


## 8. Files changed (ZLUDA tree only)

| file | change |
|---|---|
| `ptx_parser/src/ast.rs` | `MmaShape` + `MmaDetails.shape`, shape-correct `dtype/atype/btype/ctype`, new `Movmatrix` instruction variant |
| `ptx_parser/src/lib.rs` | 3 grammar rules added, `shape` added to the 3 existing `mma` rules |
| `ptx/src/pass/replace_instructions_with_functions.rs` | impl name from `data.shape`; `Movmatrix` → `movmatrix_sync_aligned_m8n8_trans_b16` |
| `ptx/src/pass/llvm/emit.rs`, `insert_post_saturation.rs`, `instruction_mode_to_global_mode/mod.rs` | new variant in the exhaustive matches |
| `ptx/lib/zluda_ptx_impl.cpp` | 3 impl functions + `v1u32` typedef |
| `ptx/lib/zluda_ptx_impl.bc`, `_constrained.bc` | regenerated with `rebuild-shims.cmd gfx1010` (**in the same step** as the `.cpp`) |

New bench tooling (nothing outside `bench/zluda_fix/`): `lint_all.ps1` (+ summary/logs),
`probe/probe_mma.cu` + `probe_mma.exe`, `ptx_load.py`, `split_ptx.py`, `lock.ps1`,
`cachedb.py`. `bench/zluda_fix/_bc_backup/` holds the pre-change `.bc` files.

No commits, no `git checkout`/`stash`, `EXPERIMENTS_RDNA1.md` and `vault\` untouched,
`build-scratch` and `build-cuda` untouched (their mtimes are unchanged).
