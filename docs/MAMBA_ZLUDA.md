# Mamba2 / Mamba3 on ZLUDA (RDNA1, gfx1010)

Status: **working and fast (inference)** — Mamba2 fast path is active, Mamba3 runs
end-to-end (prefill + decode) with a pure-Triton `mamba_ssm` shim. Training
(fused `mamba_split_conv1d_scan_combined`) is not supported, because it requires
the Dao-AILab `causal_conv1d` CUDA extension.

## 1. What was broken

[FLA](https://github.com/fla-org/flash-linear-attention) 0.6.0 implements Mamba2/3
as wrappers around `mamba_ssm` Triton kernels:

- `fla/layers/mamba2.py` imports `selective_state_update`,
  `mamba_chunk_scan_combined`, `mamba_split_conv1d_scan_combined` from
  `mamba_ssm.ops.triton`; if they are missing, `is_fast_path_available=False` and
  the layer falls back to a slow pure-torch `torch_forward`.
- `fla/layers/mamba3.py` has **no fallback**: without `mamba_ssm` it raises
  `Mamba-3 SISO kernels are unavailable. Install mamba_ssm with Mamba-3 support`.

`pip install mamba_ssm` needs a CUDA build environment and does not work against
ZLUDA, so on this machine Mamba2 was stuck on the naive path and Mamba3 was
unavailable.

While porting the kernels a real ZLUDA correctness bug surfaced (see §2): it
affected *all* software-pipelined Triton kernels, not just Mamba.

## 2. ZLUDA fix: runtime `cp.async` src-size (masked pipelined loads)

Triton emits the zero-fill form of `cp.async` for masked loads inside a
`num_stages >= 2` loop:

```
cp.async.cg.shared.global [ %r_dst + 0 ], [ %rd_src + 0 ], 0x10, %r_srcsize;
```

The 4th operand is a runtime source size: when it is 0 nothing is read from the
source and the destination is filled with zeros (this is how masked tiles are
implemented). ZLUDA's parser dropped that register
(`ptx_parser/src/lib.rs:4049` only kept immediate operands ⇒ `None`), and the
emitter assumed `src_size == cp_size` and did an unconditional 16-byte copy
(`ptx/src/pass/llvm/emit.rs`). Out-of-bounds/garbage bytes were copied instead
of zeros, silently corrupting `tl.dot` inputs.

Effect before the fix: any pipelined Triton kernel with masked loads computed
wrong results on ZLUDA (e.g. `_bmm_chunk_fwd` for `dstate=16` gave max error ~77
instead of 0; chunk scan ~36 instead of 0). `num_stages=1` was correct, which is
why most small kernels looked fine.

Fix (in this repository):

- `ptx_parser/src/ast.rs`: `CpAsync` arguments gained `src_size: Option<T>`.
- `ptx_parser/src/lib.rs`: the register operand is preserved (immediate path
  unchanged).
- `ptx/src/pass/llvm/emit.rs`: `emit_cp_async` branches to a runtime path; new
  helpers `emit_cp_async_runtime` (compare `src_size` with `cp_size`, branch to
  copy/zero/continuation blocks), `emit_cp_async_copy`, `emit_cp_async_zero`.
  Copy semantics are unchanged; the zero path stores `LLVMConstNull` for 16 B
  (2×i64), 8 B (i64) or 4 B (i32).

Regression test: `bench/cpasync_zero_fill_test.py` — masked dot loop with
`num_stages` 1/2/3, must be exactly 0 error; currently `SUMMARY ok=5/5`.

## 3. `mamba_ssm` pure-Triton shim

Location: `integrations/mamba_ssm/` (package name and version
`mamba_ssm 2.3.0-zluda-shim`). Source: upstream `state-spaces/mamba` main at
commit `e9594ce1c732d97440f0332fdc43170a2294dbfa` (Apache-2.0); files copied:
`utils/{determinism,torch}.py`, `ops/triton/*.py` (SSD/mamba2 kernels) and
`ops/triton/mamba3/*.py`. No CUDA/C++ extension is used — only Triton kernels.

Patches applied for ZLUDA / Triton 3.3:

1. `ops/triton/mamba3/mamba3_siso_fwd.py`
   - removed all 8 `tl.make_tensor_descriptor` (TMA) descriptors; block loads and
     stores use the kernel's own strides with masked `tl.load`/`tl.store`
     (Mamba3 was TMA-based upstream from its first release; `tl.make_tensor_descriptor`
     does not exist in triton-windows 3.3.1 and TMA is not available on RDNA1);
   - `_prune_mamba3_siso_fwd_configs` returns a single safe config
     (`num_stages=1, num_warps=4`, no `maxnreg`) on non-Blackwell devices;
   - `tl.dot(x, tl.full([HEADDIM_QK, 1], 1))` (N=1 dots are illegal) replaced by
     `tl.sum(x, axis=1)`;
   - fixed a latent upstream bug: `if chunk_idx == num_chunks - 1 and RETURN_FINAL_STATES:`
     mixed a runtime condition with a constexpr, so Triton referenced
     `final_k_state_ptr` even when `RETURN_FINAL_STATES=False` (the upstream tests
     always pass `True`). Storage is now nested under `if RETURN_FINAL_STATES:`.
2. `ops/triton/mamba3/mamba3_siso_step.py` — `TRAP_IS_SIGMOIDED` constexpr (FLA
   pre-sigmoids the trapezoid on the decode path) and `tl.dot(..., [K,1])` →
   `tl.sum`.
3. `ops/cute/mamba3/mamba3_step_fn.py` (new) — adapter with FLA's expected
   signature; maps FLA's already-rotated `B`/`C` into the pointer-based Triton
   step kernel with identity rotary/zero biases, updates `ssm_state` in place and
   writes the output (both `outproj_norm` and normal paths).

## 4. Activation

The repository installer `tools/install_ecosystem.py` writes
`venv/Lib/site-packages/zluda_ecosystem.pth` containing `G:\zluda` and
`G:\zluda\integrations`. That makes `import mamba_ssm` resolve to the shim in
**every** process of this venv, so FLA automatically detects the fast path
(`fla.layers.mamba2.is_fast_path_available == True`). Reversible:
`venv\Scripts\python.exe tools\install_ecosystem.py --uninstall`.

Verify:

```powershell
run-zluda.cmd venv\Scripts\python.exe bench\mamba_shim_smoke.py
```

## 5. Results (RX 5700 XT, ROCm 10.1 user space, fp16, batch = 1)

Mamba2 fast path vs FLA naive `torch_forward` (same process, CUDA events,
fast/naive switched by `fla.layers.mamba2.is_fast_path_available`; correctness of
fast vs naive is in the last column):

| hidden | T | fast | naive | speedup | err max / rel |
|---|---|---|---|---|---|
| 64 | 64 | 0.884 ms | 0.47 ms | 0.5x | 1.95e-3 / 5.5e-4 |
| 64 | 512 | 0.952 ms | 0.40 ms | 0.4x | 1.46e-3 / 5.0e-4 |
| 64 | 2048 | 1.393 ms | 4.10 ms | **2.9x** | 1.95e-3 / 5.0e-4 |
| 512 | 512 | 1.448 ms | 3.19 ms | **2.2x** | 1.95e-3 / 5.3e-4 |
| 512 | 2048 | 2.725 ms | 15.31 ms | **5.6x** | 1.95e-3 / 5.3e-4 |

At hidden=64 and short sequences the vectorised torch fallback is faster (kernel
launch overhead dominates for a tiny model); the fast path wins from ~1–2k tokens
and at realistic widths. Earlier chat reports of "10–15x" were an artifact of a
broken event-timing harness and are not valid.

Mamba3 (only possible with the shim — FLA has no fallback):

| hidden | mode | T | time | throughput |
|---|---|---|---|---|
| 64 | prefill | 64 | 0.855 ms | 74.8k tok/s |
| 64 | prefill | 4 | 0.978 ms | — |
| 64 | decode | 1 | 0.852 ms/token | 1173 tok/s |
| 64 (outproj_norm) | decode | 1 | 1.035 ms/token | 966 tok/s |
| 512 | prefill | 512 | 1.487 ms | 344k tok/s |
| 512 | prefill | 2048 | 6.176 ms | 332k tok/s |

Decode correctness (cached vs full-sequence forward): rel 4.0e-3 (T=16) and
6.4e-3 (T=65); `prefill(4)` equals `full[:4]` exactly. Kernel-level Mamba3 SISO
forward vs the upstream reference implementation: relative error 3.4–3.8e-2,
which is inside upstream's own `rtol=1e-1` budget (the kernel intentionally uses
approximate inline-PTX exp/tanh/cos/sin).

## 6. Limitations

- **Inference only.** Training path calls `mamba_split_conv1d_scan_combined`,
  which needs the `causal_conv1d` CUDA extension; the shim has no C++ kernels.
- **MIMO / TileLang** Mamba3 variants are not supported (FLA `is_mimo=False` is
  the supported path); the CUTLASS/cute kernels are not ported.
- Mamba3 must run through this shim (upstream `mamba_ssm` wheels cannot load
  under ZLUDA).
- Tested with FLA 0.6.0 + triton-windows 3.3.1; other versions may need the same
  patches re-applied (TMA/`make_tensor_descriptor`, N=1 `tl.dot`).
- The TMA removal and config pruning mean Mamba3 is not tuned for this GPU;
  further gains are possible.

## 7. Reproduction

```powershell
# kernel-level check of the pipelined-masked-load fix
run-zluda.cmd venv\Scripts\python.exe bench\cpasync_zero_fill_test.py

# shim + FLA fast-path detection
run-zluda.cmd venv\Scripts\python.exe bench\mamba_shim_smoke.py

# Mamba3 kernel vs upstream reference (all cases must be finite, rel_err ~3.5e-2)
run-zluda.cmd venv\Scripts\python.exe bench\mamba3_fwd_validate.py

# layer-level decode correctness / timings
run-zluda.cmd venv\Scripts\python.exe bench\mamba3_layer_test.py

# fast-vs-naive speed and correctness
run-zluda.cmd venv\Scripts\python.exe bench\mamba2_verify.py
run-zluda.cmd venv\Scripts\python.exe bench\mamba_bench_big.py
```

Use a fresh `TRITON_CACHE_DIR` when comparing against old numbers, because the
pre-fix Triton cache contains kernels compiled before the cp.async fix.
