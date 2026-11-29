# Kernel gaps: what should exist and does not (2026-11-26)

Audit of kernels that standard GPU stacks provide (cuBLAS/rocBLAS, PyTorch,
flash-attn/xformers) but our ZLUDA/RDNA1 stack is missing or implements
sub-optimally, with the status and the plan per item.

## 1. Added in this round

### Fused int8 GEMV (`zluda_ops.quant.int8_linear`)
Before: int8 weights were supported only via "dequantize once + fp16 GEMV"
(no fused kernel). Now `_gemv_int8_kernel` dequantizes groupwise int8 inside the
matvec kernel (group 128, fp16 activations, M=1..16).

Measured (M=1, fp16): correctness vs dequantized reference 2e-4..4e-3 (int8
quantization noise). Performance vs dequant-once + tuned fp16 GEMV:

| shape | fused int8 | dequant-once + GEMV |
|---|---|---|
| 896 x 896 | 61.9 us | 45.6 us |
| 4864 x 896 | 123.1 us | 69.5 us |
| 896 x 4864 | 88.7 us | 74.5 us |

Verdict (same as int4): for compute at decode the dequant-once + tuned fp16
GEMV is faster; the fused int8 kernel is the memory-optimal option (1 byte per
weight, no fp16 copy). Keep both; pick per use case (VRAM-bound vs speed-bound).

### Fused gate/up + SwiGLU GEMV - merged (`zluda_ops.fused.swiglu_gemv`)
Computes `silu(x.Wg + bg) * (x.Wu + bu)` for M=1 decode in one kernel instead of
two GEMV calls plus a separate swiglu kernel.

Correctness (vs the 3-kernel reference): max abs error 0.0078 (fp16 rounding).
Performance (fp16, M=1):

| shape | fused | 3-kernel path | speedup |
|---|---|---|---|
| 4864 x 896 (gate/up) | 70.9 us | 98.3 us | 1.39x |
| 896 x 896 | 32.5 us | 70.5 us | 2.17x |

The first prototype returned NaN/large errors; the root cause was not a Triton
codegen bug but a missing K-bound mask (the last BK tile read past column K).
With the mask the kernel is correct; integrated into the Qwen2 MLP decode path
via `zluda_ops/model_patches.py` it gives a small end-to-end gain in
graph-replayed decode (~1%: 10.83 -> 10.74 ms/token at 1k context; the
kernel-level win is partly hidden by attention/GEMV/launch costs of the other
layers).

## 2. Missing kernels (not implemented yet, ranked by value)

| kernel | why it matters | status/plan |
|---|---|---|
| GQA KV-reuse flash-decoding | current flash-decoding reads K/V once per query head; with GQA (14 q / 2 kv) that is 7x redundant bandwidth on decode attention (23% of peak) | phase 2: program per (kv head, split), loop over query heads |
| fused QKV projection + RoPE + KV-cache append | 3-4 launches + intermediate writes per layer in decode | phase 2: one decode kernel per layer |
| fused residual + RMSNorm | every transformer layer does add + norm as two ops | phase 2: fold into one bandwidth-bound kernel |
| sampling kernels (top-k/top-p/typical) | generation loops use torch sort/topk + multinomial; a fused sampler removes syncs | phase 2 |
| embedding gather + scale | memory-bound gather currently torch index_select | phase 2 |
| int4/int8 fused prefill on RDNA1 tiles | covered by `quant.int4_matmul`; int8 fused prefill missing | phase 2 |
| conv2d Triton/Winograd | MIOpen fp32 Winograd already used via solver auto-selection; a Triton version is not expected to beat it | low priority |
| batched/strided small GEMM | rocBLAS covers it; only relevant for attention batching | low priority |

## 3. Library-level gaps found by the infra probe

- **cublasSgemv (1-D fp32 GEMV)** - **fixed 2026-11-26** (mapped to rocBLAS sgemv/sgemv_v2/sgemv_v2_64; `torch.mv` fp32/fp16 work, probe OK). Only `cublasDgemv` (fp64) remains unsupported (no `FromCuda` for `*const f64`, no fp64 BLAS on this gfx1010 build).
- **fp64 GEMM** (cublasDgemm) unsupported (no f64 Tensile coverage for gfx1010).
- cuDNN batchnorm/RNN unmapped (fallbacks provided, see docs/INFRA_FIXES.md).

## 4. hipMalloc vs cudaMalloc on memory-bound kernels

Question: does allocating through HIP directly (`hipMalloc`) instead of the
CUDA runtime (`cudaMalloc`, mapped by ZLUDA) change memory-bound performance?

Measured on 256 MB buffers and a bandwidth-bound GEMV (lm_head 151936x896):

| operation | via torch (cudaMalloc path) | via HIP (hipMalloc) |
|---|---|---|
| allocation latency (256 MB) | 0.254 ms | 0.212 ms |
| fill (memset) | 0.64 ms = 421 GB/s | 0.63 ms = 426 GB/s |
| copy (D2D) | 1.40 ms = 384 GB/s | 1.40 ms = 383 GB/s |
| HIP GEMV with 272 MB weights | 0.76 ms = 358 GB/s | 0.75 ms = 358 GB/s |

Conclusion: under ZLUDA `cudaMalloc` **is** `hipMalloc` - the same device memory,
same pointers, identical kernel bandwidth (~84-95% of the 448 GB/s peak for
fill/copy/GEMV). Only the allocation call overhead differs slightly (torch's
caching allocator adds ~0.04 ms per 256 MB allocation); for steady-state decode
with reuse there is no benefit in switching. Use torch allocations everywhere;
direct hipMalloc only makes sense to bypass torch for one-off huge buffers.

## 1b. Added later (2026-11-28/29): GPTQ/AWQ import + checkpoint loader

`zluda_ops/quant.py` has `unpack_gptq_int4` / `unpack_awq_int4` (round-trip
6e-5) and `zluda_ops/quant_loader.py` has a working checkpoint loader
(`load_gptq_state_dict` / `load_awq_state_dict`, groupwise scales/qzeros,
act-order g_idx, AWQ interleave; `loader_selftest` 6e-5). A real 7B int4
checkpoint is still needed to validate the end-to-end path (no 7B assets on
this machine); import only saves VRAM, it does not accelerate GEMM on RDNA1.

## 1c. Multi-row GEMV (2026-11-29)

`gemv.linear` pads non-power-of-two M (3..15) to the next power of two and uses
the Triton kernel only for K>=4096 matrices (down_proj), where it is ~2x faster
than rocBLAS; other shapes fall back to rocBLAS (returns None). Validated by
`bench/gemv_multirow.py`: PASS, 18 cases, err <=0.008.


`zluda_ops/quant.py` now provides `unpack_gptq_int4` and `unpack_awq_int4`
(layouts follow vLLM's reference `pack_rows`/`pack_cols`/`awq_pack` helpers and
AutoGPTQ/AutoAWQ conventions: GPTQ uint4b8 rows, AWQ interleaved columns,
groupwise scales (in/group, out)). Round-trip self-test:
`quant.gptq_selftest()` -> err 6e-5 (fp16 rounding). A full checkpoint loader
(mapping qweight/qzeros/scales tensors into these helpers) is still to be
written; import support alone does not accelerate anything on RDNA1, it only
reduces VRAM (7B int4 ~3.5 GB) and enables real quantized models to run.


## Fused QKV+RoPE+KV-append (2026-11-29): validated at the layer level

`zluda_ops/attn_fused.py` installs an opt-in decode fast path (one kernel for
q/k/v + RoPE + KV append, bias-aware, graph-capture safe position tensor, mask
aware) and `GraphDecoder(..., fused_attention=True)` uses it. Measured at 1k
context: 11.28 -> 8.99 ms/token (88.7 -> 111.2 tok/s, 1.25x), logits max diff
0.0215 vs the stock path (prefill identical). Artifact:
`bench/results/attn_fused-20261129-173621.json`.
