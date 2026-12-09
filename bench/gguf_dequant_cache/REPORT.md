# GGUF on-the-fly dequant: it is not a Python loop, and caching it is worth 6.8x

## The place

`ComfyUI-GGUF/ops.py` → `GGMLLayer.cast_bias_weight` → `get_weight` → `dequantize_tensor` →
`dequantize_blocks_Q4_K` (`dequant.py:192`). It runs on **every Linear/Conv forward**, i.e. for every
layer, on every sampling step. There is no cache — the class docstring says "Dequantize weights on
the fly before doing the compute", and it means it.

## What it actually costs

Measured on a real Q4_K weight from `Wan2_2-TI2V-5B-Turbo-Q4_K_M.gguf`
(`blocks.0.ffn.0.weight`, 3072×14336, 44M elements, 24.8 MB quantised → 84 MiB fp16):

| where the dequant runs | time | throughput |
|---|---:|---:|
| CPU, 8 torch threads | 99.8 ms | 0.88 GB/s of output |
| GPU (same torch code on cuda) | 72.3 ms | 1.22 GB/s of output |

Both are 10-20× below what the memory bandwidth allows, and **moving it to the GPU barely helps**.
The reason is visible in `dequant.py`: roughly six elementwise passes over the whole tensor (shift,
mask, reshape, multiply, subtract, cast) on `uint8` data, which does not vectorise well. So the
problem is not "it runs on the CPU", it is "it does six passes".

At 0.88-1.22 GB/s, a 3.2 GB Q4_K model (~7.5 GB of fp16) costs **6-8.5 s of dequant per step** —
which is exactly the 9.8 s of CPU per 10 s step that was observed.

## The fix that pays immediately

The dequantised weight is identical on every step, so the work can be hoisted: dequantise once, keep
the fp16 result in **host** memory, and copy it to the device per forward.

| path | time per weight |
|---|---:|
| dequantise + copy (today) | **71.9 ms** |
| cached host copy | **10.6 ms** |

**6.8× per weight**, and the dequant leaves the critical path entirely.

## How it is wired

`bench/gguf_dequant_cache.py` patches `GGMLLayer.cast_bias_weight`; the patch is installed from the
end of `ComfyUI-GGUF/ops.py` (backup kept as `ops.py.bak-dequant`) because patching from a separate
custom node depends on node load order, which is not guaranteed.

```
[ComfyUI-GGUF] dequant cache enabled (budget 4.0 GiB)
```

| variable | effect |
|---|---|
| `GGUF_DEQUANT_CACHE_GB` | host-memory budget for dequantised weights, default **4**, `0` disables |
| `GGUF_DEQUANT_CACHE_DEBUG=1` | logs each cached weight, its size and evictions |

Patched (LoRA-merged) tensors are never cached — their value changes per step, so they take the
original path.

## Sizing

The cache holds fp16 copies, so it needs roughly **2.4× the quantised size** in RAM:

| model | quantised | fp16 in host RAM |
|---|---:|---:|
| Wan2.2 TI2V 5B Q4_K | 3.2 GB | ~7.5 GB |
| qwen-rapid-nsfw Q3_K_S | 8.7 GB | ~18 GB |
| ltx-2.3 22B Q4_0 | 11.8 GB | ~28 GB |

With 32 GB of RAM and ~11 GB already in use, the 5B model fits entirely (`GGUF_DEQUANT_CACHE_GB=8`),
which should remove essentially all of the per-step dequant. The 22B model does not fit; the cache
then covers whatever fraction the budget allows and the rest keeps the old behaviour.

## Honest limits

* This trades RAM for time. If the machine starts swapping, lower the budget — a cached copy that
  lives in the pagefile is worse than dequantising.
* A genuinely fast dequant is still possible (fewer passes, nibble lookup tables, or a HIP kernel),
  and it would help the part of the model that does not fit the cache. It was not attempted here
  because the cache is a bigger win for less risk.
* `GGUF_DEQUANT_CACHE_GB=0` restores the exact previous behaviour, and `ops.py.bak-dequant` restores
  the exact previous file.
