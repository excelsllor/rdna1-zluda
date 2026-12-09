# Attention memory: tile K as well as Q

## The place

`ComfyUI/comfy/ldm/modules/attention.py:399` → `attention_split`. Its memory model is:

```python
tensor_size  = q.shape[0] * q.shape[1] * k.shape[1] * element_size   # (b·heads) × N_q × N_k
mem_required = tensor_size * 3
steps        = 2**ceil(log2(mem_required / mem_free_total))          # splits only along Q
if steps > 64: raise RuntimeError('Not enough memory, use lower resolution')
```

Two problems with that:

1. **It tiles only Q.** The per-step block is `(N_q/steps) × N_k`, so the whole key dimension is
   still materialised. Query tiling cannot remove the `N_k` axis.
2. **It gives up past 64 steps.** With `bh=8, fp16, 7 GB free`, that wall sits at roughly
   `N ≈ 96 000` tokens — a 720p, ~81-frame latent goes past it, and the graph refuses to run
   instead of running slowly.

## The replacement

`D:\ComfiV2\bench\attention_chunked.py` — tiles **both** axes and accumulates with the online
softmax recurrence (running max, running normaliser, rescaled accumulator), so the working set is one
`chunk_q × chunk_k` block regardless of `N`. Memory becomes a dial, not a wall.

Measured on the RX 5700 XT (bh=8, n=8192, d=128, fp16), the shipped path against the chunked one:

| variant | time | peak memory |
|---|---:|---:|
| shipped Q-split, `steps=8` | 192 ms | **0.39 GB** |
| chunked 256×8192 | **120 ms** | **0.20 GB** |
| chunked 128×8192 | 127 ms | 0.15 GB |
| chunked 2048×2048 | 126 ms | 0.31 GB |
| `F.scaled_dot_product_attention` | 412 ms | **5.08 GB** |

So: **1.6× faster and half the peak memory**, and PyTorch's SDPA is not an option here — this build
has no efficient backend for gfx1010 and falls back to `math`, which materialises the full matrix
(5.08 GB at a size where the chunked path needs 0.20).

Chunk choice came from the same sweep; `_pick_chunks` derives it from free memory, starting at
256×8192 and shrinking.

Correctness: `max|diff| = 2.4e-4` against dense attention in fp16 — the same order as SDPA's own
2.1e-4 and well inside fp16 noise.

## Wired in

`D:\ComfiV2\ComfyUI\custom_nodes\attn_chunked\__init__.py` imports the patch at startup, so ComfyUI
picks it up with no code edits:

```
[attn_chunked] enabled (ATTENTION_KCHUNK=1)
```

`ATTENTION_KCHUNK=0` disables, `ATTENTION_KCHUNK_DEBUG=1` logs the chunk sizes chosen per call.

## Caveats

* The mask is sliced per K chunk (`mask[..., i:i1, j:j1]`); a 2-D mask path is handled but was only
  exercised by the shapes above, so a run with an actual padded mask is worth watching.
* `attn_precision=torch.float32` upcasts q/k/v before chunking and casts the result back; not
  measured for speed, only for correctness of the plumbing.
* This bounds the *attention* peak. The conv3d work in `conv3d_miopen/` bounds a different one; both
  are independent and can be enabled together.
