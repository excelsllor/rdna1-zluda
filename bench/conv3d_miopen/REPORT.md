# Conv3d on gfx1010: MIOpen cannot do this, rocBLAS can

The Wan VAE encoder runs 3×3×3 convolutions at `[1,160,21,576,448]`. Through MIOpen one such layer
takes **18.4 s warm** (169 s on the first run, because the solver search is inside it). That is
**0.10 TFLOP/s** — one percent of the card.

## Why

gfx1010 has no tuned solutions anywhere: every per-type Tensile `.dat` for this GPU is
`*_fallback_*` (found earlier in `bench/tensile_gfx1010`), and MIOpen's own find-db has no entries
for Navi10 either. Its convolution kernels fall back to generic forms, and the collapse is
size-dependent: at `4×64×64` the same MIOpen call runs at **2.47 TFLOP/s**, which is fine. It is the
big volumes that fall off a cliff.

rocBLAS on the same card does **2.4-3.5 TFLOP/s** for the GEMM shapes involved, so the fix is to stop
asking MIOpen to convolve: im2col into a patch matrix, one GEMM per tile.

## Measured (RX 5700 XT, torch 2.15+rocm10.1, fp16, `torch.no_grad`)

| shape | MIOpen | im2col + rocBLAS | speedup |
|---|---:|---:|---:|
| 160×4×64×64 → 160 | 0.009 s (2.47 TF) | 0.010 s (2.23 TF) | 0.9× (slower) |
| 160×21×144×448 → 160 | 18.409 s (0.101 TF) | **0.773 s (2.43 TF)** | **23.8×** |
| 160×21×576×448 → 160 (real) | 18.4 s (0.41 TF) | **3.21 s (2.33 TF)** | **5.7×** |

Correctness is exact, not approximate: `max|diff| = 0.0` in fp16 and `rel = 5.25e-07` in fp32 against
`F.conv3d`.

A pure GEMM of one tile (`14336×4320×160`) runs at 3.45-3.55 TFLOP/s, so roughly a quarter of the
im2col time is the patch copy and the rest is BLAS. Narrow `N` (160 output channels) is what keeps
the GEMM at 3.5 rather than the 11.56 TFLOP/s a big square GEMM reaches with the tuned Tensile pack.

## Files

| file | what |
|---|---|
| `conv3d_patch.py` | monkey-patches `torch.nn.functional.conv3d`; only 3×3×3 / stride 1 / pad 1 / dilation 1 / groups 1, only above 262144 output positions, only under `no_grad`; buffers cached per shape |
| `conv3d_im2col.py` | standalone benchmark: MIOpen vs im2col vs pure GEMM in one process |
| `verify_conv3d_patch.py` | correctness against `F.conv3d` plus timing |
| `comfyui_init.py` | drop-in `custom_nodes/conv3d_fast/__init__.py` so ComfyUI loads the patch at startup |

`CONV3D_IM2COL=0` disables it, `CONV3D_IM2COL_DEBUG=1` logs which calls take the fast path,
`CONV3D_IM2COL_TILE` sets the tile height (default 16, which is what makes the full shape fit in
8 GB).

## Two traps worth remembering

1. The first version was **numerically wrong** and looked plausible: the patch matrix had been
   permuted so that a row spanned kernel taps of a single channel instead of all channels
   (`permute(0,1,2,5,6,3,4)` instead of `(0,3,4,1,2,5,6)`). It produced a constant output equal to
   the bias. The fix is one line; the lesson is to compare against `F.conv3d` before believing any
   speed number.
2. `torch.mm(..., out=)` refuses autograd, so the fast path is skipped when gradients are on. A
   silent return to MIOpen is better than a silent gradient break.

## What this means for a full encode

26 convolutions × 3.2 s ≈ **83 s** instead of 26 × 18.4 s ≈ **8 min** for the encoder's conv stack.
The remaining MIOpen time in the pipeline (1×1×1 and the decoder) is untouched and needs the same
treatment or `MIOPEN_*` tuning.

## Still open

* fp32 halves the GEMM rate; the VAE loads fp16 here, so this is already the good case.
* `MIOPEN_FIND_MODE` / `MIOPEN_DEBUG_CONV_*` tuning was never completed — it might lift the small
  shapes, which the patch deliberately leaves alone.
* The im2col copy is ~25 % of the time; a fused implicit-GEMM kernel in HIP could remove it, but that
  is a different order of effort.
