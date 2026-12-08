"""conv3d_im2col.py - the same Conv3d measured through im2col + rocBLAS instead of MIOpen.

Why: on gfx1010 MIOpen's steady state for a 160->160 3x3x3 conv over [1,160,21,576,448] is
0.10 TFLOP/s (18.4 s warm, 169 s cold with solver search). That is ~1% of the card. MIOpen has no
tuned solutions for gfx1010 -- the same reason all 55 per-type Tensile .dat files for this GPU are
*_fallback_*. But rocBLAS/Tensile does have a tuned pack here and measures 11.56 TFLOP/s on fp16
GEMM, so the question is whether the convolution can be expressed as GEMM cheaper than MIOpen can
do it natively.

Shape: 3x3x3, stride 1, padding 1 -- im2col turns it into one (T*H*W, C*27) @ (C*27, C_out) matmul.
Materialising all patches at once would need ~46 GB, so this tiles over the output spatial grid and
runs one GEMM per tile.

Usage (from D:\\ComfiV2):
    ComfyUI\\.venv\\Scripts\\python.exe bench\\conv3d_im2col.py
    ComfyUI\\.venv\\Scripts\\python.exe bench\\conv3d_im2col.py --tile-h 32 --dtype fp16
    set ROCBLAS_TENSILE_LIBPATH=F:\\rocm\\tensile-tuned   (before running, to use the tuned pack)

It prints both paths side by side, plus a pure-GEMM reference at the same sizes so the im2col
overhead can be separated from the BLAS speed.
"""
import argparse
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


def tflops(flops, seconds):
    return flops / seconds / 1e12


def bench(fn, iters, warmup=0):
    for _ in range(warmup):
        fn()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best


def conv3d_im2col(x, w, tile_h):
    """3x3x3, stride 1, padding 1. x=(1,C,T,H,W), w=(O,C,3,3,3). Returns (1,O,T,H,W)."""
    n, c, t, h, wd = x.shape
    o = w.shape[0]
    # Pad only T once (cheap: 1.9 GB in fp16 for this shape); pad H/W per tile. Padding all three
    # dimensions up front costs 1.75 GB extra and was a large part of why this used to OOM.
    xt = F.pad(x, (0, 0, 0, 0, 1, 1)).contiguous()      # (1,C,T+2,H,W)
    wm = w.reshape(o, c * 27).t().contiguous()          # (C*27, O)
    out = torch.empty((n, o, t, h, wd), device=x.device, dtype=x.dtype)

    for ti in range(t):
        win_t = xt[:, :, ti:ti + 3, :, :]               # (1,C,3,H,W)
        for h0 in range(0, h, tile_h):
            h1 = min(h0 + tile_h, h)
            hb = h1 - h0
            # (1,C,3,hb,H,W): pad H and W by 1, then unfold to the 27 taps of this tile
            win = F.pad(win_t[:, :, :, h0:h0 + hb, :], (1, 1, 1, 1))
            pat = win.unfold(3, 3, 1).unfold(4, 3, 1)   # (1,C,3,hb,W,3,3)
            pat = pat.permute(0, 1, 2, 5, 6, 3, 4)      # (1,C,3,3,3,hb,W)
            pat = pat.reshape(hb * wd, c * 27)
            out[0, :, ti, h0:h1, :] = torch.matmul(pat, wm).t().reshape(o, hb, wd)
            del pat, win
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cin", type=int, default=160)
    p.add_argument("--cout", type=int, default=160)
    p.add_argument("--t", type=int, default=21)
    p.add_argument("--h", type=int, default=576)
    p.add_argument("--w", type=int, default=448)
    p.add_argument("--dtype", default="fp16", choices=["fp16", "fp32"])
    p.add_argument("--iters", type=int, default=1)
    p.add_argument("--tile-h", type=int, default=32, help="rows of H per GEMM tile")
    p.add_argument("--skip-miopen", action="store_true")
    p.add_argument("--skip-im2col", action="store_true")
    p.add_argument("--skip-gemm", action="store_true")
    args = p.parse_args()

    if not torch.cuda.is_available():
        print("no ROCm device")
        return 1

    dtype = torch.float16 if args.dtype == "fp16" else torch.float32
    dev = torch.device("cuda")
    flops = 2.0 * args.cin * args.cout * 27 * args.t * args.h * args.w

    print(f"device      : {torch.cuda.get_device_name(0)}")
    print(f"torch       : {torch.__version__} | hip {getattr(torch.version, 'hip', None)}")
    print(f"shape       : [1,{args.cin},{args.t},{args.h},{args.w}] -> {args.cout}, k=3x3x3 pad=1")
    print(f"dtype       : {dtype} | flops {flops/1e12:.2f} TFLOP")
    tuned = os.environ.get("ROCBLAS_TENSILE_LIBPATH")
    print(f"tensile     : {tuned if tuned else 'not set (rocBLAS uses its own default)'}")
    miopen_env = {k: v for k, v in os.environ.items() if k.startswith("MIOPEN")}
    print(f"MIOPEN env  : {miopen_env if miopen_env else 'default'}")

    x = torch.randn(1, args.cin, args.t, args.h, args.w, device=dev, dtype=dtype)
    conv = nn.Conv3d(args.cin, args.cout, 3, padding=1).to(device=dev, dtype=dtype)
    torch.cuda.synchronize()

    if not args.skip_miopen:
        try:
            sec = bench(lambda: conv(x), args.iters)
            print(f"MIOpen conv : {sec:8.3f} s   {tflops(flops, sec):7.3f} TFLOP/s")
        except Exception as exc:
            print(f"MIOpen conv : failed: {exc}")

    if not args.skip_im2col:
        try:
            sec = bench(lambda: conv3d_im2col(x, conv.weight, args.tile_h), args.iters)
            print(f"im2col+GEMM : {sec:8.3f} s   {tflops(flops, sec):7.3f} TFLOP/s   (tile_h={args.tile_h})")
        except Exception as exc:
            print(f"im2col+GEMM : failed: {exc}")

    if not args.skip_gemm:
        # Pure GEMM reference at one tile's size: separates BLAS speed from im2col overhead.
        m = args.tile_h * args.w
        k = args.cin * 27
        n = args.cout
        a = torch.randn(m, k, device=dev, dtype=dtype)
        b = torch.randn(k, n, device=dev, dtype=dtype)
        sec = bench(lambda: torch.matmul(a, b), args.iters)
        gflops = 2.0 * m * k * n
        print(f"pure GEMM   : {sec*1e3:8.2f} ms  {tflops(gflops, sec):7.3f} TFLOP/s   ({m}x{k}x{n})")
        tiles = args.t * ((args.h + args.tile_h - 1) // args.tile_h)
        print(f"             {tiles} tiles -> GEMM alone would be {tiles*sec:7.2f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
