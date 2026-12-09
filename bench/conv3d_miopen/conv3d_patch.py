"""conv3d_patch.py - route 3x3x3 Conv3d through im2col + rocBLAS instead of MIOpen.

Measured on this card (RX 5700 XT, gfx1010, torch 2.15+rocm10.1, fp16), shape [1,160,21,144,448]:
    MIOpen conv  18.658 s   0.100 TFLOP/s
    im2col+GEMM   1.016 s   1.843 TFLOP/s     -> 18.4x faster
    pure GEMM     0.59 s    3.55 TFLOP/s      (so ~0.4 s of the 1.0 s is the patch copy)

Why MIOpen is that slow here: gfx1010 has no tuned solutions -- the same reason every per-type
Tensile .dat for this GPU is *_fallback_*. rocBLAS on the same weights is an order of magnitude
better, so the trick is to stop asking MIOpen to do a convolution.

Usage:
    import conv3d_patch          # patches torch.nn.functional.conv3d
    conv3d_patch.uninstall()     # restores the original

    CONV3D_IM2COL=0 disables it without editing code.
    CONV3D_IM2COL_DEBUG=1 prints which calls took the fast path.

Only the shape family that matters is patched: 3x3x3, stride 1, padding 1, dilation 1, groups 1,
3-D input. Everything else falls through to the original implementation.

The buffers are cached per (dtype, shape) and reused, because allocating a fresh patch matrix per
tile is what made the first version run out of memory on the full 21x576x448 layer.
"""
import os

import torch
import torch.nn.functional as F

_original = F.conv3d
_cache = {}
_installed = False


def _buf(key, shape, dtype, device):
    b = _cache.get(key)
    if b is None or b.shape != shape or b.dtype != dtype:
        b = torch.empty(shape, dtype=dtype, device=device)
        _cache[key] = b
    return b


def _im2col_conv3d(x, w, bias, tile_h):
    """3x3x3 / stride 1 / pad 1. x is (N,C,T,H,W), w is (O,C,3,3,3).

    tile_h = 0 picks the tallest tile that fits the patch-matrix budget. That matters: a fixed
    small tile turned one big convolution into hundreds of small GEMMs, which is why the tiled
    decode pass went from 200 s to 400 s with an earlier version of this patch.
    """
    n, c, t, h, wd = x.shape
    o = w.shape[0]
    x = x.contiguous()

    if tile_h <= 0:
        budget = int(os.environ.get('CONV3D_IM2COL_BUDGET_MB', '512')) << 20
        per_row = c * 27 * x.element_size()          # bytes per output position in the patch matrix
        tile_h = max(32, min(h, budget // max(1, wd * per_row)))

    xt = _buf(('xt', c, t, h, wd, x.dtype), (n, c, t + 2, h, wd), x.dtype, x.device)
    xt.zero_()
    xt[:, :, 1:t + 1, :, :] = x

    wm = w.reshape(o, c * 27).t().contiguous()

    out = torch.empty((n, o, t, h, wd), dtype=x.dtype, device=x.device)
    th = min(tile_h, h)
    pat = _buf(('pat', c, th, wd, x.dtype), (th * wd, c * 27), x.dtype, x.device)
    res = _buf(('res', c, th, wd, x.dtype), (th * wd, o), x.dtype, x.device)

    for ti in range(t):
        win_t = xt[:, :, ti:ti + 3, :, :]
        for h0 in range(0, h, th):
            hb = min(th, h - h0)
            win = F.pad(win_t[:, :, :, h0:h0 + hb, :], (1, 1, 1, 1))
            p = win.unfold(3, 3, 1).unfold(4, 3, 1)     # (1,C,3,hb,W,3,3)
            p = p.permute(0, 3, 4, 1, 2, 5, 6)          # (1,Y,X,C,kz,ky,kx)
            p = p.reshape(hb * wd, c * 27)
            torch.mm(p, wm, out=res[:hb * wd])
            out[0, :, ti, h0:h0 + hb, :] = res[:hb * wd].t().reshape(o, hb, wd)

    if bias is not None:
        out += bias.reshape(1, o, 1, 1, 1)
    return out


def _patched(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    if os.environ.get('CONV3D_IM2COL', '1') == '0':
        return _original(input, weight, bias, stride, padding, dilation, groups)

    def _t(v):
        return tuple(v) if isinstance(v, (tuple, list)) else (v, v, v)

    ok = (
        input.dim() == 5
        and input.dtype in (torch.float16, torch.float32)
        and weight.dtype == input.dtype
        and weight.shape[2:] == (3, 3, 3)
        and _t(stride) == (1, 1, 1)
        and _t(padding) == (1, 1, 1)
        and _t(dilation) == (1, 1, 1)
        and groups == 1
        and input.is_cuda
        # Size threshold: on small volumes MIOpen is already fine (2.47 TFLOP/s at 4x64x64) and the
        # im2col copy makes it slightly slower. The win only exists at the big VAE shapes
        # (2.43 TFLOP/s at 21x144x448 against MIOpen's 0.10).
        # Decide on arithmetic size, not on tensor shape. End-to-end runs on this pipeline showed
        # im2col winning enormously on the monolithic encoder pass (25 min -> 7 s) and losing on the
        # tiled decode pass, where the same weights are applied to hundreds of small tiles and the
        # per-call overhead dominates: 200 s -> 400 s. FLOPs per call separates the two cleanly --
        # 7.5 TFLOP for an encoder layer against 1.9 TFLOP for a 256x256 decode tile.
        and (2.0 * input.shape[1] * weight.shape[0] * 27
             * input.shape[2] * input.shape[3] * input.shape[4]
             >= float(os.environ.get('CONV3D_IM2COL_MIN_TFLOPS', '4')) * 1e12)
        # torch.mm(out=...) cannot participate in autograd, and falling back is cheaper than a
        # silent gradient break. ComfyUI runs inference under no_grad, so the fast path applies.
        and not (torch.is_grad_enabled() and (input.requires_grad or weight.requires_grad))
    )
    if not ok:
        return _original(input, weight, bias, stride, padding, dilation, groups)

    if os.environ.get('CONV3D_IM2COL_DEBUG') == '1':
        print(f'[conv3d-im2col] {tuple(input.shape)} -> {weight.shape[0]} ch, {input.dtype}')

    # Keep the working set small: this runs on an 8 GB card alongside the rest of the pipeline.
    tile = int(os.environ.get('CONV3D_IM2COL_TILE', '0'))   # 0 = choose from the memory budget
    return _im2col_conv3d(input, weight, bias, tile_h=tile)


def install():
    global _installed
    if _installed:
        return
    F.conv3d = _patched
    torch.conv3d = _patched
    _installed = True


def uninstall():
    global _installed
    F.conv3d = _original
    torch.conv3d = _original
    _cache.clear()
    _installed = False


install()
