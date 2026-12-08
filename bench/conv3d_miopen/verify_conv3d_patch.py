"""verify_conv3d_patch.py - correctness and speed of conv3d_patch against MIOpen.

Correctness first: the patched path must agree with F.conv3d to fp16 rounding, otherwise a speed
number is meaningless. Then speed on the shape that fits (21x144x448) and, if it fits, the full one.

    ComfyUI\\.venv\\Scripts\\python.exe bench\\verify_conv3d_patch.py
    ComfyUI\\.venv\\Scripts\\python.exe bench\\verify_conv3d_patch.py --full
"""
import argparse
import time

import torch
import torch.nn.functional as F

import conv3d_patch


def timeit(fn, iters=2):
    fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best


def check(c, t, h, w, o, dtype):
    x = torch.randn(1, c, t, h, w, device='cuda', dtype=dtype)
    conv = torch.nn.Conv3d(c, o, 3, padding=1).to(device='cuda', dtype=dtype)
    with torch.no_grad():
        conv3d_patch.uninstall()
        ref = F.conv3d(x, conv.weight, conv.bias, 1, 1)
        conv3d_patch.install()
        got = F.conv3d(x, conv.weight, conv.bias, 1, 1)
    torch.cuda.synchronize()
    d = (ref.float() - got.float()).abs()
    rel = (d.max() / ref.float().abs().max()).item()
    print(f'correctness {tuple(x.shape)} -> {o}: max|diff| {d.max().item():.5f}, '
          f'rel {rel:.2e}, mean {d.mean().item():.6f}')
    return rel


def speed(c, t, h, w, o, dtype, iters=2):
    x = torch.randn(1, c, t, h, w, device='cuda', dtype=dtype)
    conv = torch.nn.Conv3d(c, o, 3, padding=1).to(device='cuda', dtype=dtype)
    flops = 2.0 * c * o * 27 * t * h * w

    conv3d_patch.uninstall()
    t_mi = timeit(lambda: F.conv3d(x, conv.weight, conv.bias, 1, 1), iters)
    conv3d_patch.install()
    t_im = timeit(lambda: F.conv3d(x, conv.weight, conv.bias, 1, 1), iters)

    print(f'speed {tuple(x.shape)} -> {o} ({flops/1e12:.2f} TFLOP)')
    print(f'  MIOpen      : {t_mi:8.3f} s   {flops/t_mi/1e12:6.3f} TFLOP/s')
    print(f'  im2col+GEMM : {t_im:8.3f} s   {flops/t_im/1e12:6.3f} TFLOP/s   x{t_mi/t_im:.1f}')
    return t_mi, t_im


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--full', action='store_true', help='also try the real 21x576x448 layer')
    a = p.parse_args()

    print(f'device: {torch.cuda.get_device_name(0)} | torch {torch.__version__}')
    torch.cuda.empty_cache()

    check(8, 5, 16, 16, 8, torch.float16)
    check(8, 5, 16, 16, 8, torch.float32)
    speed(160, 4, 64, 64, 160, torch.float16)
    speed(160, 21, 144, 448, 160, torch.float16, iters=1)

    if a.full:
        torch.cuda.empty_cache()
        speed(160, 21, 576, 448, 160, torch.float16, iters=1)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
