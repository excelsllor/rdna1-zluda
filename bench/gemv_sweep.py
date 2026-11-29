import time, statistics, sys, torch

def bench(m, n, k, dtype, iters=20):
    a = torch.randn(m, k, dtype=dtype, device='cuda')
    b = torch.randn(k, n, dtype=dtype, device='cuda')
    for _ in range(5):
        c = a @ b
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        c = a @ b
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    med = statistics.median(ts)
    esz = a.element_size()
    bytes_moved = (m * k + k * n + m * n) * esz
    gbs = bytes_moved / (med / 1e3) / 1e9
    tflops = 2 * m * n * k / (med / 1e3) / 1e12
    return med, gbs, tflops

N = 4096
K = 4096
print(f'{"dtype":>7} {"m":>4} {"ms":>9} {"GB/s":>8} {"TFLOPS":>8} {"%of448":>8}')
for dtype, name in ((torch.float32, 'fp32'), (torch.float16, 'fp16'), (torch.bfloat16, 'bf16')):
    for m in (1, 2, 4, 8, 16, 32, 64, 128):
        try:
            med, gbs, tf = bench(m, N, K, dtype)
            print(f'{name:>7} {m:>4} {med:>9.4f} {gbs:>8.1f} {tf:>8.3f} {100*gbs/448:>7.1f}%')
        except Exception as e:
            print(f'{name:>7} {m:>4} FAIL {e}')
