import time, statistics, torch

def bench(shape, dtype, iters=15):
    m, n, k = shape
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
    gbs = (m * k + k * n + m * n) * esz / (med / 1e3) / 1e9
    tf = 2 * m * n * k / (med / 1e3) / 1e12
    return med, gbs, tf

print(f'{"dtype":>6} {"shape":>20} {"ms":>9} {"TFLOPS":>8} {"GB/s":>8}')
for dtype, name in ((torch.bfloat16, 'bf16'), (torch.float16, 'fp16')):
    for shape in ((4096, 4096, 4096), (2048, 2048, 2048), (4096, 1, 4096)):
        med, gbs, tf = bench(shape, dtype)
        print(f'{name:>6} {str(shape):>20} {med:>9.4f} {tf:>8.3f} {gbs:>8.1f}')
