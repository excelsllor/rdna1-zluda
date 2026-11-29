import time, statistics, torch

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
    gbs = (m * k + k * n + m * n) * esz / (med / 1e3) / 1e9
    return med, gbs

N = K = 4096
try:
    # NOTE: torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction makes torch call
    # cublasSetMathMode(), which ZLUDA's cublas shim rejects (CUBLAS_STATUS_NOT_SUPPORTED).
    # The switch that actually works here is torch's internal fp16-accumulation flag.
    set_acc = torch._C._set_cublas_allow_fp16_accumulation
    set_acc(False)
    off = [bench(m, N, K, torch.float16) for m in (1, 8, 32)]
    set_acc(True)
    on = [bench(m, N, K, torch.float16) for m in (1, 8, 32)]
    print(f'{"m":>3} {"fp32acc us":>11} {"fp32acc GB/s":>13} {"fp16acc us":>11} {"fp16acc GB/s":>13} {"speedup":>8}')
    for i, m in enumerate((1, 8, 32)):
        gain = off[i][0] / on[i][0]
        print(f'{m:>3} {off[i][0]:>11.4f} {off[i][1]:>13.1f} {on[i][0]:>11.4f} {on[i][1]:>13.1f} {gain:>7.2f}x')
except Exception as e:
    print('FAIL', type(e).__name__, e)
