import time, statistics, torch

DEV = 'cuda'
PEAK = 448.0

def timeit(fn, warm=5, iters=20):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)

N = K = 4096
print(f'{"api":>26} {"dtype":>7} {"ms":>9} {"GB/s":>8} {"%peak":>7}')
for dtype, dn in ((torch.float32, 'fp32'), (torch.float16, 'fp16'), (torch.bfloat16, 'bf16')):
    esz = torch.tensor([], dtype=dtype).element_size()
    w = torch.randn(N, K, device=DEV, dtype=dtype) * 0.02      # weights (N,K)
    x1 = torch.randn(1, K, device=DEV, dtype=dtype) * 0.1      # activations (1,K)
    x1d = x1[0]                                                # 1-D vector (K,)
    b8 = torch.randn(8, K, device=DEV, dtype=dtype) * 0.1
    bias = torch.randn(N, device=DEV, dtype=dtype) * 0.02
    wt = w.t().contiguous()                                    # (K,N) for mm(a,b) form

    cases = [
        ('F.linear(x1, w, bias)', lambda: torch.nn.functional.linear(x1, w, bias), 1),
        ('F.linear(x8, w, bias)', lambda: torch.nn.functional.linear(b8, w, bias), 8),
        ('w @ x1d  (mv, matrix@vec)', lambda: w @ x1d, 1),
        ('w @ x1.T (mm, N=1)', lambda: w @ x1.T, 1),
        ('torch.mv(w, x1d)', lambda: torch.mv(w, x1d), 1),
    ]
    for name, fn, m in cases:
        ms = timeit(fn)
        # traffic: full weight matrix is always streamed; activations are tiny
        traffic = N * K * esz + m * K * esz + m * N * esz
        gbs = traffic / (ms / 1e3) / 1e9
        print(f'{name:>26} {dn:>7} {ms:>9.4f} {gbs:>8.1f} {100*gbs/PEAK:>6.1f}%')
