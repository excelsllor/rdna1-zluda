import time, statistics, torch

def bench(fn, warm=5, iters=20):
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

# Shapes that matter for Qwen2.5-0.5B decode (M=1):
cases = [
    ('lm_head   1x151936x896', (1, 896), (151936, 896)),
    ('mlp up    1x4864x896', (1, 896), (4864, 896)),
    ('qkv       1x2688x896', (1, 896), (2688, 896)),
    ('o_proj    1x896x896', (1, 896), (896, 896)),
    ('mlp down  1x896x4864', (1, 4864), (896, 4864)),
]
print(f'{"case":>24} {"dtype":>7} {"ms":>9} {"GB/s":>8}')
for name, xs, ws in cases:
    for dtype, dn in ((torch.float16, 'fp16'), (torch.bfloat16, 'bf16')):
        x = torch.randn(*xs, dtype=dtype, device='cuda')
        w = torch.randn(*ws, dtype=dtype, device='cuda')
        b = torch.zeros(ws[0], dtype=dtype, device='cuda')
        ms = bench(lambda: torch.nn.functional.linear(x, w, b))
        traffic = (ws[0] * ws[1] + xs[0] * xs[1] + ws[0]) * x.element_size()
        print(f'{name:>24} {dn:>7} {ms:>9.4f} {traffic/(ms/1e3)/1e9:>8.1f}')
