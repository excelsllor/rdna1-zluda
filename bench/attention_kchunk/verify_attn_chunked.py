import torch, time, importlib.util
spec = importlib.util.spec_from_file_location("attention_chunked", r"D:\ComfiV2\bench\attention_chunked.py")
m = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(m)
except Exception as e:
    print("import error (expected outside ComfyUI):", e)
torch.manual_seed(0)
dev, dt = 'cuda', torch.float16
for (bh, n, d, cq, ck) in ((8, 2048, 128, 512, 2048), (8, 8192, 128, 512, 2048), (8, 8192, 128, 256, 4096)):
    q = torch.randn(bh, n, d, device=dev, dtype=dt); k = torch.randn(bh, n, d, device=dev, dtype=dt); v = torch.randn(bh, n, d, device=dev, dtype=dt)
    scale = d ** -0.5
    s = torch.matmul(q, k.transpose(1,2)) * scale
    ref = torch.matmul(s.softmax(-1).to(dt), v)
    del s
    torch.cuda.empty_cache()
    got = m._chunked(q, k, v, scale, cq, ck, None)
    d_ = (ref.float()-got.float()).abs().max().item()
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    t0=time.perf_counter(); m._chunked(q, k, v, scale, cq, ck, None); torch.cuda.synchronize(); t1=time.perf_counter()-t0
    print(f'bh={bh} n={n} d={d} chunk {cq}x{ck}: max|diff| {d_:.5f}  {t1*1e3:7.1f} ms  peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB')
