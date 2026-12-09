import torch, time, importlib.util
spec = importlib.util.spec_from_file_location("attention_chunked", r"D:\ComfiV2\bench\attention_chunked.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
torch.manual_seed(0)
bh, n, d = 8, 8192, 128
q = torch.randn(bh,n,d,device='cuda',dtype=torch.float16); k = torch.randn(bh,n,d,device='cuda',dtype=torch.float16); v = torch.randn(bh,n,d,device='cuda',dtype=torch.float16)
scale = d**-0.5
for cq, ck in ((1024,2048),(512,2048),(512,4096),(256,4096),(256,8192),(128,8192),(2048,2048)):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    t0=time.perf_counter(); m._chunked(q,k,v,scale,cq,ck,None); torch.cuda.synchronize(); t=time.perf_counter()-t0
    print(f'{cq:5d}x{ck:5d}: {t*1e3:7.1f} ms  peak {torch.cuda.max_memory_allocated()/1e9:5.2f} GB')
