import sys, time, types, torch
sys.path.insert(0, r'D:\ComfiV2\ComfyUI\custom_nodes\ComfyUI-GGUF')
import gguf, dequant as dq
path = r'D:\ComfyUI\models\unet\Wan2_2-TI2V-5B-Turbo-Q4_K_M.gguf'
r = gguf.GGUFReader(path)
best = None
for t in r.tensors:
    if len(t.shape) == 2 and t.tensor_type in dq.dequantize_functions:
        n = 1
        for d in t.shape: n *= int(d)
        if best is None or n > best[0]: best = (n, t)
n, t = best
data_cpu = torch.from_numpy(t.data).clone()
def mk(d):
    return types.SimpleNamespace(data=d, tensor_type=t.tensor_type, tensor_shape=torch.Size(t.shape), shape=torch.Size(t.shape))
for label, dev in (('CPU', 'cpu'), ('GPU', 'cuda')):
    d = data_cpu.to(dev)
    f = mk(d)
    w = dq.dequantize_tensor(f, torch.float16)
    if dev == 'cuda': torch.cuda.synchronize()
    t0 = time.perf_counter(); w = dq.dequantize_tensor(f, torch.float16)
    if dev == 'cuda': torch.cuda.synchronize()
    el = time.perf_counter() - t0
    print(f'{label}: {el*1e3:7.1f} ms  ({w.numel()*w.element_size()/1e9/el:.2f} GB/s of output)  out dtype {w.dtype} device {w.device}')
