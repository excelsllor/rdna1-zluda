import sys, time, types, torch
sys.path.insert(0, r'D:\ComfiV2\ComfyUI\custom_nodes\ComfyUI-GGUF')
import gguf
import dequant as dq

path = r'D:\ComfyUI\models\unet\Wan2_2-TI2V-5B-Turbo-Q4_K_M.gguf'
r = gguf.GGUFReader(path)
best = None
for t in r.tensors:
    if len(t.shape) == 2 and t.tensor_type in dq.dequantize_functions:
        n = 1
        for d in t.shape: n *= d
        if best is None or n > best[0]: best = (n, t)
n, t = best
print(f'tensor {t.name} shape {list(t.shape)} type {t.tensor_type.name} elements {n/1e6:.1f}M')

data = torch.from_numpy(t.data)
fake = types.SimpleNamespace(data=data, tensor_type=t.tensor_type, tensor_shape=torch.Size(t.shape), shape=torch.Size(t.shape))

for dt in (torch.float16,):
    w = dq.dequantize_tensor(fake, dt)
    t0 = time.perf_counter(); w = dq.dequantize_tensor(fake, dt); torch.cuda.synchronize() if torch.cuda.is_available() else None
    el = time.perf_counter() - t0
    src_gb = data.numel()*data.element_size()/1e9
    out_gb = w.numel()*w.element_size()/1e9
    print(f'dequant {dt}: {el*1e3:.0f} ms  src {src_gb:.2f} GB -> out {out_gb:.2f} GB  ({out_gb/el:.2f} GB/s of output)')
print('threads:', torch.get_num_threads())
