import torch

torch.manual_seed(0)
print(f'{"shape":>18} {"dtype":>7} {"max_abs_err":>12} {"rel_fro":>10} {"verdict":>8}')

cases = [((4096, 4096, 4096), torch.bfloat16), ((2048, 2048, 2048), torch.bfloat16),
         ((1024, 4096, 4096), torch.bfloat16), ((4096, 1, 4096), torch.bfloat16),
         ((4096, 4096, 4096), torch.float16), ((4096, 1, 4096), torch.float16)]

for shape, dtype in cases:
    m, n, k = shape
    a = torch.randn(m, k, dtype=dtype, device='cuda')
    b = torch.randn(k, n, dtype=dtype, device='cuda')
    c = a @ b
    torch.cuda.synchronize()
    ref = a.cpu().double() @ b.cpu().double()
    got = c.cpu().double()
    max_abs = (got - ref).abs().max().item()
    rel = ((got - ref).norm() / ref.norm()).item()
    # bf16/fp16 has ~3 significant decimal digits -> rel error of order 1e-2 is expected
    verdict = 'OK' if rel < 3e-2 else ('SUSPECT' if rel < 1e-1 else 'WRONG')
    print(f'{str(shape):>18} {str(dtype).replace("torch.",""):>7} {max_abs:>12.4f} {rel:>10.2e} {verdict:>8}')
