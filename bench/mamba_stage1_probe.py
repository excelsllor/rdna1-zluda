"""Verify: forcing num_stages=1 on mamba kernels makes bmm/chunk_scan numerically correct."""
import torch
import triton
from einops import rearrange

DEV = "cuda"
torch.manual_seed(0)


def cb_ref(C, B, chunk):
    Cc = rearrange(C, "b (c l) g n -> b c l g n", l=chunk)
    Bc = rearrange(B, "b (c s) g n -> b c s g n", s=chunk)
    return torch.einsum("bclgn,bcsgn->bcgls", Cc, Bc)


def force_stage1(autotuner):
    autotuner.configs = [triton.Config(c.kwargs, num_warps=c.num_warps, num_stages=1)
                         for c in autotuner.configs]
    autotuner.cache.clear()


def main():
    import mamba_ssm.ops.triton.ssd_bmm as bmm
    import mamba_ssm.ops.triton.ssd_chunk_scan as cs

    force_stage1(bmm._bmm_chunk_fwd_kernel)
    force_stage1(cs._chunk_scan_fwd_kernel)

    # bmm numerics
    for dtype in (torch.float32, torch.float16):
        for G, N, CH in ((1, 16, 64), (2, 16, 64), (1, 32, 64)):
            C = torch.randn(2, 128, G, N, device=DEV, dtype=dtype)
            B = torch.randn(2, 128, G, N, device=DEV, dtype=dtype)
            out = bmm._bmm_chunk_fwd(C, B, CH)
            torch.cuda.synchronize()
            d = (out.float() - cb_ref(C.float(), B.float(), CH)).abs()
            print(f"bmm {str(dtype)[6:]:7s} G{G} N{N}: max={d.max().item():.3e}")

    # chunk_scan numerics
    from mamba_ssm.ops.triton.ssd_chunk_scan import chunk_scan, chunk_scan_ref
    for dtype in (torch.float32, torch.float16):
        B_, T, H, P, G, N, CH = 2, 128, 8, 16, 2, 16, 64
        x = torch.randn(B_, T, H, P, device=DEV, dtype=dtype)
        Bt = torch.randn(B_, T, G, N, device=DEV, dtype=dtype)
        Ct = torch.randn(B_, T, G, N, device=DEV, dtype=dtype)
        dt = torch.nn.functional.softplus(torch.randn(B_, H, 2, CH, device=DEV, dtype=torch.float32) * 0.1)
        A = -torch.rand(H, device=DEV, dtype=torch.float32) - 0.1
        dA = torch.cumsum(dt * A[None, :, None, None], dim=-1).contiguous()
        st = torch.randn(B_, 2, H, P, N, device=DEV, dtype=torch.float32)
        ref = chunk_scan_ref(Bt.float(), Ct.float(), x.float(), dt, dA, st)
        y = chunk_scan(Bt, Ct, x, dt, dA, st)
        torch.cuda.synchronize()
        d = (y.float() - ref.float()).abs()
        print(f"chunk_scan {str(dtype)[6:]:7s}: max={d.max().item():.3e} mean={d.mean().item():.3e} "
              f"nan={bool(torch.isnan(y).any().item())}")


if __name__ == "__main__":
    main()
    print("DONE")
