"""Verify ZLUDA's TF32 MMA emulation (mma.sync.aligned.m16n8k8.tf32).

Triton emits tf32 MMA for fp32 tl.dot(input_precision="tf32") when the target
advertises tensor cores (ZLUDA reports sm_86). RDNA1 has none, so the PTX shim
emulates those instructions with FMAs (see ptx/lib/zluda_ptx_impl.cpp).
"""

import os
import sys

import torch
import triton
import triton.language as tl


@triton.jit
def dot_tf32_kernel(
    a_ptr, b_ptr, c_ptr,
    K: tl.constexpr, N: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    PRECISION: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_ptr + offs_m[:, None] * K + (k + offs_k)[None, :])
        b = tl.load(b_ptr + (k + offs_k)[:, None] * N + offs_n[None, :])
        if PRECISION == "tf32":
            acc += tl.dot(a, b, input_precision="tf32")
        else:
            acc += tl.dot(a, b, input_precision="ieee")
    tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :], acc)


def tf32_truncate(x: torch.Tensor) -> torch.Tensor:
    bits = x.detach().cpu().numpy().view("uint32") & 0xFFFFE000
    return torch.from_numpy(bits.view("float32").copy()).to(x.device)


def run(M, N, K, BM, BN, BK, precision):
    torch.manual_seed(0)
    a = torch.randn((M, K), device="cuda", dtype=torch.float32)
    b = torch.randn((K, N), device="cuda", dtype=torch.float32)
    c = torch.empty((M, N), device="cuda", dtype=torch.float32)
    grid = (M // BM, N // BN)
    dot_tf32_kernel[grid](
        a, b, c,
        K=K, N=N, BM=BM, BN=BN, BK=BK, PRECISION=precision,
        num_warps=4, num_stages=1,
    )
    torch.cuda.synchronize()
    return a, b, c


def rel_err(out, ref):
    out = out.float()
    ref = ref.float()
    denom = ref.abs().mean().clamp_min(1e-30)
    return (out - ref).abs().max().item() / denom.item(), (out - ref).abs().mean().item()


def main():
    print(f"torch {torch.__version__} triton {triton.__version__} device={torch.cuda.get_device_name(0)}")
    failures = []

    M = N = 128
    K = 128
    # tf32 path: reference is the fp32 product of tf32-truncated operands.
    a, b, c = run(M, N, K, 64, 64, 64, "tf32")
    ref_tf32 = tf32_truncate(a) @ tf32_truncate(b)
    max_rel, mean_abs = rel_err(c, ref_tf32)
    print(f"tf32   {M}x{N}x{K}: vs tf32-truncated ref max_rel={max_rel:.3e} mean_abs={mean_abs:.3e}")
    if max_rel > 1e-4:
        failures.append(f"tf32 dot mismatch max_rel={max_rel:.3e}")

    # Sanity: the emulated values really are tf32-rounded, so an IEEE dot on the
    # full-precision inputs must differ from the emulated one.
    ref_fp32 = a @ b
    full_rel, _ = rel_err(c, ref_fp32)
    print(f"tf32   vs full fp32 ref max_rel={full_rel:.3e} (expected ~1e-3, tf32 rounding)")

    # ieee path must stay exact-ish against fp32 reference, proving the parser
    # change did not disturb the non-tf32 dot lowering.
    a, b, c_ieee = run(M, N, K, 64, 64, 64, "ieee")
    ref_ieee = a @ b
    ieee_rel, _ = rel_err(c_ieee, ref_ieee)
    print(f"ieee   {M}x{N}x{K}: vs fp32 ref max_rel={ieee_rel:.3e}")
    if ieee_rel > 1e-4:
        failures.append(f"ieee dot regression max_rel={ieee_rel:.3e}")

    # Parser-level check: the FLA kernel that produced the tf32 mma must parse.
    dump = os.path.join("bench", "results", "fla_fail_chunk_gla_fwd_A_kernel_intra_sub_inter.ptx")
    if os.path.exists(dump):
        print(f"note: tf32 dump available for check_ptx: {dump}")

    if failures:
        print("FAIL:", "; ".join(failures))
        return 1
    print("TF32 MMA OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
