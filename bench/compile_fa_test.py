"""ZLUDA test: Triton flash-attention + torch.compile.

Plain `torch.compile` with the Triton FA patch fails inside Inductor when it
tries to JIT its own Triton kernels (softmax reduction) on this stack. This test
wraps the Triton FA kernel in a `torch.library.custom_op`, which Inductor treats
as an opaque op, and compiles the rest of the model. It measures prefill/decode
and checks logits against the eager run.

Run under run-zluda.cmd:
    venv\\Scripts\\python.exe bench/compile_fa_test.py [--prefill 1024] [--decode 8]
"""

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.common import save_report  # noqa: E402

MODEL = str(Path(__file__).resolve().parents[1] / "models" / "Qwen2.5-0.5B-Instruct")
_orig_sdpa = F.scaled_dot_product_attention


@torch.library.custom_op("zluda::flash_attn_fwd", mutates_args=())
def _flash_attn_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                    causal: bool) -> torch.Tensor:
    from zluda_ops import flash_attention as fa

    return fa.flash_attn_func(q.contiguous(), k.contiguous(), v.contiguous(),
                              causal=bool(causal))


@_flash_attn_fwd.register_fake
def _(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool):
    return torch.empty_like(q)


def _sdpa_patch(query, key, value, attn_mask=None, dropout_p=0.0,
                is_causal=False, scale=None, enable_gqa=False):
    if (attn_mask is None and dropout_p == 0.0 and scale is None
            and query.is_cuda and query.dtype == torch.float16
            and query.shape[-1] == 64 and query.dim() == 4
            and key.shape[2] == query.shape[2]
            and int(query.shape[2]) % 128 == 0):
        return _flash_attn_fwd(query, key, value, bool(is_causal))
    with sdpa_kernel(SDPBackend.MATH):
        return _orig_sdpa(query, key, value, attn_mask=attn_mask,
                          dropout_p=dropout_p, is_causal=is_causal,
                          scale=scale, enable_gqa=enable_gqa)


def bench(fn, warmup=3, iters=8):
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefill", type=int, default=1024)
    parser.add_argument("--decode", type=int, default=8)
    parser.add_argument("--mode", default="default")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        print("CUDA/ZLUDA device is not available")
        return 1
    torch.cuda.set_per_process_memory_fraction(0.85)
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, low_cpu_mem_usage=True,
        dtype=torch.float16, attn_implementation="sdpa").eval().cuda()
    F.scaled_dot_product_attention = _sdpa_patch

    ids = torch.randint(0, model.config.vocab_size, (1, args.prefill),
                        device="cuda")
    with torch.no_grad():
        eager = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits

    def prefill(fn=model):
        return fn(input_ids=ids, use_cache=False, logits_to_keep=1)

    eager_ms = bench(prefill)
    print(f"eager prefill: {eager_ms:.1f} ms = {args.prefill / eager_ms * 1000:.0f} tok/s", flush=True)

    t0 = time.time()
    compiled = torch.compile(model, mode=args.mode, dynamic=False)
    with torch.no_grad():
        out = compiled(input_ids=ids, use_cache=False, logits_to_keep=1).logits
    torch.cuda.synchronize()
    compile_s = time.time() - t0
    err = float((out.float() - eager.float()).abs().max())
    try:
        comp_ms = bench(lambda: compiled(input_ids=ids, use_cache=False,
                                        logits_to_keep=1))
    except Exception as exc:  # noqa: BLE001
        print(f"compiled prefill FAIL: {type(exc).__name__}: {str(exc)[:160]}")
        return 1
    print(f"compile+first run: {compile_s:.1f} s; logits err vs eager: {err:.4f}",
          flush=True)
    print(f"compiled prefill: {comp_ms:.1f} ms = {args.prefill / comp_ms * 1000:.0f} tok/s",
          flush=True)
    save_report("compile_fa_test", {
        "prefill": args.prefill, "mode": args.mode,
        "eager_ms": eager_ms, "eager_tok_s": args.prefill / eager_ms * 1000,
        "compiled_ms": comp_ms, "compiled_tok_s": args.prefill / comp_ms * 1000,
        "compile_s": compile_s, "logits_err": err})
    return 0


if __name__ == "__main__":
    sys.exit(main())
