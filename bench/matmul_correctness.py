"""Silent-corruption sweep: torch fp16/bf16 matmul vs float64 CPU reference.

Targets the riskiest failure class reported by the third party: a library that
returns SUCCESS with wrong data (cuBLASLt f16 under ZLUDA). If torch's own
matmul/addmm/bmm/bmm paths are exact, the practical exposure is limited to code
that calls cuBLASLt directly (vLLM/transformers occasionally do).

Run under run-zluda.cmd; prints SUMMARY and saves
bench/results/matmul_correctness.json.
"""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REPO = Path(r"G:\zluda")
CASES = []
FAILS = []


def check(name, a, b, bias=None):
    ref = a.double().cpu() @ b.double().cpu()
    if bias is not None:
        ref = ref + bias.double().cpu().unsqueeze(0)
    out = (a @ b) if bias is None else torch.addmm(bias, a, b)
    torch.cuda.synchronize()
    got = out.double().cpu()
    denom = ref.abs().max().clamp(min=1e-6)
    rel = float((got - ref).abs().max() / denom)
    ok = rel < 5e-3
    row = {"case": name, "rel": round(rel, 6), "ok": ok,
           "shape": [list(a.shape), list(b.shape)]}
    CASES.append(row)
    if not ok:
        FAILS.append(name)
    print(row, flush=True)


def main():
    torch.manual_seed(0)
    shapes = [(64, 64, 64), (256, 1024, 256), (512, 512, 512),
              (1024, 1024, 1024), (2048, 2048, 2048), (8192, 1, 4096),
              (1, 8192, 4096)]
    for dt in (torch.float16, torch.bfloat16):
        tag = "fp16" if dt == torch.float16 else "bf16"
        for m, k, n in shapes:
            a = torch.randn(m, k, device="cuda", dtype=dt) * 0.1
            b = torch.randn(k, n, device="cuda", dtype=dt) * 0.1
            check(f"{tag}_mm_{m}x{k}x{n}", a, b)
        # bias epilogue (addmm) and batched
        a = torch.randn(256, 512, device="cuda", dtype=dt) * 0.1
        b = torch.randn(512, 512, device="cuda", dtype=dt) * 0.1
        bias = torch.randn(512, device="cuda", dtype=dt) * 0.1
        check(f"{tag}_addmm_256x512x512", a, b, bias)
        ab = torch.randn(4, 256, 256, device="cuda", dtype=dt) * 0.1
        bb = torch.randn(4, 256, 256, device="cuda", dtype=dt) * 0.1
        ref = torch.bmm(ab.double().cpu(), bb.double().cpu())
        outb = torch.bmm(ab, bb)
        torch.cuda.synchronize()
        rel = float((outb.double().cpu() - ref).abs().max() / ref.abs().max())
        CASES.append({"case": f"{tag}_bmm", "rel": round(rel, 6),
                      "ok": rel < 5e-3})
        print(CASES[-1], flush=True)
        if rel >= 5e-3:
            FAILS.append(f"{tag}_bmm")
    # fp32 sanity with TF32 disabled
    torch.backends.cuda.matmul.allow_tf32 = False
    a = torch.randn(1024, 1024, device="cuda")
    b = torch.randn(1024, 1024, device="cuda")
    ref = a.double().cpu() @ b.double().cpu()
    got = (a @ b).double().cpu()
    rel = float((got - ref).abs().max() / ref.abs().max())
    CASES.append({"case": "fp32_mm_1024", "rel": round(rel, 6),
                  "ok": rel < 1e-4})
    print(CASES[-1], flush=True)
    if rel >= 1e-4:
        FAILS.append("fp32_mm_1024")

    ok = not FAILS
    print(f"SUMMARY {'PASS' if ok else 'FAIL'}: {len(CASES) - len(FAILS)}/{len(CASES)} matmul cases exact", flush=True)
    report = {"cases": CASES, "fails": FAILS, "ok": ok}
    out = REPO / "bench" / "results" / "matmul_correctness.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("report:", out, flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
