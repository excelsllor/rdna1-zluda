"""Validate the non-TMA port of mamba3_siso_fwd against the upstream torch reference.

The upstream reference implementations live in integrations/mamba_tests/test_mamba3_siso.py;
that module imports pytest, so a tiny stub is installed before loading it.
"""
import importlib.util
import sys
import time
import traceback
import types

ROOT = r"G:\zluda"
sys.path.insert(0, ROOT + r"\integrations")

import torch


def _install_pytest_stub():
    mod = types.ModuleType("pytest")

    class _Mark:
        def parametrize(self, *a, **k):
            def deco(fn):
                return fn
            return deco

        def skip(self, *a, **k):
            def deco(fn):
                return fn
            return deco

    mod.mark = _Mark()

    def _raises(*a, **k):
        import contextlib
        return contextlib.nullcontext()

    mod.raises = _raises
    sys.modules["pytest"] = mod


def load_ref_module():
    _install_pytest_stub()
    path = ROOT + r"\integrations\mamba_tests\test_mamba3_siso.py"
    spec = importlib.util.spec_from_file_location("m3ref", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def run_case(m3ref, combined, tag, B, T, NH, NHQK, HDQK, HDV, CH, DT, has_D=True, has_Z=True,
             input_states=False, varlen=False):
    torch.manual_seed(0)
    cu = None
    if varlen:
        cu = torch.tensor([0, T // 2, T], dtype=torch.int32, device="cuda")
    inp = m3ref.create_mamba3_siso_inputs(
        B, T, NH, NHQK, HDQK, HDV, DT, "cuda",
        has_D=has_D, has_Z=has_Z, has_input_states=input_states,
        cu_seqlens=cu, requires_grad=False,
    )
    D = inp["D"] if has_D else None
    Z = inp["Z"] if has_Z else None
    states = inp.get("Input_States") if input_states else None

    Out_ref, States_ref = m3ref.mamba3_siso_fwd_ref(
        inp["Q"], inp["K"], inp["V"], inp["ADT"], inp["DT"], inp["Trap"],
        inp["Q_bias"], inp["K_bias"], inp["Angles"], D, Z, states,
        chunk_size=CH, cu_seqlens=cu,
    )

    def call(ret_final=False):
        return combined(
            inp["Q"], inp["K"], inp["V"], inp["ADT"], inp["DT"], inp["Trap"],
            inp["Q_bias"], inp["K_bias"], inp["Angles"], D, Z, states,
            chunk_size=CH, return_final_states=ret_final, cu_seqlens=cu,
        )

    with torch.no_grad():
        out = call(True)
        if isinstance(out, tuple):
            Out = out[0]
            ker_states = out[1:]
        else:
            Out = out
            ker_states = None
        torch.cuda.synchronize()

        err = m3ref.relative_error(Out, Out_ref, name=f"Out[{tag}]")
        finite = bool(torch.isfinite(Out).all().item())
        dmax = (Out.float() - Out_ref.float()).abs().max().item()
        print(f"{tag}: finite={finite} rel_err={err:.3e} max_abs={dmax:.3e} "
              f"ref_absmean={Out_ref.float().abs().mean().item():.4f}")
        if ker_states is not None and States_ref is not None:
            names = ["Angle", "SSM", "K", "V"]
            for i, (name, ks) in enumerate(zip(names, ker_states)):
                rs = States_ref[i]
                if ks is None or rs is None:
                    print(f"  final_{name}: None")
                    continue
                e = m3ref.relative_error(ks, rs, name=f"final_{name}", angle=(name == "Angle"))
                print(f"  final_{name}: rel_err={e:.3e} finite={bool(torch.isfinite(ks).all().item())}")

        # timing (same call, warmed)
        for _ in range(3):
            call(False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            call(False)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / 10 * 1000
        print(f"{tag}: {ms:.2f} ms per call (T={T}, B={B}, NH={NH})")
    return Out, Out_ref


def main():
    m3ref = load_ref_module()
    from mamba_ssm.ops.triton.mamba3.mamba3_siso_combined import mamba3_siso_combined as combined
    print("combined imported OK")

    ok = 0
    for dtype in (torch.float16, torch.float32):
        for tag, kw in [
            ("fwd T=128 D+Z chunk64", dict(B=1, T=128, NH=4, NHQK=1, HDQK=64, HDV=64, CH=64)),
            ("fwd T=256 no-Z chunk64", dict(B=1, T=256, NH=4, NHQK=2, HDQK=64, HDV=64, CH=64, has_Z=False)),
            ("fwd T=65 tail chunk64", dict(B=1, T=65, NH=4, NHQK=1, HDQK=64, HDV=64, CH=64)),
            ("fwd varlen T=128", dict(B=1, T=128, NH=4, NHQK=1, HDQK=64, HDV=64, CH=64, varlen=True)),
        ]:
            label = f"{tag} {str(dtype).split('.')[-1]}"
            try:
                run_case(m3ref, combined, label, DT=dtype, **kw)
                ok += 1
            except Exception:
                print(f"{label}: FAIL")
                traceback.print_exc()
    print(f"SUMMARY ok={ok}")


if __name__ == "__main__":
    main()
    print("DONE")
