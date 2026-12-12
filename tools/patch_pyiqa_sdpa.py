"""Patch pyiqa to use the math SDPA backend on ZLUDA/ROCm.

PyTorch's memory-efficient attention backend ("cutlass" fmha kernels) is
compiled for sm80/sm90 and fails to launch on ZLUDA's gfx1010 target with
`CUDA error: unspecified launch failure` after printing

    FATAL: kernel `fmha_cutlassF_f32_aligned_64x64_rf_sm80` is for sm80-sm100 ...

which breaks every pyiqa metric that uses scaled_dot_product_attention
(CLIP-IQA, MANIQA, ...).  Wrapping pyiqa's metric call in a scoped
`sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False)`
makes those metrics run on the composed math backend instead.

The patch is idempotent, keeps a `.bak_sdpa` backup and can be reverted.
"""

import argparse
import shutil
import sys
from pathlib import Path

IMPORT_ANCHOR = "import torch\n"
CONTEXT_OLD = """        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True):
            with torch.set_grad_enabled(self.as_loss):"""
CONTEXT_NEW = """        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True):
            # ZLUDA: PyTorch's mem-efficient attention kernels are built for
            # sm80+ and do not launch on this GPU; force the math backend for
            # metrics that use scaled_dot_product_attention.
            sdp_ctx = torch.backends.cuda.sdp_kernel(
                enable_flash=False, enable_math=True, enable_mem_efficient=False
            )
            with sdp_ctx, torch.set_grad_enabled(self.as_loss):"""


def patch(target: Path, revert: bool = False, check: bool = False) -> int:
    backup = target.with_suffix(".py.bak_sdpa")
    text = target.read_text(encoding="utf-8")
    patched = "sdp_kernel(" in text and "ZLUDA: PyTorch's mem-efficient" in text
    if revert:
        if not backup.exists():
            print(f"no backup next to {target}")
            return 1
        shutil.copy2(backup, target)
        print(f"reverted {target}")
        return 0
    if check:
        print("patched" if patched else "not patched")
        return 0 if patched else 1
    if patched:
        print("already patched")
        return 0
    if text.count(CONTEXT_OLD) != 1:
        print(f"anchor count {text.count(CONTEXT_OLD)} != 1, aborting")
        return 1
    if not backup.exists():
        shutil.copy2(target, backup)
        print(f"backup: {backup}")
    target.write_text(text.replace(CONTEXT_OLD, CONTEXT_NEW), encoding="utf-8")
    print(f"patched {target}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pyiqa-dir",
        type=Path,
        help="pyiqa package directory (default: the one importable from this interpreter)",
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--revert", action="store_true")
    args = parser.parse_args()
    if args.pyiqa_dir is None:
        import pyiqa

        pyiqa_dir = Path(pyiqa.__file__).resolve().parent
    else:
        pyiqa_dir = args.pyiqa_dir
    target = pyiqa_dir / "models" / "inference_model.py"
    if not target.exists():
        print(f"missing {target}")
        return 1
    return patch(target, revert=args.revert, check=args.check)


if __name__ == "__main__":
    sys.exit(main())
