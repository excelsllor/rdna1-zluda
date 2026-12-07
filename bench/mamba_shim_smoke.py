"""Smoke test: mamba_ssm Triton shim imports + FLA fast-path detection."""
import os
import sys

sys.path.insert(0, r"G:\zluda\integrations")

import torch  # noqa: E402

print("torch", torch.__version__)

import mamba_ssm  # noqa: E402
from mamba_ssm.ops.triton.selective_state_update import selective_state_update  # noqa: E402
from mamba_ssm.ops.triton.ssd_combined import (  # noqa: E402
    mamba_chunk_scan_combined,
    mamba_split_conv1d_scan_combined,
)
from mamba_ssm.ops.triton.mamba3.mamba3_siso_combined import (  # noqa: E402
    mamba3_siso_combined,
)
from mamba_ssm.ops.triton.mamba3.mamba3_mimo_rotary_step import (  # noqa: E402
    apply_rotary_qk_inference_fwd,
)

print("mamba_ssm", mamba_ssm.__version__)
print("imports OK:", bool(mamba_chunk_scan_combined), bool(selective_state_update),
      bool(mamba3_siso_combined), bool(apply_rotary_qk_inference_fwd))

import fla.layers.mamba2 as m2  # noqa: E402
import fla.layers.mamba3 as m3  # noqa: E402

print("fla mamba2.is_fast_path_available =", m2.is_fast_path_available)
print("fla mamba2 kernels:", bool(m2.selective_state_update),
      bool(m2.mamba_chunk_scan_combined), bool(m2.mamba_split_conv1d_scan_combined))
print("fla mamba3.is_fast_path_available =", m3.is_fast_path_available)
print("fla mamba3 siso:", bool(m3.mamba3_siso_combined),
      "step:", bool(m3.mamba3_step_fn),
      "rotary:", bool(m3.apply_rotary_qk_inference_fwd))
print("SMOKE OK")
