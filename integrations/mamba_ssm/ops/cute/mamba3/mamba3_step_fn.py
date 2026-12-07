"""CUTE `mamba3_step_fn` replacement backed by the pure-Triton SISO step kernel.

FLA's decode path (``fla/layers/mamba3.py::step``) expects the CUTLASS/cute
step kernel from ``mamba_ssm.ops.cute.mamba3.mamba3_step_fn``.  We do not ship
that (it needs CUTLASS DSL / sm90 features), but the upstream repository also
contains a pointer-based Triton step kernel.  This adapter maps the cute
contract onto it.

Contract taken from FLA (verified against ``fla/layers/mamba3.py`` lines ~355-430):

  * ``B``/``C`` are already rotated by ``apply_rotary_qk_inference_fwd`` and
    already include the C_bias/B_bias contributions, so the step kernel must
    not rotate them again (we pass zero angles and zero biases).
  * ``A`` and ``DT`` are the per-head decay and discretised dt; the kernel wants
    ``ADT = A * DT`` (same product the prefill kernel uses).
  * ``trap`` is already sigmoid-ed by FLA; the kernel gets ``TRAP_IS_SIGMOIDED``.
  * ``ssm_state`` must be updated in place, everything else is recomputed by FLA.
  * SISO only: ``xpj``/``zpj``/``outproj`` are the identity "ones" tensors and
    are ignored.
"""

from __future__ import annotations

from typing import Optional

import torch

from mamba_ssm.ops.triton.mamba3.mamba3_siso_step import mamba3_siso_step


def mamba3_step_fn(
    ssm_state: torch.Tensor,
    k_state: torch.Tensor,
    v_state: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: Optional[torch.Tensor],
    x: torch.Tensor,
    DT: torch.Tensor,
    trap: torch.Tensor,
    xpj: Optional[torch.Tensor],
    outproj: Optional[torch.Tensor] = None,
    state_out: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    z: Optional[torch.Tensor] = None,
    zproj: Optional[torch.Tensor] = None,
    tile_D: int = 64,
    num_warps: int = 4,
):
    device = x.device
    batch, nheads, headdim_v = x.shape
    headdim_qk = ssm_state.shape[-1]

    # FLA keeps the rank dimension on B/C/k_state (layout (b, r, h, dim)); SISO has r=1.
    if B.dim() == 4:
        B = B.squeeze(1)
    if C.dim() == 4:
        C = C.squeeze(1)
    k_prev = k_state.squeeze(1) if k_state.dim() == 4 else k_state
    k_prev = k_prev.expand(batch, nheads, headdim_qk) if k_prev.shape[0] != batch else k_prev

    DT = DT.reshape(batch, nheads).to(torch.float32)
    ADT = (A.reshape(batch, nheads).to(torch.float32) * DT) if A is not None else DT
    trap = trap.reshape(batch, nheads).to(torch.float32)

    # Zero rotation inputs: B/C arrive already rotated.
    angles_dim = max(2, headdim_qk // 2)
    zeros_angles = torch.zeros(batch, nheads, angles_dim, device=device, dtype=torch.float32)
    zeros_bias = torch.zeros(nheads, headdim_qk, device=device, dtype=x.dtype)
    zeros_angle_state = torch.zeros(batch, nheads, angles_dim, device=device, dtype=torch.float32)

    o, states = mamba3_siso_step(
        Q=C,
        K=B,
        V=x,
        ADT=ADT,
        DT=DT,
        Trap=trap,
        Q_bias=zeros_bias,
        K_bias=zeros_bias,
        Angles=zeros_angles,
        D=D,
        Z=z,
        Input_States=(zeros_angle_state, ssm_state, k_prev, v_state),
        trap_is_sigmoided=True,
    )
    # states = [angle, ssm, k, v]; FLA only reads ssm_state back (in place),
    # k_state/v_state are overwritten by the layer with the current B/x.
    ssm_state.copy_(states[1])

    if out is not None:
        if out.dim() == 4:
            out[:, 0].copy_(o)
        elif out.shape == o.shape:
            out.copy_(o)
        else:
            raise RuntimeError(f"mamba3_step_fn: unsupported out shape {tuple(out.shape)} vs {tuple(o.shape)}")
    if state_out is not None:
        # Not used by FLA today; expose the kernel's updated states for completeness.
        state_out[0].copy_(states[0])
        state_out[1].copy_(states[1])
        state_out[2].copy_(states[2])
    return o
