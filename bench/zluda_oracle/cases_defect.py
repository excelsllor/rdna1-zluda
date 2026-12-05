# -*- coding: utf-8 -*-
"""The "deliberately broken kernel copy" the oracle must catch.

A copy of the Q4_K decode lane with one silent defect: the low and high nibbles
of each qs byte are swapped, i.e. value k in the upper half of a 64-value chunk
reads the low nibble and vice versa.  Every value stays in range, the output
still looks like a dequantised matrix, and no exception is raised - exactly the
kind of quiet mistake a translation layer can introduce.

Used by `oracle.py --defect`; a correct oracle has to exit 2 on it.
"""
import numpy as np
import torch
import triton
import triton.language as tl

import cases
from cases import BLK, QK_K, _q4k_world


@triton.jit
def _decode_lane_buggy(blk_ptr, base, k, pos, c, s):
    byte = tl.load(blk_ptr + base + 16 + c * 32 + (pos & 31)).to(tl.int32)
    nib = tl.where(pos < 32, byte >> 4, byte & 0xF)          # <-- defect
    qs = tl.load(blk_ptr + base + 4 + s).to(tl.int32)
    q4 = tl.load(blk_ptr + base + 8 + s).to(tl.int32)
    qi = tl.load(blk_ptr + base + 4 + tl.maximum(s - 4, 0)).to(tl.int32)
    sc = tl.where(s < 4, qs & 0x3F, (q4 & 0x0F) | ((qi >> 6) << 4))
    mn = tl.where(s < 4, q4 & 0x3F, (q4 >> 4) | ((qs >> 6) << 4))
    p16 = blk_ptr.to(tl.pointer_type(tl.uint16))
    d = tl.load(p16 + (base >> 1)).to(tl.float16, bitcast=True).to(tl.float32)
    dmin = tl.load(p16 + (base >> 1) + 1).to(tl.float16, bitcast=True).to(tl.float32)
    return d * sc.to(tl.float32) * nib.to(tl.float32) - dmin * mn.to(tl.float32)


@triton.jit
def _k_dequant_buggy(blk_ptr, out_ptr, nkb, nrows):
    pid = tl.program_id(0)
    row = pid // nkb
    kb = pid % nkb
    k = tl.arange(0, 256)
    w = _decode_lane_buggy(blk_ptr, (row * nkb + kb) * 144, k, k % 64, k // 64, k // 32)
    tl.store(out_ptr + (row * nkb + kb) * 256 + k, w)


def case_dequant_defect(world):
    rng = np.random.default_rng(1234 + world)
    nrows, nkb = cases.Q4K_SHAPE
    raw, _ = _q4k_world(rng, nrows, nkb, ["random", "zeros", "range_edges"][world % 3])
    blk = torch.tensor(np.frombuffer(raw, np.uint8).copy(), device="cuda")
    out = torch.empty(nrows * nkb * QK_K, device="cuda", dtype=torch.float32)
    _k_dequant_buggy[(nrows * nkb,)](blk, out, nkb, nrows)
    return "dequant_q4k", out.cpu().numpy().reshape(nrows, nkb * QK_K), cases._ref_decode(raw, nrows, nkb)


CASES = {"dequant": case_dequant_defect}
WORLDS = {"dequant": 3}


