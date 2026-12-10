#!/usr/bin/env python3
"""Q4_K codec: decode only the code fields, re-pack only the code fields.

Block (144 B, 256 values), exactly as ggml-quants.c:

    off  0  : d     fp16   super-block scale
    off  2  : dmin  fp16   super-block min
    off  4  : scales[12]   8 x 6-bit scale + 8 x 6-bit min, packed
    off 16  : qs[128]      4 chunks of 32 B; chunk c, byte b:
                             low  nibble -> value 64c +     b
                             high nibble -> value 64c + 32 + b
    value j of sub-block s (=j//32):  w = d*sc[s]*q - dmin*m[s],  q in 0..15

get_scale_min_k4 (ggml-quants.c:889):
    j<4 : sc[j] = q[j]   & 63, m[j] = q[j+4] & 63
    j>=4: sc[j] = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4)
          m[j]  = (q[j+4] >>  4) | ((q[j]   >> 6) << 4)
"""
import numpy as np

QK_K = 256
BLK = 144
META = 16
QS = 128
NSB = 8          # 32-value sub-blocks per super-block


def _unpack_scales(scales):
    """(n, 12) uint8 -> (n, 8) sc, (n, 8) m  (uint8, 0..63)."""
    q = scales
    n = q.shape[0]
    sc = np.zeros((n, NSB), dtype=np.uint8)
    m = np.zeros((n, NSB), dtype=np.uint8)
    for j in range(4):
        sc[:, j] = q[:, j] & 63
        m[:, j] = q[:, j + 4] & 63
    for j in range(4, 8):
        sc[:, j] = (q[:, j + 4] & 0xF) | ((q[:, j - 4] >> 6) << 4)
        m[:, j] = (q[:, j + 4] >> 4) | ((q[:, j] >> 6) << 4)
    return sc, m


def _pack_scales(sc, m):
    raise NotImplementedError("scale fields are never rewritten by this tool")


class Q4K:
    """Code view of one Q4_K tensor with shape (nrows, k), k % 256 == 0."""

    def __init__(self, raw, nrows, k):
        assert k % QK_K == 0
        assert len(raw) == nrows * (k // QK_K) * BLK, (len(raw), nrows, k)
        self.nrows = nrows
        self.k = k
        self.nkb = k // QK_K
        self.raw = np.frombuffer(raw, dtype=np.uint8).reshape(nrows * self.nkb, BLK)
        self.d = self.raw[:, 0:2].copy().view(np.float16).reshape(-1).astype(np.float32)
        self.dmin = self.raw[:, 2:4].copy().view(np.float16).reshape(-1).astype(np.float32)
        sc, m = _unpack_scales(self.raw[:, 4:16].copy())
        self.sc = sc.astype(np.float32)          # (nblk, 8)
        self.m = m.astype(np.float32)
        # codes (nblk, 256) uint8
        qs = self.raw[:, META:].reshape(-1, 4, 32)
        codes = np.empty((qs.shape[0], 4, 2, 32), dtype=np.uint8)
        codes[:, :, 0, :] = qs & 0x0F
        codes[:, :, 1, :] = qs >> 4
        # (nblk, 256) -> (nrows, k): a super-block's 256 values are contiguous in a row
        self.codes = np.ascontiguousarray(codes.reshape(qs.shape[0], QK_K)).reshape(nrows, k)

    # -- dequantisation ------------------------------------------------------
    def dequant(self):
        """(nrows, k) float32, the same arithmetic as dequantize_row_q4_K."""
        nb = self.nrows * self.nkb
        eff_d = self.d[:, None] * self.sc            # (nb, 8)
        eff_m = self.dmin[:, None] * self.m
        w = self.codes.astype(np.float32).reshape(nb, NSB, 32)
        w = w * eff_d[:, :, None] - eff_m[:, :, None]
        return w.reshape(self.nrows, self.k)

    def eff_scale(self):
        """(nrows, k) float32 step size of a +-1 code move, per element."""
        nb = self.nrows * self.nkb
        eff_d = self.d[:, None] * self.sc
        return np.repeat(eff_d, 32, axis=1).reshape(self.nrows, self.k)

    # -- re-packing ----------------------------------------------------------
    def encode_codes(self):
        """Full block payload with the (possibly modified) codes.
        Only bytes 16..143 of each 144-byte block are touched."""
        out = self.raw.copy()
        c = self.codes.reshape(-1, 4, 2, 32)
        packed = (c[:, :, 0, :] & 0x0F) | ((c[:, :, 1, :] & 0x0F) << 4)   # (nb, 4, 32)
        for ch in range(4):
            out[:, META + 32 * ch: META + 32 * (ch + 1)] = packed[:, ch, :]
        return out.tobytes()

    # -- helpers -------------------------------------------------------------
    def code_byte_mask(self):
        """Boolean (nrows*nkb*144,) mask of the bytes that hold codes."""
        mask = np.zeros((self.nrows * self.nkb, BLK), dtype=bool)
        mask[:, META:] = True
        return mask.reshape(-1)


def decode_tensor(raw, nrows, k):
    return Q4K(raw, nrows, k)


def dequant_q80(raw, nrows, k):
    """Q8_0 -> float32 (nrows, k).  Block = 34 B: fp16 d + 32 int8."""
    assert k % 32 == 0
    nb = nrows * k // 32
    b = np.frombuffer(raw, dtype=np.uint8, count=nb * 34).reshape(nb, 34)
    d = b[:, 0:2].copy().view(np.float16).reshape(-1).astype(np.float32)
    q = b[:, 2:].copy().view(np.int8).astype(np.float32)
    return (q * d[:, None]).reshape(nrows, k)


def dequant_f16(raw, nrows, k):
    return np.frombuffer(raw, dtype=np.float16, count=nrows * k).reshape(nrows, k).astype(np.float32)
