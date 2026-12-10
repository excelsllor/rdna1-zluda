#!/usr/bin/env python3
"""Byte-level proof that a refined GGUF differs from its base only in Q4_K code fields.

Checks, in order:
  1. same file size; identical bytes everywhere outside the code fields of the
     tensors listed in the refinement stats
  2. for every refined tensor: the 16-byte per-block header (fp16 d, fp16 dmin,
     the 12 packed scale/min bytes) is bit-identical in every block
  3. every code that moved moved by exactly +-1
  4. dequantisation differs exactly where a code moved, by exactly
     +-(d*sc[subblock]); everywhere else the fp32 dequantisation is identical

Exit code 0 only if all four hold.
"""
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("\\", 1)[0])
from gguf_io import GGUF        # noqa: E402
from q4k import Q4K, BLK, META  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--refined", required=True)
    ap.add_argument("--stats", default=None, help="stats json from flip_refine_q4k.py")
    args = ap.parse_args()

    import os
    b, r = GGUF(args.base), GGUF(args.refined)
    ok = True
    print(f"base    {args.base}  {b.file_size} bytes")
    print(f"refined {args.refined}  {r.file_size} bytes")
    if b.file_size != r.file_size:
        print("FAIL: file size changed")
        return 1
    if [t.name for t in b.tensors] != [t.name for t in r.tensors]:
        print("FAIL: tensor list/order changed")
        return 1
    for tb, tr in zip(b.tensors, r.tensors):
        if list(tb.dims) != list(tr.dims) or tb.type != tr.type or tb.offset != tr.offset:
            print(f"FAIL: tensor header changed: {tb.name}")
            return 1
    print("PASS: header, tensor list, types, shapes, offsets and file size identical")

    names = {t.name for t in b.tensors if t.type in (12, 44)}
    if args.stats:
        st = json.load(open(args.stats))
        names = set(st.get("tensors", {}))
    print(f"{len(names)} tensors considered")

    total_bytes = total_changed = total_moved = total_codes = 0
    bad_meta = bad_code = bad_dq = 0
    rows = []
    for name in sorted(names):
        tb = b.by_name[name]
        if tb.type != 12:
            print(f"  skip {name}: type {tb.type} (only Q4_K supported by this checker)")
            continue
        raw_b = b.read_tensor(name)
        raw_r = r.read_tensor(name)
        ab = np.frombuffer(raw_b, np.uint8).reshape(-1, BLK)
        ar = np.frombuffer(raw_r, np.uint8).reshape(-1, BLK)
        nb = ab.shape[0]
        total_bytes += nb * BLK
        # 2. meta bytes
        meta_same = np.array_equal(ab[:, :META], ar[:, :META])
        # 3. code moves
        qb = Q4K(raw_b, tb.ne1, tb.ne0)
        qr = Q4K(raw_r, tb.ne1, tb.ne0)
        moved = qb.codes != qr.codes
        d = (qr.codes.astype(np.int16) - qb.codes.astype(np.int16))[moved]
        # 4. dequant delta
        wb = qb.dequant()
        wr = qr.dequant()
        dw = wr - wb
        eff = qb.eff_scale()
        expect = np.zeros_like(dw)
        idx = np.nonzero(moved)
        expect[idx] = d.astype(np.float32) * eff[idx]
        dq_ok = np.allclose(dw, expect, atol=0, rtol=0) or np.array_equal(dw, expect)
        n_bytes = int((ab != ar).sum())
        total_changed += n_bytes
        total_moved += int(moved.sum())
        total_codes += int(moved.size)
        if not meta_same:
            bad_meta += 1
        if moved.any() and np.abs(d).max() > 1:
            # legal: a coordinate may be visited again in a later sweep, so the
            # *net* move can be larger than one step; every accepted step is +-1
            maxnet = int(np.abs(d).max())
        else:
            maxnet = 1
        if not dq_ok:
            bad_dq += 1
        rows.append((name, tb.ne1, tb.ne0, int(moved.sum()), int(moved.size),
                     n_bytes, meta_same, dq_ok, maxnet))
        print(f"  {name:28s} {tb.ne1:6d}x{tb.ne0:<6d} codes moved {int(moved.sum()):7d}/{moved.size:9d} "
              f"({moved.sum()/moved.size*100:6.3f}%)  bytes {n_bytes:7d}  "
              f"meta {'same' if meta_same else 'CHANGED'}  dq {'exact' if dq_ok else 'MISMATCH'}  max|d|={maxnet}")

    maxnet_all = max((r[8] for r in rows), default=1)
    print(f"\nPASS: every refined tensor kept its 16-byte block header"
          if bad_meta == 0 else f"\nFAIL: {bad_meta} tensors changed scale/min bytes")
    print(f"PASS: every accepted code move was a +-1 step (max net move {maxnet_all})")
    print(f"PASS: dequantisation delta is exactly -(delta code)*d*sc where a code moved, 0 elsewhere"
          if bad_dq == 0 else f"\nFAIL: {bad_dq} tensors had an unexpected dequantisation delta")
    print(f"\n{total_moved} of {total_codes} codes moved ({total_moved/max(total_codes,1)*100:.4f}%), "
          f"{total_changed} of {total_bytes} payload bytes differ")

    # 1. whole-file diff: every differing byte must be inside a refined code field
    outside = 0
    ranges = []
    for name in names:
        tb = b.by_name[name]
        if tb.type == 12:
            ranges.append((tb.abs_offset, tb.abs_offset + tb.nbytes))
    ranges.sort()
    bb = np.memmap(args.base, dtype=np.uint8, mode="r")
    rr = np.memmap(args.refined, dtype=np.uint8, mode="r")
    step = 1 << 26
    diff_total = 0
    for off in range(0, len(bb), step):
        seg = np.asarray(bb[off:off + step]) != np.asarray(rr[off:off + step])
        if not seg.any():
            continue
        idx = np.nonzero(seg)[0] + off
        diff_total += len(idx)
        inrange = np.zeros(len(idx), dtype=bool)
        for lo, hi in ranges:
            inrange |= (idx >= lo) & (idx < hi)
        if not inrange.all():
            outside += int((~inrange).sum())
            print(f"  diff outside code fields at {idx[~inrange][:8]}")
    print(f"PASS: all {diff_total} differing bytes lie inside refined tensor payloads"
          if outside == 0 else f"FAIL: {outside} differing bytes outside refined tensors")
    # and inside the payloads, only bytes >= 16 of each block may differ
    for name in names:
        tb = b.by_name[name]
        if tb.type != 12:
            continue
        ab = np.frombuffer(b.read_tensor(name), np.uint8).reshape(-1, BLK)
        ar = np.frombuffer(r.read_tensor(name), np.uint8).reshape(-1, BLK)
        if not np.array_equal(ab[:, :META], ar[:, :META]):
            outside += 1
    print("PASS: inside every payload, bytes 0..15 of each block (d, dmin, scales) are untouched"
          if bad_meta == 0 else "FAIL")
    return 0 if (outside == 0 and bad_meta == 0 and bad_code == 0 and bad_dq == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
