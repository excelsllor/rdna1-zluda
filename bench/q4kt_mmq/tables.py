#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tables.py -- LDS / occupancy arithmetic of the tiling options + the fp16
accumulator precision experiment (variant b).  Pure CPU, no GPU."""
import numpy as np


def tiling_table():
    print("\nLDS budget and occupancy per tiling option (64 KB LDS/CU, 40 CU,")
    print("20 waves/SIMD ceiling, blocks of 32*NW threads):")
    print("%-22s %6s %6s %7s %8s %9s %9s" %
          ("option", "VGPRir", "LDS_B", "LDS_x2", "blk/CU", "w/CU max", "instr/grp"))
    opts = [(128, 8, 256, 1), (128, 16, 256, 1), (128, 16, 128, 1),
            (128, 32, 256, 1), (128, 16, 64, 1), (256, 16, 256, 1),
            (128, 8, 256, 2), (128, 32, 128, 1)]
    for N_TILE, M_TILE, K_TILE, R in opts:
        lds = M_TILE * K_TILE * 2 + M_TILE * (K_TILE // 32) * 4
        vgpr = 2 * R * M_TILE + 10 * R + 6          # IR-level lower bound
        blk = min(16, 65536 // lds)
        blkd = min(16, 65536 // (2 * lds))
        wcu = min(40, blk * (N_TILE // 32))
        instr = 32 + 4 + 3 + (32 + 10) / M_TILE     # per 32 weights x 1 token
        print("%-22s %6d %6d %7d %8d %9d %9.1f  (%d blk/CU double-buffered -> %d w/CU)"
              % ("N%d M%d K%d R%d" % (N_TILE, M_TILE, K_TILE, R), vgpr, lds, 2 * lds,
                 blk, wcu, instr, blkd, min(40, blkd * (N_TILE // 32))))

    print("\nblocks of work = ceil(N/N_TILE) * ceil(M/M_TILE); full = ~200 blocks")
    print("(40 CU x 5 blocks/CU), below that split-K pays for itself:")
    shapes = [(2048, 2048, "attn_q/o"), (16384, 2048, "ffn_gate/up"),
              (2048, 16384, "ffn_down"), (256000, 2048, "lm_head")]
    for N, K, name in shapes:
        line = "  %-12s N=%6d K=%5d :" % (name, N, K)
        for Mm in (16, 32, 64, 128, 256, 512):
            line += "  M%d:%d" % (Mm, ((N + 127) // 128) * ((Mm + 15) // 16))
        print(line)


def fp16_acc_precision():
    """variant (b) precision: (a) fp32 acc (shipped), (b1) fp16 acc over the whole
    K, (b2) fp16 per 32-value segment with an fp32 carry (what the deferred-
    dequant MMQ structure actually allows).  Random int4-like weights."""
    print("\nfp16-accumulator (variant b) precision, random int4 weights:")
    rng = np.random.default_rng(3)
    for K in (2048, 16384):
        M, N = 8, 64
        x = rng.standard_normal((M, K))
        w = rng.integers(0, 16, size=(N, K)).astype(np.float64) * 0.01
        ref = x @ w.T
        xh = x.astype(np.float16).astype(np.float64)
        a = xh @ w.T
        acc1 = np.zeros((M, N), dtype=np.float16)
        acc2 = np.zeros((M, N))
        for k in range(0, K, 32):
            seg = (xh[:, k:k + 32] @ w[:, k:k + 32].T).astype(np.float16)
            acc1 = (acc1 + seg).astype(np.float16)
            acc2 += seg.astype(np.float64)
        print("  K=%-5d rel_fro: (a) fp32 acc %.2e | (b1) fp16 whole-K %.2e | "
              "(b2) fp16 x32 + fp32 carry %.2e"
              % (K, np.linalg.norm(a - ref) / np.linalg.norm(ref),
                 np.linalg.norm(acc1 - ref) / np.linalg.norm(ref),
                 np.linalg.norm(acc2 - ref) / np.linalg.norm(ref)))


if __name__ == "__main__":
    fp16_acc_precision()
    tiling_table()
