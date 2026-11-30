#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""model.py -- per-tensor instruction count and "conditional time" for the four
gemma-2b forms, from the static per-group ISA counts of the four/five kernels.

Constants for gfx1010 (RX 5700 XT, Navi 10), as used by bench/qb/qb_var.cpp and
bench/rga_study/kd_parse.py:
  40 CU x 2 SIMD32 = 80 SIMD32, wave32, 1 issue slot per SIMD per cycle,
  clock 1.90 GHz  ->  80*32*1.9e9 = 4.864e12 lane-instructions/s
  (this is exactly the 9.75 TF fp32 / 2 flops per lane-FMA, and 19.5 TF packed
  fp16, i.e. the packed-fp16 rate is 2 lane-slots per instruction, only
  reachable with v_pk_* ops)
  bandwidth ceiling 421.0 GB/s (measured streaming read on this card)
bytes per tensor = N*K*4.5/8 (144 B per 256 weights for all four formats)
"""
import json

LANE_RATE = 80 * 32 * 1.9e9          # lane-instructions/s
LANE_RATE_PK16 = 2 * LANE_RATE       # if every instruction were v_pk_*f16
BWL = 421.0e9                        # bytes/s

# per 32-weight group, from isa_count2.py on the gfx1010 asm (hot loop);
# `w` = rate-weighted slots from isa_weighted.py (sensitivity only)
K = {
    "Q4_K row-major <4,4>": dict(valu=82.0, salu=6.8, vmem=7.5, smem=0.0, lds=0.0, tot=96.2, w=174.2,
                                 vgpr=34, sgpr=16, ldsb=1536, waves=20),
    "Q4_K-T":               dict(valu=87.9, salu=5.9, vmem=1.1, smem=1.1, lds=0.0, tot=96.0, w=208.0,
                                 vgpr=48, sgpr=84, ldsb=0, waves=9),
    "QB-66 row-major <4,4>": dict(valu=95.8, salu=4.0, vmem=4.2, smem=0.0, lds=0.0, tot=104.0, w=160.0,
                                  vgpr=71, sgpr=37, ldsb=64, waves=14),
    "QB-66-T c32 (new)":    dict(valu=81.5, salu=6.2, vmem=1.1, smem=1.1, lds=0.0, tot=90.0, w=199.0,
                                 vgpr=80, sgpr=102, ldsb=0, waves=7),
    "QB-66-T q4korder (new)": dict(valu=85.6, salu=6.2, vmem=1.1, smem=1.2, lds=0.0, tot=94.2, w=206.2,
                                   vgpr=46, sgpr=74, ldsb=0, waves=10),
    "QB-66-T f16 (new)":    dict(valu=89.5, salu=6.6, vmem=1.1, smem=1.1, lds=0.0, tot=98.4, w=154.4,
                                 vgpr=59, sgpr=48, ldsb=0, waves=16),
}

SHAPES = [
    ("lm_head 256000x2048", 256000, 2048),
    ("ffn_gate/up 16384x2048", 16384, 2048),
    ("ffn_down 2048x16384", 2048, 16384),
    ("attn_q 2048x2048", 2048, 2048),
]

# per-token gemma-2b (18 layers, hidden 2048, ffn 16384, vocab 256000; the
# embedding/lm_head is tied so it is one matvec per token)
LAYERS = 18
PER_LAYER = [
    ("attn_q", 2048, 2048), ("attn_k", 256, 2048), ("attn_v", 256, 2048),
    ("attn_output", 2048, 2048),
    ("ffn_gate", 16384, 2048), ("ffn_up", 16384, 2048), ("ffn_down", 2048, 16384),
]


def tensor_stats(name, N, Kdim, p):
    G = Kdim // 32
    lane = N * G * p["tot"]
    valu = N * G * p["valu"]
    byt = N * Kdim * 4.5 / 8
    t_alu = lane / LANE_RATE
    t_alu_w = N * G * p["w"] / LANE_RATE
    t_alu_valu = valu / LANE_RATE
    t_pk16 = lane / LANE_RATE_PK16
    t_mem = byt / BWL
    return dict(name=name, N=N, K=Kdim, G=G, groups=N * G, lane=lane, valu=valu,
                mb=byt / 1e6, t_alu=t_alu, t_alu_w=t_alu_w, t_alu_valu=t_alu_valu,
                t_pk16=t_pk16, t_mem=t_mem, alu_frac=t_alu / t_mem,
                alu_frac_w=t_alu_w / t_mem)


def per_token(p):
    lane = 0
    mb = 0.0
    for _ in range(LAYERS):
        for _, N, Kd in PER_LAYER:
            lane += N * (Kd // 32) * p["tot"]
            mb += N * Kd * 4.5 / 8
    lane += 256000 * (2048 // 32) * p["tot"]
    mb += 256000 * 2048 * 4.5 / 8
    return lane, mb


def main():
    print("per-tensor instructions and conditional time "
          "(lane-instructions; t_alu = all instr at 1/lane/cycle = 4.864e12/s;"
          " t_mem = bytes/421 GB/s)\n")
    for kname, p in K.items():
        print("=" * 118)
        print("%s   per group: VALU %.1f SALU %.1f VMEM %.1f SMEM %.1f total %.1f  "
              "VGPR %d SGPR %d waves/SIMD %d/20"
              % (kname, p["valu"], p["salu"], p["vmem"], p["smem"], p["tot"],
                 p["vgpr"], p["sgpr"], p["waves"]))
        print("%-26s %10s %8s %12s %10s %10s %9s %9s %7s" %
              ("form", "groups", "MB", "instr(x1e6)", "t_alu us", "t_alu_w us", "t_mem us",
               "alu/mem", "alu_w/mem"))
        for name, N, Kd in SHAPES:
            s = tensor_stats(name, N, Kd, p)
            print("%-26s %10d %8.1f %12.1f %10.1f %10.1f %9.1f %9.2f %7.2f" %
                  (s["name"], s["groups"], s["mb"], s["lane"] / 1e6,
                   s["t_alu"] * 1e6, s["t_alu_w"] * 1e6, s["t_mem"] * 1e6,
                   s["alu_frac"], s["alu_frac_w"]))
        lane, mb = per_token(p)
        t_alu = lane / LANE_RATE
        t_mem = mb / BWL
        print("  per-token gemma-2b: %.2f GB, %.1f M lane-instr = %.0f us ALU (naive) = %.0f us "
              "(rate-weighted); memory %.0f us -> %.2fx / %.2fx; roofline %.0f tok/s (mem), "
              "%.0f tok/s (ALU naive)"
              % (mb / 1e9, lane / 1e6, t_alu * 1e6, lane * p["w"] / p["tot"] / LANE_RATE * 1e6,
                 t_mem * 1e6, t_alu / t_mem, (lane * p["w"] / p["tot"] / LANE_RATE) / t_mem,
                 1.0 / t_mem, 1.0 / t_alu))

    print("\n" + "=" * 118)
    print("ffn_down 2048x16384 (512 groups/row, the instruction-dominated shape):")
    for kname, p in K.items():
        s = tensor_stats("", 2048, 16384, p)
        print("  %-26s %7.1f M lane-instr  t_alu %6.1f us  t_mem %6.1f us  alu/mem %.2f" %
              (kname, s["lane"] / 1e6, s["t_alu"] * 1e6, s["t_mem"] * 1e6, s["alu_frac"]))
    json.dump({k: v for k, v in K.items()}, open("model_isa.json", "w"), indent=2)


if __name__ == "__main__":
    main()
