#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Свод: время на тензор относительно Q4_K и tok/s для gemma-2b.

Байты тензоров (из kernel/results.md): lm_head 294.9 MB, ffn_gate+up 679.5 MB,
ffn_down 188.7 MB, attn_q/out 84.9 MB — это Q4_K-часть (1180 МиБ = 83% файла).
Для варианта с другим bpw байты масштабируются bpw/4.5.

T_rel = sum(b_i * bpw_v/4.5 / v_v) / sum(b_i / v_q4k)
tok/s = 1 / (0.42 + 0.58 * T_rel) * 143.7   (матвек Q4_K = 58% decode, 4.05/6.96 мс)
"""
import json

B = {"lm_head": 294.9, "ffn_gate/up": 679.5, "ffn_down": 188.7, "attn": 84.9}
QB4 = {"lm_head": 326.8, "ffn_gate/up": 317.3, "ffn_down": 338.3, "attn": 317.3}
BASE, SHARE, TPS = 143.7, 0.58, 6.96

# измерено в реплике, ГБ/с квантованных байт, лучший конфиг на форму
V = {
    "Q4_K (shipped)":      (4.5,   {"lm_head": 326.8, "ffn_gate/up": 317.3, "ffn_down": 338.3, "attn": 317.3}, "measured"),
    "RQ4 (baseline 5.0)":  (5.0,   {"lm_head": 359.3, "ffn_gate/up": 339.1, "ffn_down": 353.8, "attn": 339.1}, "measured"),
    "RQ4-S planar":        (4.5,   {"lm_head": 364.0, "ffn_gate/up": 319.9, "ffn_down": 357.5, "attn": 319.9}, "measured"),
    "RQ4-S interleaved":   (4.5,   {"lm_head": 355.4, "ffn_gate/up": 333.5, "ffn_down": 356.8, "attn": 333.5}, "measured"),
    "QB (int8 s,b)":       (4.625, {"lm_head": 359.1, "ffn_gate/up": 321.8, "ffn_down": 350.7, "attn": 321.8}, "measured"),
    "RQ4-T (transposed)":  (5.0,   {"lm_head": 377.9, "ffn_gate/up": 411.9, "ffn_down": 355.4, "attn": 377.9}, "measured"),
    "Q4K-Tp (probe)":      (4.5,   {"lm_head": 421.7, "ffn_gate/up": 419.4, "ffn_down": 367.2, "attn": 400.0}, "probe"),
    "Q4K-p (probe row)":   (4.5,   {"lm_head": 364.5, "ffn_gate/up": 345.7, "ffn_down": 359.1, "attn": 400.0}, "probe"),
    # не мерено на GPU — прогноз по числу потоков/байт (2 потока, <=18.5 Б/группу)
    "RQ4-H bfp6+5":        (4.375, {"lm_head": 358.0, "ffn_gate/up": 330.0, "ffn_down": 356.0, "attn": 330.0}, "est"),
    "RQ4-D delta d4":      (4.469, {"lm_head": 356.0, "ffn_gate/up": 325.0, "ffn_down": 355.0, "attn": 325.0}, "est"),
    "RQ4-LUT 16@1024":     (4.625, {"lm_head": 355.0, "ffn_gate/up": 322.0, "ffn_down": 352.0, "attn": 322.0}, "est"),
    "RQ3.5 / RQ4-B 30%":   (4.55,  {"lm_head": 355.0, "ffn_gate/up": 322.0, "ffn_down": 352.0, "attn": 322.0}, "est"),
    "RQ4-O INT3+out":      (4.0,   {"lm_head": 360.0, "ffn_gate/up": 320.0, "ffn_down": 356.0, "attn": 320.0}, "est"),
    "Q4_K transposed(est)": (4.5,  {"lm_head": 379.5, "ffn_gate/up": 383.0, "ffn_down": 348.8, "attn": 370.0}, "est*"),
}
REL = {  # rel_rmse на реальных весах: Qwen fp16 (абсолютная) / gemma (добавка к Q4_K)
    "Q4_K (shipped)":      (0.072, 0.0007, "INT4-пол на Qwen"),
    "RQ4 (baseline 5.0)":  (0.072, 0.001, "точный репак"),
    "RQ4-S planar":        (0.089, 0.119, "+23% к 4-бит"),
    "RQ4-S interleaved":   (0.089, 0.119, "+23% к 4-бит"),
    "QB (int8 s,b)":       (0.074, 0.016, "+1%"),
    "RQ4-T (transposed)":  (0.072, 0.001, "формат не меняется"),
    "Q4K-Tp (probe)":      (0.072, 0.0007, "формат не меняется"),
    "Q4K-p (probe row)":   (0.072, 0.0007, "формат не меняется"),
    "RQ4-H bfp6+5":        (0.083, 0.055, "+14% к 4-бит"),
    "RQ4-D delta d4":      (0.088, 0.075, "+22% к 4-бит"),
    "RQ4-LUT 16@1024":     (None,  0.068, "х5 хуже int8 при том же bpw"),
    "RQ3.5 / RQ4-B 30%":   (None,  0.078, "х2.8 к базе"),
    "RQ4-O INT3+out":      (0.150, 0.146, "х2.05 к 4-бит"),
    "Q4_K transposed(est)": (0.072, 0.0007, "формат не меняется"),
}

print(f"{'вариант':22s} {'bpw':>6} {'lm_head':>8} {'gate':>8} {'down':>8} "
      f"{'T_rel':>7} {'tok/s':>7} {'Δtok/s':>7} {'rel_Qwen':>9} {'rel_gemma':>9}")
rows = []
for name, (bpw, sp, kind) in V.items():
    t_v = sum(B[k] * bpw / 4.5 / sp[k] for k in B)
    t_q = sum(B[k] / QB4[k] for k in B)
    tr = t_v / t_q
    tps = BASE / (1.0 - SHARE + SHARE * tr)
    rq, rg, note = REL[name]
    rows.append((name, bpw, sp, tr, tps, rq, rg, kind, note))
    print(f"{name:22s} {bpw:6.3f} {sp['lm_head']:8.1f} {sp['ffn_gate/up']:8.1f} "
          f"{sp['ffn_down']:8.1f} {tr:7.3f} {tps:7.1f} {tps-BASE:+7.1f} "
          f"{('%.3f' % rq) if rq else '   -  ':>9} {rg:9.3f}")

print("\n# T_rel<1 = быстрее Q4_K на тот же набор тензоров; tok/s по Амдалу (58% матвек)")
print("# 'probe' = только чтение байт (потолок раскладки), 'est' = прогноз, не мерено")
json.dump([dict(name=a, bpw=b, speed=c, t_rel=d, tps=e, rel_qwen=f, rel_gemma=g, kind=h, note=i)
           for a, b, c, d, e, f, g, h, i in rows],
          open(r"D:\Ai_Progs\Zluda\bench\rq4\variants\summary.json", "w"), indent=1)
