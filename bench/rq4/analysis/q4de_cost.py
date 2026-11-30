#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""4d + 4e + 5: Амдал, RQ4-v2 6-бит для Q6_K, ISA-бюджет, tok/s.

4d. Ускорение при частичном покрытии: S(s) = 1/((1-f)/s + f), f — доля трафика на старом пути.
4d'. RQ4-v2 с доп. 2-битной плоскостью (6 бит/вес) против Q6_K — на РЕАЛЬНЫХ fp16 весах Qwen.
4e. ISA-бюджет по юнитам (VALU/SALU/VMEM раздельно) на точку 300 ГБ/с.
5.  tok/s для трёх сценариев.
Запуск: py -3.11 bench/rq4/analysis/q4de_cost.py
"""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rq4_requant as R  # noqa: E402

QWEN = r"D:\models_llm\Qwen2.5-0.5B-Instruct\model.safetensors"

# ---------------------------------------------------------------- 4d: Амдал
print("=" * 104)
print("4d. ЧАСТИЧНОЕ ПОКРЫТИЕ (только Q4_K, Q6_K остаётся на старом пути) — Амдал")
print("=" * 104)
MB = 1024.0 ** 2
# из реального файла gemma-2b-it.Q4_K_M.gguf
q4k_b, q6k_b = 109 * 2199.4e6 / 109 * 4.5 / 8, 18 * 306.7e6 / 18 * 6.5625 / 8
b_q4k = 2199.4e6 * 4.5 / 8
b_q6k = 306.7e6 * 6.5625 / 8
tot = b_q4k + b_q6k
f = b_q6k / tot
print(f"  Q4_K: 2199.4 M весов x 4.5/8 Б = {b_q4k / MB:7.1f} МиБ")
print(f"  Q6_K:  306.7 M весов x 6.5625/8 = {b_q6k / MB:7.1f} МиБ")
print(f"  доля Q6_K по трафику f = {f:.4f}  (автор: 240/1420 = {240 / 1420:.4f})")
print(f"\n  S(s) = 1/((1-f)/s + f),  f = {f:.4f}")
print(f"{'s (ускорение конвертированной части)':>38} {'S':>8} {'ток/с при 300 ГБ/с':>20}")
for s in (1.2, 1.5, 2.0, 3.0, 4.0):
    S = 1.0 / ((1 - f) / s + f)
    bps = (b_q4k / s + b_q6k)
    print(f"{s:>38} {S:8.4f} {300e9 / bps:20.1f}")
print(f"\n  проверка чисел автора: s=1.5 -> S={1 / ((1 - f) / 1.5 + f):.4f} (автор 1.382);")
print(f"  если Q6_K занимает 23% трафика: S={1 / (0.77 / 1.5 + 0.23):.4f} (автор 1.35)")
print("""  => даже при s=2 (вдвое быстрее на байт) потолок частичного покрытия — 1.71x;
     Q6_K, занимая 17% байт, съедает 34% времени при s=1.5. Полное покрытие
     (Q6_K -> RQ4) даёт весь s, поэтому вопрос про Q6_K — не «оптимизация», а условие.""")

# ---------------------------------------------------------------- 4d': RQ4-v2 6 бит vs Q6_K
print("\n" + "=" * 104)
print("4d'. RQ4-v2 (4-бит + доп. 2-битная плоскость = 6 бит) ПРОТИВ Q6_K — на реальных fp16 весах Qwen")
print("=" * 104)

def q6k_roundtrip(w):
    """Q6_K по спецификации: 6 бит, подблок 16 весов, int8-шкала на подблок, fp16 d на 256.
    y = d * sc[j] * (q6 - 32), q6 = 0..63. (В gguf-python нет энкодера Q6_K, реализуем сами.)"""
    w = np.asarray(w, np.float32)
    blk = w.reshape(-1, 16)
    amax = np.abs(blk).max(1)
    s = amax / 32.0
    d = max(float(s.max()) / 127.0, 1e-30)
    d16 = np.float16(d).astype(np.float32)          # d хранится в fp16
    sc = np.rint(s / d16).clip(1, 127).astype(np.float32)
    q = np.clip(np.rint(blk / (d16 * sc[:, None])) + 32, 0, 63)
    return (d16 * sc[:, None] * (q - 32)).reshape(w.shape)


try:
    from gguf import GGMLQuantizationType as T
    from gguf.quants import dequantize, quantize
    HAVE_GGUF = True
except ImportError:
    HAVE_GGUF = False


def fit_gen(w, G, L, iters=8, starts=(1.0, 0.92, 0.84)):
    """МНК-фит (s,b) на группу G с L уровнями (q = 0..L-1)."""
    w = np.ascontiguousarray(w.reshape(-1, G), np.float32)
    g = w.shape[0]
    lo = w.min(1).astype(np.float64)
    hi = w.max(1).astype(np.float64)
    sm = np.full(g, float(G))
    sw = w.sum(1).astype(np.float64)
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    best = np.full(g, np.inf)
    bs, bb = np.ones(g), lo.copy()
    for fr in starts:
        h = half * fr
        s = np.maximum(2.0 * h / (L - 1), 1e-30)
        b = mid - h
        for _ in range(iters):
            q = np.clip(np.rint((w - b[:, None].astype(np.float32)) / s[:, None].astype(np.float32)),
                        0, L - 1)
            sq = q.sum(1).astype(np.float64)
            sqq = np.einsum("gi,gi->g", q, q).astype(np.float64)
            sqw = np.einsum("gi,gi->g", q, w).astype(np.float64)
            det = sm * sqq - sq * sq
            good = det > 1e-9 * sm * np.maximum(sqq, 1.0)
            s2 = np.where(good, (sm * sqw - sq * sw) / np.where(good, det, 1.0), s)
            s2 = np.where(s2 > 1e-30, s2, s)
            b = (sw - s2 * sq) / sm
            s = s2
        q = np.clip(np.rint((w - b[:, None].astype(np.float32)) / s[:, None].astype(np.float32)),
                    0, L - 1)
        err = ((w - q * s[:, None].astype(np.float32) - b[:, None].astype(np.float32)) ** 2).sum(1)
        bt = err < best
        best = np.where(bt, err, best)
        bs = np.where(bt, s, bs)
        bb = np.where(bt, b, bb)
    return bs.astype(np.float32), bb.astype(np.float32)


def rec_lv(w, G, L, s, b):
    q = np.clip(np.rint((w.reshape(-1, G) - b[:, None]) / s[:, None]), 0, L - 1)
    return (q * s[:, None] + b[:, None]).reshape(w.shape), q


def rel(a, b):
    d = (a.astype(np.float64) - b.astype(np.float64))
    return float(np.sqrt((d * d).sum() / (a.astype(np.float64) ** 2).sum()))


srcs, _ = R.open_safetensors(Path(QWEN))
by = {t.name: t for t in srcs}
names = [n for n in ("model.layers.0.self_attn.q_proj.weight",
                     "model.layers.5.mlp.down_proj.weight",
                     "model.layers.11.mlp.gate_proj.weight") if n in by]


def chunk(nm, rows=1024, k=256):
    """Плоский кусок тензора, нарезанный на строки по 256 весов (Q6_K требует K%256==0)."""
    w = np.ascontiguousarray(by[nm].rows(0, 512), np.float32).reshape(-1)
    w = w[: (w.size // k) * k].reshape(-1, k)
    return w[:rows]


print(f"{'тензор (кусок 256 весов/строка)':44s} {'Q6_K':>9} {'RQ4 4б':>9} {'RQ4 5б':>9} "
      f"{'RQ4 6б':>9}")
agg = {k: [0.0, 0.0] for k in ("q6k", "rq4", "rq4_5b", "rq4_6b")}
for nm in names:
    w = chunk(nm)
    out = {}
    out["q6k"] = rel(w, q6k_roundtrip(w))
    for key, L in (("rq4", 16), ("rq4_5b", 32), ("rq4_6b", 64)):
        s, b = fit_gen(w, 32, L)
        r, _ = rec_lv(w, 32, L, s, b)
        out[key] = rel(w, r)
    print(f"{nm:44s} {out.get('q6k', float('nan')):9.5f} {out['rq4']:9.5f} "
          f"{out['rq4_5b']:9.5f} {out['rq4_6b']:9.5f}")
    sw2 = float((w.astype(np.float64) ** 2).sum())
    for key, L in (("rq4", 16), ("rq4_5b", 32), ("rq4_6b", 64)):
        s, b = fit_gen(w, 32, L)
        r, _ = rec_lv(w, 32, L, s, b)
        d = (w - r).astype(np.float64)
        agg[key][0] += float((d * d).sum())
        agg[key][1] += sw2
    d = (w - q6k_roundtrip(w)).astype(np.float64)
    agg["q6k"][0] += float((d * d).sum())
    agg["q6k"][1] += sw2

print("\n  pooled rel_rmse и стоимость:")
rows = [("Q6_K (текущий путь)", "q6k", 6.5625),
        ("RQ4 4 бита G32 fp16 sb", "rq4", 5.000),
        ("RQ4 5 бит G32 fp16 sb", "rq4_5b", 5.500),
        ("RQ4-v2 6 бит G32 fp16 sb", "rq4_6b", 7.000),
        ("RQ4-v2 6 бит G32 fp8 sb", "rq4_6b", 6.500),
        ("RQ4-v2 6 бит G32 int8 sb+sb256", "rq4_6b", 6.625)]
for lab, key, bpw in rows:
    p = float(np.sqrt(agg[key][0] / agg[key][1]))
    print(f"    {lab:32s} {bpw:6.3f} bpw  rel_rmse={p:.5f}   "
          f"({bpw / 6.5625:.3f}x трафика Q6_K)")
print("""  => 6-битный RQ4-v2 стоит 6.5-7.0 bpw против 6.5625 у Q6_K, т.е. по трафику
     НЕ ВЫИГРЫВАЕТ (fp8-метаданные дают -0.5%, int8 -1.0%), а по ошибке 6-битная
     равномерная сетка с G32 проигрывает Q6_K (у него 6 бит с подблоком 16 и
     отдельным m). Смысл v2 только как «единый формат для всех тензоров»
     (одно ядро на модель), а не как экономия байт.""")

# ---------------------------------------------------------------- 4e: ISA-бюджет
print("\n" + "=" * 104)
print("4e. ISA-БЮДЖЕТ НА 32 ВЕСА (gfx1010: 40 CU x 4 SIMD16 x 1.905 ГГц) и ПРЕДЕЛ")
print("=" * 104)
LANE_OPS = 40 * 64 * 1.905e9          # lane-операций/с: 40 CU x 64 lane x 1.905 ГГц
print(f"  пик VALU: {LANE_OPS / 1e12:.2f}e12 lane-оп/с  (40 CU x 64 FP32)")
print(f"  пик SALU: {LANE_OPS / 1e12:.2f}e12 lane-оп/с  (RDNA1: 64 INT32 на CU)")
print("  VMEM считаем в байтах: это и есть трафик, а не «инструкции»")

# на 32 веса, ОДИН lane владеет группой из 32 весов
salu = {"сдвиги 4 (V0)": 4, "AND/OR масок": 16, "адресная арифметика (2 x dwordx4/dword)": 3,
        "счётчик цикла/ветвление": 2}
valu = {"pk_fma_f16: 16 инстр на 32 half": 16,
        "эпилог fp32: -1024*sum(x), +b*sum, акк": 4,
        "конвертация/сборка fp32-аккумулятора": 2}
vmem_b = 16 + 4                                  # qs 16 Б + sb 4 Б на 32 веса
s_ops, v_ops = sum(salu.values()), sum(valu.values())
print(f"\n  на 32 веса (V0): SALU {s_ops}, VALU {v_ops}, VMEM {vmem_b} Б "
      f"({vmem_b / 32:.4f} Б/вес)")
print(f"  = {((s_ops + v_ops) / 32):.2f} lane-инстр/вес; у автора 56/32 = 1.75")
print(f"    (наш VALU меньше: 32 half-FMA — это 16 инструкций v_pk_fma_f16 / v_dot2_f32_f16)")
print(f"  V2 экономит 2 сдвига -> {((s_ops - 2 + v_ops) / 32):.2f} lane-инстр/вес")

for label, bw, bpw in (("Q4_K сейчас, 214 ГБ/с", 214e9, 4.75),
                       ("RQ4 5.0 bpw @300 ГБ/с", 300e9, 5.00),
                       ("RQ4 4.5 bpw @300 ГБ/с", 300e9, 4.50)):
    wps = bw / (bpw / 8.0)
    need_v = wps * v_ops / 32
    need_s = wps * s_ops / 32
    print(f"\n  {label}: {wps:.3e} весов/с, {wps / (40 * 1.905e9):.2f} весов/такт на CU")
    print(f"    VALU {need_v:.3e} lane-оп/с = {100 * need_v / LANE_OPS:5.1f}% пика VALU")
    print(f"    SALU {need_s:.3e} lane-оп/с = {100 * need_s / LANE_OPS:5.1f}% пика SALU")
    print(f"    VMEM {wps * vmem_b / 32 / 1e9:6.1f} ГБ/с = "
          f"{100 * bw / (448e9):4.0f}% теор. ПСП GDDR6 (448 ГБ/с)")

print("""
  ВЫВОД: при 300 ГБ/с и VALU, и SALU загружены на ~5-8% — считай, что ISA бесплатна.
  Предел — DRAM и memory-level parallelism, а не инструкции. Раздельный учёт важен:
  SALU у нас 0.78/вес, VALU 0.69/вес — они в РАЗНЫХ юнитах, и складывать их в один
  бюджет с делением на пик VALU нельзя (иначе «1.53 инструкции» выглядят как 1.53
  FMA-слота, хотя половина уходит в SALU). Факт: даже при 4.5 bpw и 300 ГБ/с
  FMA-слотов нужно ~8% от пика. Узкое место RDNA1 — не арифметика RQ4.""")

# ---------------------------------------------------------------- 5: tok/s
print("=" * 104)
print("5. ИТОГОВЫЙ ВЕРДИКТ В tok/s (gemma-2b, теоретический предел по ПСП)")
print("=" * 104)
P = 2506.1e6                      # Q4_K + Q6_K весов в gemma-2b Q4_K_M
file_now = 1495095008.0           # байт исходного GGUF
print(f"  исходный файл: {file_now / 1e9:.3f} ГБ;  измерено 143.7 tok/s при 214 ГБ/с")
print(f"  => байт на токен = 214e9/143.7 = {214e9 / 143.7 / 1e6:.1f} МБ "
      f"(файл {file_now / 1e6:.1f} МБ: сходится, читается весь файл)")
scen = [
    ("Q4_K сейчас (как есть)", 214e9, file_now),
    ("Q4_K с ядром на 300 ГБ/с", 300e9, file_now),
    ("RQ4 5.0 bpw @300 ГБ/с", 300e9, P * 5.0 / 8),
    ("RQ4 4.5 bpw @300 ГБ/с", 300e9, P * 4.5 / 8),
    ("RQ4 4.625 (int8 sb) @300", 300e9, P * 4.625 / 8),
    ("RQ4 5.0 @250 ГБ/с (реалистично)", 250e9, P * 5.0 / 8),
    ("RQ4 4.625 @250 ГБ/с", 250e9, P * 4.625 / 8),
]
print(f"\n{'сценарий':32s} {'ГБ/токен':>10} {'ПСП ГБ/с':>10} {'tok/s':>8} {'vs 143.7':>9}")
base = 214e9 / file_now
for lab, bw, byt in scen:
    tps = bw / byt
    print(f"{lab:32s} {byt / 1e9:10.3f} {bw / 1e9:10.0f} {tps:8.1f} {tps / base:8.2f}x")
print("""
  ЧЕСТНЫЙ ВЫВОД:
   * Всё ускорение RQ4 (1.33x при 5.0 bpw, 1.48x при 4.5) — это ПРОПУСКНАЯ СПОСОБНОСТЬ,
     а не формат: 143.7 -> 191.6 tok/s при 300 ГБ/с даёт множитель 300/214 = 1.40,
     из которого формат забирает 0.95 (5.0 bpw против 4.75 в среднем у Q4_K_M).
   * Простое «ядро Q4_K на 300 ГБ/с» даёт 201.5 tok/s — БОЛЬШЕ, чем RQ4 при 5.0 bpw
     (191.6), и почти столько же, сколько RQ4 при 4.5 (212.8).
   * RQ4 обгоняет Q4_K только в варианте 4.5-4.625 bpw: +5.6% / +8.5% к 201.5.""")
