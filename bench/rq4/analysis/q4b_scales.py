#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""4b. Точность метаданных (s,b) на реальных тензорах gemma-2b Q4_K_M.

Схема эксперимента: берём реальный тензор из GGUF (fp32 после деквантования),
фитим MSE-оптимальные (s,b) на группу G, затем КОДИРУЕМ s,b в формат из варианта,
ДЕКОДИРУЕМ и заново округляем q уже по декодированным s,b. Ошибка считается к тому
же fp32-тензору. Так измеряется именно вклад точности метаданных.

Варианты:
  A FP16 G32        16+4 Б / 32 весa = 5.000 bpw   (контроль, текущий RQ4)
  B E4M3 G32 raw    16+2             = 4.500 bpw   (абсолютные значения, без нормировки)
  C E4M3 G32 renorm 16+2             = 4.500 bpw   (pow2-нормировка на тензор: s*2^es, b*2^eb)
  D E5M2 G32 renorm 16+2             = 4.500 bpw
  E INT8 G32 + FP16 superblock 256 (8 групп): 16+2+4/8 = 18.5 Б/32 = 4.625 bpw
  F FP16 G64        32+4 / 64        = 4.500 bpw   (крупнее группа, без fp8)
  G FP16 G128       64+4 / 128       = 4.250 bpw
Запуск: py -3.11 bench/rq4/analysis/q4b_scales.py
"""
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
import torch  # noqa: E402  (только для fp8 на CPU)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rq4_requant as R  # noqa: E402

GGUF = r"D:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf"
TENSORS = ["blk.0.ffn_gate.weight", "blk.10.ffn_up.weight", "blk.10.ffn_down.weight",
           "blk.10.attn_q.weight", "blk.5.attn_v.weight", "blk.17.ffn_down.weight"]
NROWS = 256
ITERS, STARTS = 8, (1.0, 0.92, 0.84)


def fp8_e4m3(x):
    t = torch.from_numpy(np.ascontiguousarray(np.clip(x, -448.0, 448.0), dtype=np.float32))
    return t.to(torch.float8_e4m3fn).float().numpy()


def fp8_e5m2(x):
    t = torch.from_numpy(np.ascontiguousarray(np.clip(x, -57344.0, 57344.0), dtype=np.float32))
    return t.to(torch.float8_e5m2).float().numpy()


def fp8_check():
    """Санитарная проверка кодировщиков на известных значениях."""
    x = np.array([448.0, 0.001953125, 1.0, 0.5, 240.0, 0.015625, -0.5], np.float32)
    e4 = fp8_e4m3(x)
    assert e4.max() == 448.0 and e4.min() == -0.5, e4
    assert e4[1] == 2.0 ** -9 and e4[5] == 2.0 ** -6, e4
    assert np.allclose(fp8_e4m3(e4), e4)
    e5 = fp8_e5m2(x)
    assert np.allclose(fp8_e5m2(e5), e5)
    # E4M3: 3 бита мантиссы -> шаг 2^-3 в бинаде; E5M2: 2 бита -> 2^-2
    assert fp8_e4m3(np.array([1.0 + 2 ** -4], np.float32))[0] in (1.0, 1.0 + 2 ** -3)
    assert fp8_e5m2(np.array([1.0 + 2 ** -3], np.float32))[0] in (1.0, 1.25)
    return True


def fit(w, G):
    old = R.GROUP
    R.GROUP = G
    try:
        s, b = R.fit_groups(np.ascontiguousarray(w.reshape(-1, G), dtype=np.float32),
                            None, ITERS, STARTS)
    finally:
        R.GROUP = old
    return np.asarray(s, np.float32), np.asarray(b, np.float32)


def requant(w, G, s, b):
    wg = w.reshape(-1, G)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.rint((wg - b[:, None]) / s[:, None])
    q = np.clip(np.nan_to_num(q), 0, 15)
    rec = q * s[:, None] + b[:, None]
    return rec.reshape(w.shape)


def rel(w, rec):
    d = (w - rec).astype(np.float64)
    return float(np.sqrt((d * d).sum() / (np.asarray(w, np.float64) ** 2).sum()))


def pow2_norm(x):
    """Наибольший |x| -> 448; возвращает (нормированное, 2^-k)."""
    amax = float(np.abs(x).max())
    if amax == 0:
        return x, 1.0
    e = int(np.floor(np.log2(448.0 / amax)))
    return x * 2.0 ** e, 2.0 ** -e


VARIANTS = [
    ("A FP16 G32   ", 5.000, 32, "fp16"),
    ("B E4M3 G32raw", 4.500, 32, "e4m3raw"),
    ("C E4M3 G32pow", 4.500, 32, "e4m3"),
    ("D E5M2 G32pow", 4.500, 32, "e5m2"),
    ("E INT8+SB256 ", 4.625, 32, "int8sb"),
    ("F FP16 G64   ", 4.500, 64, "fp16"),
    ("G FP16 G128  ", 4.250, 128, "fp16"),
]


def main():
    fp8_check()
    print("кодировщики fp8 (torch, CPU) проверены на известных значениях\n")
    srcs, _ = R.open_gguf(Path(GGUF))
    by = {t.name: t for t in srcs}
    results = {v[0]: [] for v in VARIANTS}
    wsums = {v[0]: 0.0 for v in VARIANTS}
    print(f"{'тензор':28s} {'тип':6s} {'n':>8} {'A':>8} {'B':>8} {'C':>8} {'D':>8} "
          f"{'E':>8} {'F':>8} {'G':>8}")
    tot = {v[0]: [0.0, 0.0] for v in VARIANTS}
    for nm in TENSORS:
        t = by[nm]
        w = np.ascontiguousarray(t.rows(0, NROWS), dtype=np.float32)
        print(f"{nm:28s} {t.dtype:6s} {w.size / 1e6:8.2f}M", end="")
        for label, bpw, G, kind in VARIANTS:
            s, b = fit(w, G)
            if kind == "fp16":
                s16 = np.clip(s, 1e-8, 65504).astype(np.float16).astype(np.float32)
                b16 = np.clip(b, -65504, 65504).astype(np.float16).astype(np.float32)
                sd, bd = s16, b16
            elif kind == "e4m3raw":
                sd, bd = fp8_e4m3(s), fp8_e4m3(b)
            elif kind == "e4m3":
                sn, ks = pow2_norm(s)
                bn, kb = pow2_norm(b)
                sd = fp8_e4m3(sn) * ks
                bd = fp8_e4m3(bn) * kb
            elif kind == "e5m2":
                sn, ks = pow2_norm(s)
                bn, kb = pow2_norm(b)
                sd = fp8_e5m2(sn) * ks
                bd = fp8_e5m2(bn) * kb
            else:  # int8 + fp16 superblock 256
                ng = s.size
                nsb = max(1, ng // 8)
                pad = nsb * 8 - ng
                if pad:
                    s = np.concatenate([s, np.zeros(pad, np.float32)])
                    b = np.concatenate([b, np.zeros(pad, np.float32)])
                S, B = s.reshape(nsb, 8), b.reshape(nsb, 8)
                asc = np.abs(S).max(1, keepdims=True) / 127.0
                asc[asc == 0] = 1.0
                bsc = np.abs(B).max(1, keepdims=True) / 127.0
                bsc[bsc == 0] = 1.0
                asc16 = asc.astype(np.float16).astype(np.float32)
                bsc16 = bsc.astype(np.float16).astype(np.float32)
                sd = np.rint(S / asc16).clip(-127, 127) * asc16
                bd = np.rint(B / bsc16).clip(-127, 127) * bsc16
                sd, bd = sd.reshape(-1), bd.reshape(-1)
                if pad:
                    sd, bd = sd[:ng], bd[:ng]
            # защита от нулевого/нерепрезентируемого s: q пересчитывается по декодированным
            sd = np.where(np.abs(sd) < 2.0 ** -14, 2.0 ** -14, sd)
            rec = requant(w, G, sd, bd)
            e = rel(w, rec)
            results[label].append(e)
            tot[label][0] += (w.astype(np.float64) ** 2).sum() * 0 + float(
                ((w - rec).astype(np.float64) ** 2).sum())
            tot[label][1] += float((w.astype(np.float64) ** 2).sum())
            print(f" {e:8.5f}", end="")
        print()

    print("\n" + "=" * 96)
    print(f"{'вариант':14s} {'bpw':>6} {'трафик vs Q4_K':>15} {'mean rel_rmse':>14} "
          f"{'pooled':>9} {'Δ к контролю':>13}")
    base = np.mean(results["A FP16 G32   "])
    for label, bpw, G, kind in VARIANTS:
        m = float(np.mean(results[label]))
        pooled = float(np.sqrt(tot[label][0] / tot[label][1]))
        print(f"{label:14s} {bpw:6.3f} {bpw / 4.5:>14.3f}x {m:14.5f} {pooled:9.5f} "
              f"{100 * (m / base - 1):>12.2f}%")
    print("=" * 96)
    print("""
ЧТЕНИЕ ТАБЛИЦЫ:
  * 'A' — контроль: чистая 4-битная ошибка + округление s,b до fp16 (~5e-4 относительного).
  * Δ к контролю показывает, во что обходится экономия 0.5 бита на вес.
  * Шум самого 4-битного квантования = 0.07 (7%); всё, что << 7%, невидимо для качества.
  * ВАЖНО: для Q4_K-тензоров контроль 'A' содержит штраф за ПОВТОРНЫЙ фит (0.032),
    которого нет в реальном пути (точный репак, 7e-4). Поэтому сравнивать варианты надо
    между собой (колонка Δ), а не абсолют с 0. Ниже — отдельный эксперимент на точном репаке.
""")
    exact_repack_experiment()


def exact_repack_experiment():
    """Точный репак Q4_K с разной точностью метаданных: s,b берутся ИЗ БЛОКОВ (без фита)."""
    print("\n" + "=" * 96)
    print("4b-2. ТОЧНЫЙ РЕПАК Q4_K (s,b из блоков, q не меняется) — сколько стоит fp8-метаданные")
    print("=" * 96)
    srcs, _ = R.open_gguf(Path(GGUF))
    by = {t.name: t for t in srcs}
    names = [n for n in TENSORS if by[n].dtype == "Q4_K"]
    variants = [("FP16 G32 (5.0)  ", "fp16"), ("E4M3 G32 pow2   ", "e4m3"),
                ("E5M2 G32 pow2   ", "e5m2"), ("INT8 G32+SB256  ", "int8sb")]
    print(f"{'тензор':26s} {'групп':>8}", end="")
    for lab, _ in variants:
        print(f" {lab:>16s}", end="")
    print()
    agg = {lab: [0.0, 0.0] for lab, _ in variants}
    for nm in names:
        t = by[nm]
        raw = t.raw(0, NROWS)
        q, s, b = R.parse_q4_k(np.asarray(raw))
        q = q.reshape(-1, 32)
        s = s.reshape(-1).astype(np.float32)
        b = b.reshape(-1).astype(np.float32)
        w = np.ascontiguousarray(t.rows(0, NROWS), dtype=np.float32).reshape(-1, 32)
        print(f"{nm:26s} {s.size:>8d}", end="")
        for lab, kind in variants:
            if kind == "fp16":
                sd = np.clip(s, -65504, 65504).astype(np.float16).astype(np.float32)
                bd = np.clip(b, -65504, 65504).astype(np.float16).astype(np.float32)
            elif kind in ("e4m3", "e5m2"):
                fn = fp8_e4m3 if kind == "e4m3" else fp8_e5m2
                sn, ks = pow2_norm(s)          # sn = s*2^e, ks = 2^-e
                bn, kb = pow2_norm(b)
                sd = fn(sn) * ks
                bd = fn(bn) * kb
            else:
                ng = s.size
                nsb = max(1, ng // 8)
                pad = nsb * 8 - ng
                S = np.concatenate([s, np.zeros(pad, np.float32)]).reshape(nsb, 8)
                B = np.concatenate([b, np.zeros(pad, np.float32)]).reshape(nsb, 8)
                asc = (np.abs(S).max(1, keepdims=True) / 127.0).astype(np.float16).astype(np.float32)
                bsc = (np.abs(B).max(1, keepdims=True) / 127.0).astype(np.float16).astype(np.float32)
                asc[asc == 0] = 1.0
                bsc[bsc == 0] = 1.0
                sd = (np.rint(S / asc).clip(-127, 127) * asc).reshape(-1)[:ng]
                bd = (np.rint(B / bsc).clip(-127, 127) * bsc).reshape(-1)[:ng]
            rec = q * sd[:, None] + bd[:, None]
            d = (w - rec).astype(np.float64)
            e = float(np.sqrt((d * d).sum() / (w.astype(np.float64) ** 2).sum()))
            agg[lab][0] += float((d * d).sum())
            agg[lab][1] += float((w.astype(np.float64) ** 2).sum())
            print(f" {e:16.3e}", end="")
        print()
    print("\n  pooled rel_rmse по всем Q4_K тензорам выборки:")
    for lab, _ in variants:
        pooled = float(np.sqrt(agg[lab][0] / agg[lab][1]))
        print(f"    {lab} {pooled:.3e}   (bpw: {'5.000' if 'FP16' in lab else '4.500' if 'E' in lab[:4] else '4.625'})")
    # распределение s внутри 256-суперблока (динамический диапазон, важно для INT8)
    t = by[names[0]]
    q, s, b = R.parse_q4_k(np.asarray(t.raw(0, NROWS)))
    s = s.reshape(-1, 8).astype(np.float32)
    ratio = s.max(1) / np.maximum(s.min(1), 1e-30)
    print(f"\n  динамический диапазон s внутри суперблока 256 (8 групп): медиана {np.median(ratio):.1f}x, "
          f"p90 {np.percentile(ratio, 90):.1f}x, max {ratio.max():.1f}x")
    print("  => INT8 на группу + fp16 на суперблок даёт ~1/127 от amax на шаг => "
          f"для s в {(ratio.max()):.0f}x диапазоне это {(ratio.max() / 127):.4f}..{1/127:.5f} относительной точности")
    print("  => E4M3 фиксирует 3 бита мантиссы = 1/16 относительной точности НЕЗАВИСИМО от диапазона")


if __name__ == "__main__":
    main()
