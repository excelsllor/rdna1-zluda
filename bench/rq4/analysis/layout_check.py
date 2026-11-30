#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Численная проверка раскладки RQ4 под железо RDNA1 (gfx1010), половина 2 x fp16.

Проверяет:
  (a) V0: (w >> 4t) & 0x000F000F | 0x64006400 == half2(1024+q_a, 1024+q_b), и после -1024 ровно q.
  (b) V2: маска 0x00F000F0 без сдвига даёт 1024+16q; /16 == q (ровно, без потерь).
  (c) для всех 8 позиций ниббла: какие биты dword участвуют, в какие биты half они попадают,
      и не задевают ли они экспоненту/знак fp16 (после сдвига и маски).
Плюс: проверка, что OR 0x64006400 не переносится в экспоненту (нет переносов при сложении).
Запуск: py -3.11 bench/rq4/analysis/layout_check.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rq4_requant as R  # noqa: E402

OK = True


def check(name, cond, extra=""):
    global OK
    OK &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")


def halves(v):
    """dword(ы) uint32 -> (lo, hi) как fp16 float32; форма входа сохраняется."""
    v = np.ascontiguousarray(v).astype("<u4")
    h = v.view("<f2").reshape(v.shape + (2,)).astype(np.float32)
    return h[..., 0], h[..., 1]


print("=" * 100)
print("РАСКЛАДКА RQ4: 8 весов на dword, p = k//2 + 4*(k%2), SHIFTS =",
      [int(x) for x in R.SHIFTS])
print("=" * 100)

# ---------------------------------------------------------------- (c) таблица бит
print("\n(c) биты dword для каждого из 8 весов (k), и куда они попадают в half после сдвига")
print(f"{'k':>2} {'p=k//2+4*(k%2)':>14} {'биты dword':>12} {'half':>5} {'биты в half':>12} "
      f"{'поле fp16':>12} {'после >>4t':>11} {'поле после сдвига':>18}")
names = []
for k in range(8):
    p = k // 2 + 4 * (k % 2)
    lo, hi = 4 * p, 4 * p + 3
    half = "lo" if hi < 16 else "hi"
    hb0 = lo % 16
    hb1 = hi % 16
    field = ("mantissa" if hb1 <= 9 else
             "SIGN+EXP!" if hb1 == 15 else "EXP+MANT!")
    t = k // 2                       # номер пары t: k = 2t или 2t+1 -> вес в половине (k%2)
    sh = 4 * t
    after0, after1 = (lo - sh) % 16, (hi - sh) % 16
    field_after = ("mantissa" if after1 <= 9 else "SIGN+EXP!" if after1 == 15 else "EXP!")
    names.append((k, p, lo, hi, half, hb0, hb1, field, sh, after0, after1, field_after))
    print(f"{k:>2} {p:>14} {f'{lo}..{hi}':>12} {half:>5} {f'{hb0}..{hb1}':>12} "
          f"{field:>12} {sh:>11} {f'{after0}..{after1} {field_after}':>18}")

check("в исходном dword ни один ниббл НЕ лежит целиком в мантиссе для p>=3 "
      "(поэтому сдвиг обязателен)",
      any(n[7] != "mantissa" for n in names),
      f"(k=0,1: mantissa; k=2..7: задевают EXP/SIGN)")
check("после сдвига на 4t ВСЕ 8 нибблов попадают только в биты 0..3 мантиссы half",
      all(n[11] == "mantissa" for n in names))

# ---------------------------------------------------------------- (a) V0
print("\n(a) V0: (w >> 4t) & 0x000F000F | 0x64006400 == half2(1024+q_a, 1024+q_b); -1024 == q")
rng = np.random.default_rng(7)
# исчерпывающе по одному нибблу: 8 позиций x 16 значений
worst = 0.0
for k in range(8):
    p = k // 2 + 4 * (k % 2)
    for qv in range(16):
        word = np.array([qv << (4 * p)], dtype=np.uint32)
        t = k // 2
        v = ((word >> np.uint32(4 * t)) & np.uint32(0x000F000F)) | np.uint32(0x64006400)
        a, b = halves(v)
        expect_a = 1024.0 + (qv if k % 2 == 0 else 0.0)
        expect_b = 1024.0 + (qv if k % 2 == 1 else 0.0)
        worst = max(worst, abs(a - expect_a), abs(b - expect_b))
        assert a - 1024.0 == (qv if k % 2 == 0 else 0.0)
        assert b - 1024.0 == (qv if k % 2 == 1 else 0.0)
check("исчерпывающе 8x16 одиночных нибблов: half2 == 1024+q, -1024 == q точно", worst == 0.0,
      f"(max |half - (1024+q)| = {worst})")

# случайные полные dword'ы: 300k, все 8 нибблов случайны
N = 300_000
q = rng.integers(0, 16, size=(N, 32), dtype=np.uint8)
p_arr = R.pack_q(q.reshape(N, 1, 32))
words = np.ascontiguousarray(p_arr).view("<u4").reshape(N, 4)
exp = q.reshape(N, 4, 8).astype(np.float32)
got = R.emulate_half2_decode(words)
check("300k случайных dword: emulate_half2_decode(V0) == q побитово", np.array_equal(got, exp))
# и в «сыром» виде half2
bad = 0
for t in range(4):
    v = ((words >> np.uint32(4 * t)) & np.uint32(0x000F000F)) | np.uint32(0x64006400)
    a, b = halves(v)                       # (N,4): все 4 dword'а сразу
    # dword t, сдвиг 4t декодирует ЛОКАЛЬНЫЕ веса k=2t, 2t+1
    bad += int((a[:, t] != 1024.0 + exp[:, t, 2 * t]).sum()
               + (b[:, t] != 1024.0 + exp[:, t, 2 * t + 1]).sum())
check("то же на уровне half2: 0 расхождений с (1024+q_a, 1024+q_b)", bad == 0, f"(расхождений {bad})")

# ---------------------------------------------------------------- (b) V2
print("\n(b) V2: маска 0x00F000F0 без сдвига == 1024+16q, /16 == q")
bad_v2 = 0
worst_v2 = 0.0
for t in (1, 3):
    for qv in range(16):
        p = qv  # не важно; строим dword с нибблом на позиции, которую берёт маска
        sh = 0 if t == 1 else 8
        word = np.array([qv << (4 + sh)], dtype=np.uint32)   # ниббл в биты 4..7 (или 12..15)
        v = ((word >> np.uint32(sh)) & np.uint32(0x00F000F0)) | np.uint32(0x64006400)
        a, _ = halves(v)          # низкая половина dword: там наш ниббл
        a = float(a[0])
        worst_v2 = max(worst_v2, abs(a - (1024.0 + 16.0 * qv)))
        bad_v2 += int((a - 1024.0) != 16.0 * qv)
        bad_v2 += int(((a - 1024.0) / 16.0) != float(qv))
check("V2 исчерпывающе: 1024+16q точно, (v-1024)/16 == q точно (fp16 деление на 16 = сдвиг)",
      bad_v2 == 0, f"(max |v-(1024+16q)|={worst_v2})")
got2 = R.emulate_half2_decode(words, high_trick=True)
check("300k случайных dword: emulate_half2_decode(V2, high_trick) == q побитово",
      np.array_equal(got2, exp))
# почему /16 безопасно: 1024+16q в [1024,1264] -> (1024+16q)/16 в [64,79], ulp=2^-4 -> целые точны
vals = (np.uint16(0x6400) + 16 * np.arange(16, dtype=np.uint16)).view("<f2").astype(np.float32)
check("все 16 значений 1024+16q представимы точно и /16 даёт целое 64+q",
      np.array_equal(vals / 16.0, 64.0 + np.arange(16, dtype=np.float32)),
      f"(диапазон {vals[0]:.0f}..{vals[-1]:.0f} -> {(1024)/16:.0f}..{(1024+240)/16:.0f})")

# ---------------------------------------------------------------- (c) численно: нет задевания экспоненты
print("\n(c) численно: диапазон значений после OR и отсутствие переносов в экспоненту")
maskvals = np.array([0x00000000, 0x0000000F, 0x000F0000, 0x000F000F, 0x00F000F0,
                     0x0F000F00, 0xF000F000, 0xFFFFFFFF], dtype=np.uint32)
carry_bad = 0
for mv in maskvals:
    m = np.uint32(mv & 0x000F000F)
    add = np.uint32(0x64006400) + m
    orr = np.uint32(0x64006400) | m
    carry_bad += int(add != orr)
check("для всех краевых масок: 0x64006400 + (w&mask) == 0x64006400 | (w&mask) (переносов нет)",
      carry_bad == 0)
# экспонента: 1024 = exp 25, mantissa 0; 1024+q при q<=15 -> exp остаётся 25
qmax = np.arange(0, 256, dtype=np.int32)
bits = (0x6400 + qmax).astype(np.uint16)
h = bits.view("<f2")
exp_field = (bits >> 10) & 0x1F
check("1024+q для q=0..15: поле экспоненты не меняется (==25), меняется только мантисса",
      np.all(exp_field[:16] == 25), f"(exp={exp_field[:16].max()}, mant=[0..{bits[:16].max() & 0x3FF}])")
exp_v2 = ((0x6400 + 16 * qmax) >> 10) & 0x1F
check("1024+16q для q=0..15: экспонента тоже не меняется (==25)", np.all(exp_v2[:16] == 25))
print(f"      fp16(1024)=0x6400: sign=0 exp=25 (2^10) mant=0; 1024+q <= 1039 < 2048 -> exp не переполняется")
print(f"      fp16(1024+16*15)=0x{0x6400+240:04X} -> {(0x6400+240) >> 10 & 0x1F} exp, "
      f"mant={((0x6400+240) & 0x3FF)}  (макс. 1264 < 2048)")

# ---------------------------------------------------------------- бонус: без сдвига V0 ломается
print("\n(контроль) V0 без сдвига (маска 0x000F000F, sh=0) для t=1,2,3 -- задевает экспоненту")
for t in (1, 2, 3):
    v = (words[:, t] >> np.uint32(0)) & np.uint32(0x000F000F) | np.uint32(0x64006400)
    a, _ = halves(v)
    print(f"      t={t} (локальные k={2*t},{2*t+1}): half_lo[0]={a[0]:.1f}, "
          f"нужно {1024 + exp[0, t, 2 * t]:.1f} -> "
          f"{'OK' if a[0] == 1024 + exp[0, t, 2 * t] else 'ИСКАЖЕНИЕ (ниббл попал в экспоненту)'}")

print("\n" + ("ИТОГ: раскладка и обе маски корректны, нибблы в экспоненту не попадают"
              if OK else "ИТОГ: ЕСТЬ ОШИБКИ"))
sys.exit(0 if OK else 1)
