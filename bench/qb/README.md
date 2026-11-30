# bench/qb — метаданные 4-битных форматов (QB-56 / QB-C / QB-512 / QB-R)

Итоговый отчёт с числами: [`RESULTS.md`](RESULTS.md) (генерируется `qb_report.py`).

## Файлы

| файл | что делает |
|---|---|
| `qb_lib.py` | общая библиотека: загрузка gemma Q4_K / Qwen fp16, фит (s,b), кодировщик метаданных на целочисленную сетку (`enc`), центрированные параметризации, метрики, `run_scheme()` |
| `qb1_bits.py` | **направление 1 (QB-56)**: битность scale/bias, включая «INT8 scale + INT4 bias» |
| `qb2_centered.py` | **направление 2 (QB-C)**: `w=s(q−7.5)+c` и `w=s(q−mean(q))+c` |
| `qb3_superblock.py` | **направление 3 (QB-512/1024)**: суперблок × разброс s × rel_rmse |
| `qb4_joint.py` | **направление 4 (QB-R)**: пересчёт q, оптимизация сетки (alpha), чередование, взвешивание по активациям |
| `qwen_acts.py` | реальные `E[x²]` по каналам Qwen2.5-0.5B (CPU, 4 текста) → `qwen_act.npz` |
| `qb_report.py` | собирает `RESULTS.md` из `qb*.json` |
| `qb_var.cpp` | реплика (копия `bench/rq4/variants/rq4_var.cpp`) + варианты **QB66** (4.5 bpw) и **QB84** (4.5 bpw, INT8 s + INT4 b) |
| `session.ps1` | одна короткая GPU-сессия под `gpu.lock` |
| `logs/` | логи GPU-сессий |

Чужое не правилось: `bench/rq4/**` только читается.

## Команды

```powershell
cd D:\Ai_Progs\Zluda

# анализ (CPU, без GPU)
py -3.11 bench\qb\qb1_bits.py
py -3.11 bench\qb\qb2_centered.py
py -3.11 bench\qb\qb3_superblock.py
py -3.11 bench\qb\qb4_joint.py
py -3.11 bench\qb\qwen_acts.py            # реальные активации Qwen (нужен transformers, CPU)
py -3.11 bench\qb\qb_report.py            # -> RESULTS.md

# сборка реплики
cmd /c '"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul && D:\Ai_Progs\rocm-sdk\bin\hipcc.exe --offload-arch=gfx1010 -O3 bench\qb\qb_var.cpp -o bench\qb\qb_var.exe'

# один короткий прогон под локом (лок держит параллельный агент — ждём)
powershell -ExecutionPolicy Bypass -File bench\qb\session.ps1 -Tag bench1 -WaitMin 55 `
  -ArgLine '--shapes --variants 0,5,15,16 --iters 40 --rounds 3 --only 0,1,1 --only 5,1,1 --only 15,1,1 --only 16,1,1 --only 0,2,2 --only 5,2,2 --only 15,2,2 --only 16,2,2'
```

Варианты в реплике: `0` = Q4_K, `5` = QB (QB-88, 4.625), `15` = QB66 (4.5), `16` = QB84 (4.5).
`--list` печатает таблицу вариантов, `--sweep`/`--only v,nw,rw` — конфигурации ядра.

## Форматы метаданных (байты на группу)

```
Q4_K     16 B / 256 = 0.5 bpw        d(2) dmin(2) scales(12), 6-битные sc,m
QB-88    2  B / группа + 4 B / 256   int8 s, int8 b + half2(ds,db)      4.625 bpw
QB66     1.5 B/группа + 4 B / 256    12-битное поле s6|b6<<6 + half2(ds,db), db<0  4.5 bpw
QB84     1.5 B/группа + 4 B / 256    байт s (0..255) + ниббл |b| (0..15)           4.5 bpw
```

QB66 читается одним 16-битным загрузом со сдвигом 0/4 на группу
(`byte = 12*sb + (3*g)>>1`, `sh = (g&1)?4:0`, `f = (v>>sh)&0xFFF`,
`s = ds*(f&63)`, `b = db*(f>>6)`), т.е. на группу — 1 загрузка метаданных вместо
двух у Q4_K и та же арифметика эпилога, что у QB-88.
