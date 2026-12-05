# MMQ Q4_K_T: icache-патч — замер на карте (2026-12-05)

Итог одного окна: **MMQ обгоняет текущий путь (dequant → F16 → rocBLAS) только в
конфигурации `GGML_Q4KT_MMQ_CFG=1` и всего на +1.6…1.8 %** (934 против 919 t/s на
pp512). Гипотеза «+30 % от попадания тела в L1I» не подтвердилась: L1I и спиллы
были реальной проблемой (cfg=0: 509 → 916, +80 %), но упёрлись мы не в кэш, а в
issue-эффективность / латентность `s_waitcnt` (≈4.7 из 9.75 TFLOP/s пика).

## Что применено и собрано

| шаг | результат |
|---|---|
| `git apply --check` / `git apply` `bench/mmq_icache/mmq-icache.patch` | exit 0 / exit 0 |
| бэкап | `ggml/src/ggml-cuda/mmq-q4kt-common.h.preib` (27093 Б, до патча) |
| итоговый заголовок в дереве | SHA256 `F28AAC8F…DA0A3`, 27217 Б = `variants/roll-p-hh.h` (bайт-в-байт, различие только CRLF) |
| HIP `ninja -C build-scratch ggml-hip` (после патча) | **exit 0**, 62 c |
| HIP, вариант `variants/roll-p.h` | **exit 0** |
| HIP, финальная сборка (дерево возвращено в `p+hh`) | **exit 0** |
| CUDA `ninja -C build-cuda ggml-cuda` | сначала **exit −1** (не наш патч, см. ниже) → после `cmake -S . -B build-cuda` **exit 0** |

CUDA-провал и его причина (записано, как просили):

```
ggml-cuda.cu.obj : error LNK2019: unresolved external symbol
  ggml_cuda_q4kt_mmq_enabled / ggml_cuda_q4kt_mmq_min_m / ggml_cuda_mul_mat_q4kt_mmq
bin\ggml-cuda.dll : fatal error LNK1120: 3 unresolved externals
```

`build-cuda/build.ninja` был сгенерирован 12-02 21:07, а `mmq-q4kt.cu` появился
12-04: CMake-глоб `*.cu` вычисляется на конфигурации, поэтому файл с определениями
не попал в список исходников, хотя `ggml-cuda.cu` в дереве уже вызывает его
функции. Лечится пере-конфигурацией (`cmake -S D:\Ai_Progs\llama.cpp -B
D:\Ai_Progs\llama.cpp\build-cuda`), после неё `mmq-q4kt.cu` компилируется nvcc и
линковка проходит. К правке заголовка отношения не имеет.

Происхождение DLL (чтобы варианты не перепутать): `ggml-hip.dll` из `p+hh` —
78 040 064 Б, из `roll-p` — 78 076 928 Б (+36 864 = 3 инстанса × ~10.9 КБ тела).
Размеры воспроизводятся при пересборке один-в-один, по ним и различались бинарники:
`build-bin/bin_pph` и `build-bin/bin_rollp`, выбор — через `Q4KT_BIN` + враппер
`run_bench.py`.

## Замер: pp512 / tg128, чередование, одно окно

`bench/quiet_gate.py`, `-p 512 -n 128 -r 2` внутри раунда, раунды 2 × пары 2–3
(4–6 пар на плечо, 0 отбракованных раундов из 8–12 запусков), `--gpu-max 40`
(в фоне chrome крутил видео ≈20 % video-engine + dwm/wallpaper ≈6 %; порог поднят
до фактического фона, спайк-мульт 1.5). Модель `D:\models_llm\gemma-side-cand.gguf`,
`-ngl 99 -fa 0`, карта RX 5700 XT gfx1010.

| вариант | pp512, t/s | tg128, t/s | ratio pp512 (95 % CI) |
|---|---|---|---|
| база, `GGML_Q4KT_MMQ=0` (4 гейта) | 917.4 … 921.0 (мед. **919.3**) | 152.3 … 154.8 | 1.000 |
| MMQ `p+hh` 15.7 КБ, cfg=0 (G1) | **915.75** | 151.60 | **0.9943** [0.9927, 0.9965] |
| MMQ `roll-p` 26.4 КБ, cfg=0 (G3) | **906.57** | 154.16 | **0.9861** [0.9820, 0.9890] |
| MMQ `p+hh`, cfg=**1** (G4) | **934.23** | 153.15 | **1.0163** [1.0134, 1.0234] |
| MMQ `p+hh`, cfg=**1** (G5, повтор) | **933.69** | 152.04 | **1.0178** [1.0153, 1.0246] |
| MMQ `roll-p`, cfg=1 (G7) | 928.08 | 154.38 | 0.993 к `p+hh` cfg=1 |
| cfg=0 vs cfg=1, `p+hh` (G6) | 909.32 vs **934.46** | 155.03 vs 154.25 | **1.0276** [1.0221, 1.0299] |

Сводные отношения (сшивка гейтов, база мерялась в каждом окне):

* `p+hh` cfg=0 / база = **0.994** (−0.6 %);
* `roll-p` cfg=0 / база = **0.986** (−1.4 %); `roll-p` / `p+hh` = 0.994 (G2);
* `p+hh` cfg=1 / база = **1.016…1.018** (+1.7 %); повторено дважды, CI не пересекаются;
* `roll-p` cfg=1 / база ≈ **1.010**;
* **tg128 не меняется** (0.979…1.008, все CI накрывают 1.0) — MMQ не трогает
  `ncols < 17`, разброс это шум/дрейф (в G1 второе плечо пары стабильно чуть медленнее).

Абсолютные значения выше прежних «OFF 907 / CFG=1 792» потому, что машина в этом
окне быстрее: база здесь 919, а не 907. Против исторических 907 лучший вариант —
**934 (+3.0 %)**, против честной базы в том же окне — **+1.7 %**.

## Качество (лучший вариант: `p+hh`, `GGML_Q4KT_MMQ=1`, cfg=1)

| гейт | результат |
|---|---|
| PPL `-b 1`, флаг off | **2.6599** (бит-в-бит как ожидалось) |
| PPL `-b 1`, MMQ=1 cfg=1 | **2.6599** (ncols=1 → MMQ не вызывается, бит-в-бит) |
| PPL `-b 512`, MMQ=1 cfg=1 | **2.6777** (ожидание 2.6726 ± 0.01 → в допуске, +0.005) |
| PPL `-b 512`, флаг off (контроль) | 2.6726 (эталон MMV-пути) |
| `test-backend-ops -o MUL_MAT -p "type_a=(q4_K|q6_K)"` MMQ=1 cfg=1 | **206/206 passed**, ROCm0 OK, 2/2 backends |
| `test-backend-ops -o MUL_MAT -p "type_a=q4_K_T"` | `error: no test case matches the filters` — тип GPU-only (`to_float = NULL`), в таблице тестов его нет; поэтому качество MMQ-пути держится на PPL `-b 512` |

## Вердикт

**Обогнало 907 — да, но с оговорками.** Лучший вариант: **патч как есть (`roll p+hh`,
15.7 КБ) + `GGML_Q4KT_MMQ_CFG=1`**: pp512 **934** против базы **919** в том же окне
(**+1.7 %**, CI [+1.3 %, +2.5 %], воспроизведено дважды) и **+3.0 %** к историческим
907. `roll-p` (26.4 КБ, +0 % инструкций) проигрывает `p+hh` на 0.6–0.7 % и при cfg=0,
и при cfg=1 — оставлять его смысла нет.

Что это значит: правка сработала именно там, где и предполагалась — cfg=0 (дефолт)
с 509 вырос до 916 (+80 %), cfg=1 с 792 до 934 (+18 %). Но 1180–1250 не случилось,
значит **узкое место больше не L1I и не спиллы, а issue-эффективность/латентность
`s_waitcnt`**: 934 t/s на 2.51 B параметров = ≈4.7 TFLOP/s fp32 при пике 9.75, то есть
ядро недобирает issue, а не заливку кэша.

## Рекомендация по дефолту и что осталось

* Включать `GGML_Q4KT_MMQ` по умолчанию **только вместе с `GGML_Q4KT_MMQ_CFG=1` по
  умолчанию** (одна строка в `mmq-q4kt.cu`: `mmq_env_int("GGML_Q4KT_MMQ_CFG", 0)` → `1`).
  Флаг с текущим дефолтом cfg=0 — это −0.6 %, то есть регрессия, его трогать не надо.
* Выигрыш +1.7 % на префилле при неизменном tg128 — на грани смысла: как дефолт
  приемлемо (качество подтверждено), но это не «новая ступень», а паритет+.
* Следующий шаг по существу узкого места: `MMQ_TOKSTEP=2` (компиляционная
  константа, несколько независимых LDS-чтений в полёте) и/или cfg=2 (M_TILE=8,
  48 VGPR, 20 волн) — теперь их есть смысл мерить заново: после правки cfg=2 даёт
  ~907 одним прогоном, то есть тормозит уже не объём тела.

Финальное состояние дерева (после возврата `p+hh`): заголовок SHA256 `F28AAC8F…`,
HIP `exit 0` (лог `build_hip_final.log`: `[1/2] Building … mmq-q4kt.cu.obj`, `[2/2]
Linking bin\ggml-hip.dll`), CUDA `exit 0`; контрольный прогон из `build-scratch\bin`:
база pp512 910.0 / tg128 145.9, `MMQ=1 CFG=1` pp512 926.7 / tg128 154.8 (одиночные
запуски, шум ±18…45 — направление то же, +1.8 %). Бэкап до патча —
`mmq-q4kt-common.h.preib`.

## Файлы

```
measure/RESULTS.md                    этот файл
measure/gate1_base_pph.json/.log      база vs p+hh cfg=0
measure/gate2_pph_rollp.json/.log     p+hh cfg=0 vs roll-p cfg=0
measure/gate3_base_rollp.json/.log    база vs roll-p cfg=0 (6 пар)
measure/gate4_base_cfg1.json/.log     база vs p+hh cfg=1 (6 пар)
measure/gate5_base_cfg1_repeat.json/.log  повтор G4
measure/gate6_cfg0_cfg1.json/.log     cfg=0 vs cfg=1 (6 пар)
measure/gate7_cfg1_pph_rollp.json/.log    p+hh cfg=1 vs roll-p cfg=1
measure/ppl_*.log                     PPL-гейты (off/on, -b 1/512)
measure/backendops_*.log              test-backend-ops
measure/build_hip_*.log, build_cuda_final.log   логи сборок
measure/stash/mmq-q4kt-common.h.pph   заголовок p+hh (то, что вернулось в дерево)
measure/run_bench.py                  враппер выбора бинарника по $Q4KT_BIN
```

Пересобрать вариант `roll-p`: `Copy-Item bench\mmq_icache\variants\roll-p.h
D:\Ai_Progs\llama.cpp\ggml\src\ggml-cuda\mmq-q4kt-common.h` → `ninja -C
D:\Ai_Progs\llama.cpp\build-scratch ggml-hip` (и вернуть `stash/mmq-q4kt-common.h.pph`).

Воспроизведение гейта (база vs cfg=1):

```powershell
$env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\llama.cpp\build-scratch\bin;D:\Ai_Progs\rocm-sdk\bin;" + $env:PATH
py -3.11 bench\quiet_gate.py --rounds 2 --pairs 3 --gpu-max 40 --cpu-max 92 --spike-mult 1.5 --wait-timeout 600 --progress off `
  --base-env "GGML_Q4KT_MMQ=0" --cand-env "GGML_Q4KT_MMQ=1;GGML_Q4KT_MMQ_CFG=1" -- `
  D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-bench.exe -m D:\models_llm\gemma-side-cand.gguf -ngl 99 -fa 0 -p 512 -n 128 -r 2
```
