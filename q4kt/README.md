# Q4_K_T: транспонированная раскладка Q4_K для gfx1010 + MMV-ядро

Патч к llama.cpp (ветка `ggml-hip`, gfx1010 / RDNA1) и упаковщик GGUF.
Значения весов **не меняются** — меняется только физический порядок байт в блоке,
поэтому качество модели идентично исходному Q4_K (проверено: обратная перепаковка
даёт побайтово тот же файл, SHA256 совпадает).

## Что измерено (gemma-2b-it Q4_K_M, RX 5700 XT, native HIP)

| вариант | tg128 (decode) | pp512 (prefill) | pp2 | pp4 | pp8 |
|---|---|---|---|---|---|
| Q4_K (как есть) | 143.1 | **819.2** | 183.9 | 246.3 | 324.3 |
| Q4_K_T без MMV | 157.7 | 629.3 (−23%) | 32.3 | 60.9 | 94.5 |
| **Q4_K_T + MMV (T=8)** | 157.4 | **801.7 (−2.1%)** | — | — | **389.0** |
| **Q4_K_T + MMV (T=2)** | **157.8** | 652.9 | **208.1** | **325.7** | 364.8 |

Итого: **decode +10.2%**, prefill −2.1% (было −23% до MMV), а на малых M
(M = число токенов за вызов) ядро **обгоняет штатный Q4_K**: pp2 +13%, pp4 +32%, pp8 +20%.
Диапазон M = 2…8 — это верификация спекулятивного декодирования (EAGLE/MTP).

Качество: `llama-perplexity -c 512 -b 1` = **2.6599** (как у базы 2.6694, разница в fp-шуме);
`-b 8` 2.6799, `-b 16` 2.6808, `-b 512` 2.6726. `rel_fro` ядра против CPU-эталона в float64 —
**1.3e-7…3.0e-7**, one-hot пробы по всем 256 позициям и k-блокам — **ровно 0.0**.

## Идея

**1. Транспонированная раскладка.** Обычный Q4_K хранит блоки 144 Б как
`(row, k-block)`; здесь — `(k-block, row)`, и `lane` ядра соответствует выходной строке.
Соседние lane читают соседние 16 Б, то есть загрузка весов идёт непрерывно:
проба той же раскладки даёт **421.7 ГБ/с = 100% измеренного потолка карты**
против 364.5 ГБ/с у row-major. Декод при этом почти бесплатен (98–99.8% пробы
против 8–11% потерь в row-major).

**2. MMV (multi-token) с отложенным деквантом.** Вместо восстановления каждого веса в fp16
считается `A_s = Σ q·x` по распакованным int4 и `S_s = Σ x` (общая для всех строк группы),
а метаданные применяются **после** накопления группы: `y += a_s·A_s + b_s·S_s`.
Распаковка — `v_and_or_b32` + `v_pk_add_f16(−1024)`, умножение — `v_fma_mix_f32`
(fp16-операнды, **fp32-аккумулятор**). Активации лежат в LDS и переиспользуются всеми lane.

Почему не через CUDA/PTX: в PTX **нет** mixed-FMA `half2×half2 → fp32` (проверено `ptxas`:
`fma.rn.f32.f16x2` отвергается). Поэтому ядро обязано быть нативным HIP.

## Изменённые файлы llama.cpp

| файл | что сделано |
|---|---|
| `ggml/include/ggml.h` | новый тип `GGML_TYPE_Q4_K_T = 44`; декларации `dequantize_row_q4_K_T`, упаковщиков метаданных |
| `ggml/src/ggml.c` | регистрация типа: `type_traits` (blck 256 / 144 Б), `to_float`/`from_float` → `GGML_TYPE_COUNT` (тип GPU-only) |
| `ggml/src/ggml-quants.c` | `dequantize_row_q4_K_T`, `quantize_row_q4_K_T_ref`, упаковка/распаковка 12-битной пары `s|m<<6` |
| `ggml/src/ggml-quants.h` | прототипы к предыдущему |
| `ggml/src/ggml-cpu/ggml-cpu.cpp` | CPU `supports_op` → **false** для MUL_MAT/GET_ROWS (честный отказ, а не мусор: строковая `to_float` для транспонированной укладки невозможна) |
| `ggml/src/ggml-cuda/mmvq-q4kt.cu` | **новое**: GEMV (M=1) + MMV `mul_mat_vec_q4kt_multi_kernel<T,R,NW,MINW>` (T=2/4/8/16, R=1/2), авто split-K с детерминированным двухпроходным сведением |
| `ggml/src/ggml-cuda/mmvq-q4kt.cuh` | **новое**: декларации |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | диспетчеризация `Q4_K_T` → ядра; деквант в F16 для больших M |
| `ggml/src/ggml-cuda/getrows.cu` | `GET_ROWS` для `Q4_K_T` (нужен для эмбеддингов) |
| `ggml/src/ggml-cuda/CMakeLists.txt` | `mmvq-q4kt.cu` в сборку |
| `ggml/src/ggml-hip/CMakeLists.txt`, `ggml/cmake/common.cmake` | флаги сборки HIP-бэкенда (gfx1010) |

## Сборка

```bat
:: 1. наложить патч на свой чекаут llama.cpp
cd <путь-к-llama.cpp>
git apply --3way D:\Ai_Progs\Zluda\q4kt\patch\llama-cpp-q4kt.patch
::    (или скопировать q4kt\kernel\mmvq-q4kt.cu/.cuh в ggml\src\ggml-cuda\)

:: 2. собрать HIP-бэкенд (полный reconfigure не нужен, если каталог уже HIP)
cmd /c '"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul && ^
  ninja -C <путь-к-llama.cpp>\build-scratch ggml-hip llama-bench llama-perplexity'
```

## Конвертация модели

```bat
:: перепаковать все Q4_K-тензоры в транспонированную раскладку
py -3.11 q4kt\tools\q4kt_pack.py --in gemma-2b-it.Q4_K_M.gguf --out gemma-2b-it.T.gguf --mode all
:: точечно: только gate/up, исключив эмбеддинг
py -3.11 q4kt\tools\q4kt_pack.py --in M.gguf --out M.T.gguf --mode all --exclude token_embd
:: проверить, что получилось, и откатить (обратная перепаковка = побайтово исходник)
py -3.11 q4kt\tools\q4kt_pack.py --in M.gguf --list
py -3.11 q4kt\tools\q4kt_pack.py --in M.T.gguf --out M.back.gguf --reverse
```

**Важно: `token_embd` транспонировать нельзя.** В моделях с tied embeddings он же выходной
слой, и транспозиция стоит ~20 мс на каждый вызов декода (−77% tok/s) — причём это **не ядро**
(заглушка ядер не меняет результат), а внутренняя копия тензора в llama.cpp. Исключайте его
через `--exclude token_embd`, либо (если `output.weight` отдельный) транспонируйте только выход.

## Запуск и проверка

```bat
:: native HIP требует stock rocblas первым в PATH, иначе 0xC0000139 ещё до --help
set PATH=D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;%PATH%

llama-bench -m M.T.gguf -ngl 99 -fa 0 -p 512 -n 128 -r 3
llama-bench -m M.T.gguf -ngl 99 -fa 0 -p 4  -n 1            :: M=4 (спекулятивная верификация)
llama-perplexity -m M.T.gguf -f <текст> -c 512 -b 1        :: сверить с базой
```

Ожидаемые ориентиры (gemma-2b Q4_K_M): `tg128 ≈ 157–158`, `pp512 ≈ 795–802`,
`pp4 ≈ 326`, PPL `≈ 2.660`.

## Откат

```bat
cd <путь-к-llama.cpp>
git checkout -- ggml/include/ggml.h ggml/src/ggml.c ggml/src/ggml-quants.c ^
  ggml/src/ggml-quants.h ggml/src/ggml-cpu/ggml-cpu.cpp ggml/src/ggml-cuda/ggml-cuda.cu ^
  ggml/src/ggml-cuda/getrows.cu ggml/src/ggml-cuda/CMakeLists.txt
del ggml\src\ggml-cuda\mmvq-q4kt.cu ggml\src\ggml-cuda\mmvq-q4kt.cuh
ninja -C build-scratch ggml-hip
```
Модель при этом остаётся транспонированной и станет нечитаемой — держите исходный GGUF.

## Ограничения и что осталось

- **PreMerge: prefill −2.1%** относительно штатного Q4_K (было −23% до MMV; отыграно 91% провала).
  Полностью закрывается только MMQ-ядром по `Q4_K_T` — не сделано.
- **Тип GPU-only**: CPU-фолбэка нет (строковая деквантизация невозможна из-за укладки).
- **Правило выбора T**: по данным свипа `M ≤ 4 → T=2, иначе T=8`. В патче уже есть
  авто-выбор, но при `ncols ≤ 16 → T=2` он на M=8…16 субоптимален (T8: 389 против 365 при M=8).
- **split-K**: `ks = ceil(nkb / kb_per_split)` — обязательно проверять, что
  `ks · kb_per_split == nkb` покрывает все срезы. Непокрытые срезы не пишут partials,
  и reduce прибавляет неинициализированную память (этот баг был пойман по PPL 2.86 вместо 2.66).
- **Не переносится на CUDA-путь**: нужен mixed-FMA, которого нет в PTX. Только нативный HIP.

## Где лежат сырые результаты

- `results/m-sweep.txt` — полный M-свип (pp1…pp512, tg128) для base / T без MMV / T2 / T4 / T8.
- `results/MMV-notes.md` — заметки по реализации MMV: что пробовалось, где грабли, замеры по формам.
