# Анализ второй ветки форка: `RDNA1_Doman` (2026-11-29)

Скачана и изучена ветка `fork/RDNA1_Doman` (HEAD `c880734`, автор `Doman_`).
Она **не является апстримом**: это параллельная ветка коллеги, построенная на базе
нашего же `main` (snapshot `50203b0` = «RDNA1 snapshot: cuSOLVER support files»)
плюс слияние более новой версии нашего main (`2fec08e`, родители
`5759f5b` + `50203b0`).

Проверено также отношение к апстриму: `origin/master` (`eb89ae3`) **является
предком нашего HEAD**, т.е. апстрим vosen/ZLUDA у нас уже включён; «48 чужих
коммитов» в их документе — это наши же snapshot-коммиты, а не upstream.

## Состояние ветки
- 61 собственный коммит сверх нашей базы; у нас — 173 коммита, которых в ней нет
  (наши последние фиксы cuSOLVER/LU, canonical cuBLASLt, восстановленные стабы,
  графы, инфраструктурный отчёт).
- Поэтому **мержить ветку целиком нельзя** — она отстаёт по нашим свежим фиксам;
  интересны только отдельные коммиты.
- Полный список их 61 коммита извлечён в
  [`docs/external/RDNA1_Doman_our_commits.md`](docs/external/RDNA1_Doman_our_commits.md).

## Самое интересное (по убыванию ценности)

### 1. bf16 GEMM: +56% (4.21 → 6.60 TF) через lazy-map — **главная находка**
Коммиты `8c66150`, `4ecbc0c`, `b3d0860`. Причина: у bf16 на gfx1010 в
`TensileLibrary_lazy_gfx1010.dat` **вообще нет BB_HPA-ветки**, поэтому bf16
уходит в HH (Half) ядра. Они сгенерировали 4 BB_HPA библиотеки Tensile 4.44.0
(`Cijk_{Ailk_Bjlk,Ailk_Bljk,Alik_Bjlk,Alik_Bljk}_BBS_BH`) и добавили ветку в
lazy map: **4.14→6.59 TF (1.59x), rel err 1.66e-3**, затем «SHIPPED» в продакшн
с бэкапом (`b3d0860`, full regression green).
Наш текущий bf16 GEMM = **4.40 TF** — значит потенциал ~**+50%**.
Инструменты извлечены: `tools/external/patch_lazy_bf16.py`,
`install_bf16_patch.py`, `bf16_verify.py`.
**Ограничение:** сгенерированные Tensile-библиотеки в репозиторий не попали
(пути `D:/Ai_Progs/...`, на этой машине отсутствуют). Для переноса нужно:
(a) быстрый тест — направить BB_HPA-ветку на уже существующие в наших
`hip/bin/rocblas/library` **`_fallback`** BB_HPA библиотеки (есть dat+hsaco для
gfx1010; медленные generic-ядра — надо мерить), либо (b) полная генерация
BB_HPA Tensile 4.44.0 под наш ROCm 10.1 (effort L, но результат подтверждён +56%).
Наш lazy map: `G:\zluda\hip\bin\rocblas\library\TensileLibrary_lazy_gfx1010.dat`
(есть), BB_HPA non-fallback библиотек нет, только `_fallback` (279 файлов, 54 MB).

### 2. PTX/ISA-трек RDNA1: shim-фиксы (коммиты `7ae5498`…`29971e7`, `2139293`)
- A1: `version`-ключ кэша теперь хэширует входы компилятора (shims+ockl+ptx_impl);
  `build-fast.cmd`.
- A2: `ZLUDA_DUMP_DIR`; shims для `ldmatrix x1/x1_trans`.
- A3: `ZLUDA_WAVE64` WGP/CU switch; корректные shim-семантики wave64
  (`shfl/ldmatrix` lane wrap + base, `sreg_laneid` mask); **вывод: полностью
  wave64 на уровне шима не исправить** (guest-код предполагает warp-структуру),
  но изменения реальны; `rebuild-shims.cmd` для локальной пересборки bitcode.
- A4: FMF (contract+reassoc) на fadd/fmul/fsub/fma — только корректность.
- A5.1: `cp.async` 16B как 2×i64 + nontemporal на L2-only загрузках — оставлено.
  A5.2: маппинг `cp.async wait_group/wait_all` → `s.waitcnt(0)` — **откатан**
  (замеры -1..2%).
Файлы: `ptx/lib/zluda_ptx_impl.cpp`, `ptx/src/pass/llvm/emit.rs`,
`pass/mod.rs`, `replace_instructions_with_functions.rs`, `ptx/src/lib.rs`.
Ценность: точность компиляции CUDA-ядер на RDNA1 (в т.ч. возможные ложные
результаты в редких kernels); риск средний — нужна полная пересборка nvcuda
(LLVM) + регрессия (phase2/llama/agents).

### 3. Исследовательский журнал (извлечён: `docs/external/RDNA1_Doman_experiments.md`, 345 строк)
Разделы: базовые замеры stock/tuned rocBLAS, треки A–G, перенос ядер RDNA2/3
(Tensile transfer), ZLUDA vs свежие CUDA, SASS/PR, ROCm 10.1 vs 10.2, API-пробелы,
аналоги-трансляторы, hetGPU/arXiv-обзор, llama.cpp-баттл (Vulkan/HIP/CUDA),
B1-план Tensile-генерации, gfx1010 ISA-матрица и потолки (9.75/19.5 TF).
Ключевые **зафиксированные тупики** (экономия времени):
- Tensile-перенос ядер с RDNA2/3 — NO-GO (4.1–4.5 TF против 5.5 tuned);
- «skinny» Tensile-тюнинг — -13..-29%;
- M=1 Tensile-ядра — тупик (ProblemSizeEqual не зарегистрирован, placeholder не
  выбирается, ядра не быстрее);
- `GGML_CUDA_FORCE_CUBLAS` — пустой путь для llama.cpp (Q4 не идёт через cuBLAS;
  принудительный fp16 GEMV = 8x трафика, 4x медленнее);
- gfx1010 не имеет тензорных ядер/MFMA; потолки fp32 9.75 TF / fp16 19.5 TF.

### 4. Свой GEMV M=1 hsaco-шим (`0a27d58`) — **перекрыто нашим решением**
lm_head 26.9→314.5 GB/s (**11.7x** на уровне ядра), strided-batched batch=1
intercept, fallback 36/36; но end-to-end decode **не изменился** (36.6 tok/s —
CPU-dispatch 91 мкс/оп). У нас это уже закрыто: Triton GEMV в `zluda_ops.auto`
(lm_head 12.2x, шаблон 2.06x) и CUDA-graph GraphDecoder (92–116 tok/s, снимает
именно CPU-оверхед). Файлы (`zluda_blas/hsaco/gemv_m1*`, `gemv.rs`) можно взять
как справку, но практической ценности поверх нашего пути нет.

### 5. CUDA-graph scaffolding WIP (`5759f5b`) — **перекрыто нами**
У нас capture/replay полностью работает (GraphDecoder, 8/8 токенов, 1.14–1.26x),
их WIP-каркас драйверных графов не нужен.

### 6. Пересечения, где мы уже впереди
`cublasSgemv_v2` (у нас реализован), `cublasSetMathMode` gap (у нас исправлен),
cuSOLVER/LU (наши фиксы после 50203b0 новее), RTX/конвертация — не применимо.

## План внедрения (рекомендация)
1. **P2a (быстро, 1–2 ч):** тест bf16 без Tensile-генерации: копия библиотеки
   rocBLAS → перепатченный lazy map с BB_HPA-веткой, указывающей на уже
   имеющиеся `_fallback` BB_HPA-ядра; замер bf16 GEMM через
   `ROCBLAS_TENSILE_LIBPATH` (бэкап + бенч `tools/external/bf16_verify.py`).
   Если fallback-ядра быстрее HH — лёгкий выигрыш; если нет — остаётся P2b.
2. **P2b (L, но подтверждено +56%):** сгенерировать BB_HPA Tensile-библиотеки
   (Tensile 4.44.0) под наш ROCm 10.1 и применить скрипт
   `tools/external/patch_lazy_bf16.py`, адаптировав пути; бэкап и регрессия.
3. **P1 (средний риск):** выборочно перенести PTX-shims (A1/A2/A4/A5.1 +
   wave64-семантики) на нашу ветку отдельными патчами, пересобрать nvcuda,
   прогнать phase2/train/llama + агентную матрицу; сравнить корректность/скорость.
4. **P3:** прочитать извлечённый журнал; GEMV-шим и graph-WIP не переносить.

## Извлечённые материалы
- `docs/external/RDNA1_Doman_our_commits.md` — оглавление 61 коммита для переноса.
- `docs/external/RDNA1_Doman_experiments.md` — исследовательский журнал/треки.
- `tools/external/patch_lazy_bf16.py`, `install_bf16_patch.py`, `bf16_verify.py`
  — рецепт bf16-патча (пути `D:/Ai_Progs/...` требуют адаптации).
- `tools/external/rebuild-shims.cmd` — локальная пересборка PTX-shims.
