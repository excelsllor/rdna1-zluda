# Анализ второй ветки форка: `RDNA1_Doman` (2026-11-29)

Скачана и изучена ветка `fork/RDNA1_Doman` (HEAD `c880734`, автор `Doman_`).
Она **не является апстримом**: это параллельная ветка коллеги, построенная на базе
нашего же `main` (snapshot `50203b0` = «RDNA1 snapshot: cuSOLVER support files»)
плюс слияние более новой версии нашего main (`2fec08e`, родители
`5759f5b` + `50203b0`).

Проверено также отношение к апстриму: `origin/master` (`eb89ae3`) **является
предком нашего HEAD**, т.е. апстрим vosen/ZLUDA у нас уже включён; «48 чужих
коммитов» в их документе — это наши же snapshot-коммиты, а не upstream.

> **Обновление 2026-12-10.** Ветка ушла вперёд: HEAD `1053745`, 197 уникальных
> коммитов над merge-base (`e7f791e`), у нас в `rdna1-gfx1010` — 195.
> Разделы ниже — снимок 2026-11-29; актуальный статус внедрения — в разделе
> «Статус внедрения (2026-12-10)» в конце документа. Кратко: A1/A2
> (кэш-ключ компилятора + `ZLUDA_DUMP_DIR`) и **GEMV M=1 внедрены** (пункты 4/5
> ниже устарели), TF32 MMA и VMM сделаны на нашей стороне; bf16 lazy-map
> BB_HPA по-прежнему не переносится (сгенерированных Tensile-артефактов в
> ветке нет), q4kt/MMQ не переносим (llama.cpp у нас Vulkan-путём).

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


## Статус внедрения (2026-11-29, после анализа)

### Внедрено
1. **PTX-shim правки из RDNA1_Doman перенесены на нашу ветку**
   (`ptx/lib/zluda_ptx_impl.{cpp,bc}`, `ptx_impl_constrained.bc`,
   `ptx/src/pass/llvm/emit.rs`, `ptx/src/pass/mod.rs`,
   `replace_instructions_with_functions.rs`, `ptx/src/lib.rs`,
   `rebuild-shims.cmd`). nvcuda пересобран (`build-env.cmd`,
   1m03s), регрессия пройдена:
   - `bench/matmul_correctness.py`: **19/19 PASS**;
   - `bench/attn_fused_test.py`: логиты err 0.0/0.0215, **110.8 tok/s (1.255x)**
     — без изменений/регрессий;
   - `gpu_sanity`: норма.
   Изменения коммитятся в исходники (DLL пересобирается локально).

2. **bf16: Tensile lazy-map перенести напрямую не удалось** — в нашем
   ROCm 10.1 нет Tensile-генератора (`TensileCreateLibrary`), а их
   сгенерированные библиотеки не входят в ветку; к тому же non-fallback формат
   `.co` — это контейнер `CCOB`, а единственные имеющиеся у нас BB_HPA-ядра —
   `_fallback` в формате ELF `.hsaco` (переименование не совместимо).
   **Взамен внедрена framework-эмуляция bf16 через fp32**
   ([`zluda_ops/bf16_emul.py`](zluda_ops/bf16_emul.py)): патчит
   `torch.mm/bmm/matmul/addmm`, оператор `@` (через `Tensor.__matmul__`),
   `Tensor.mm/bmm` и `F.linear` для пар bf16×bf16 — считает в fp32 и возвращает
   bf16. Замеры (`bench/bf16_emul_bench.py`, артефакт
   `bench/results/bf16_emul.json`):

   | размер | native bf16 | fp32-эмуляция | ускорение |
   |---|---|---|---|
   | 1024 | 4.42 TF | 4.64 TF | 1.05x |
   | 2048 | 4.17 TF | 6.52 TF | **1.56x** |
   | 4096 | 4.27 TF | 7.50 TF | **1.76x** |
   | 8192 | 4.33 TF | 8.12 TF | **1.88x** |

   Точность: rel err совпадает с bf16-выходом (расхождение native vs emul
   <= 4.2e-3). Это **лучше их Tensile-патча (+56%)** на больших формах.
   Компромисс: операнды временно в fp32 (пиковая память 2x на matmul; веса
   остаются bf16), поэтому режим opt-in (`install()`/`ZLUDA_BF16_EMUL=1`),
   для VRAM-тесных моделей — только prefill/GEMM-пути.

### Не внедрено (осознанно)
- GEMV M=1 hsaco-шим — перекрыт нашим Triton GEMV + CUDA-graph decode;
- CUDA-graph WIP-каркас — перекрыт работающим GraphDecoder;
- Tensile transfer/skinny-tuning — зафиксированные тупики (NO-GO).

### Перезапуск драйвера
Не выполнен: процесс DSH не под администратором, а `Disable/Enable-PnpDevice`
(и `pnputil /restart-device`) требуют elevation; UAC в этой сессии недоступен.
GPU при этом здоров (`gpu_sanity` OK). Для перезапуска драйвера нужен запуск
терминала от имени администратора (или перезагрузка).

## Полный post-PTX регресс (2026-11-29, после переноса shim-правок и пересборки nvcuda)

Прогон `tools/post_ptx_regression.ps1` (все тесты под GPU-lock, артефакт
`bench/results/post_ptx_regression.json`):

| Тест | Результат |
|---|---|
| GPU CI gate (`regression_gate.py --tag ci-20261129-230036`) | **PASS**, checks=36, bad=0, regressions=0 |
| phase2 kernels | **9/9 PASS** |
| shim smoke | **4/4 PASS** |
| train suite | **7/7 PASS** |
| matmul correctness | **19/19 PASS** (fp16/bf16/fp32/addmm/bmm) |
| infra probe | **20/25** (ожидаемо: BN/LSTM/GRU, fp64 Dgemm, прочее) |
| cudagraph_quick | eager 25.3 tok/s → graph 89.5 → **graph+fused 114.7 tok/s** (8.718 ms/tok), tokens equal 8/8, launch 2.63x |
| llama.cpp F16 `-fa 0` | pp64 **3154.8 ± 28.3 t/s**, tg8 **187.9 ± 1.5 t/s** |

Вывод: PTX/ISA-порт (8 файлов, +233/−22) и пересобранный `nvcuda.dll` не внесли
регрессий ни в ядра, ни в обучение, ни в графики/логиты, ни в llama.cpp-путь.

## Статус внедрения (2026-12-10)

Ветка `fork/RDNA1_Doman` = `1053745`; новых чужих коммитов сверх прошлого анализа
(61) стало 197, в основном вокруг llama.cpp q4kt и bf16 lazy-map. Итог ревизии:

### Внедрено у нас
1. **A1/A2 (кэш-ключ компилятора + дамп)** — `llvm_zluda/src/compile.rs`
   (`baked_inputs()`), `zluda/src/impl/module.rs` (`compiler_inputs` = blake3 от
   baked-биткодов PTX/OCML/LD-шимов, `wave64` в ключе, `ZLUDA_DUMP_DIR`),
   `zluda/src/impl/driver.rs` (`ZLUDA_ERRLOG` для `cuGetProcAddress`).
   Проверено: свежий `bench/tf32_mma_test.py` с `ZLUDA_DUMP_DIR` даёт 7 модулей
   (`zluda_0000…0006_{asm,elf,linked.ll,opt.ll,o}`).
2. **GEMV M=1** — перенесены `zluda_blas/hsaco/gemv_m1.hip`,
   `gemv_m1_gfx1010.hsaco` (реальный gfx1010 ELF, 24,504 B) и `zluda_blas/src/gemv.rs`;
   в `impl.rs` добавлены intercept-хуки `mv`- и `addmm`-layout'ов для
   `gemm_ex`/`gemm_batched_ex`/`gemm_strided_batched_ex`. Замеры addmm M=1:
   fp16 2048² 2.0x, 8192×2048 15.4x, 1024×16384 7.4x; bf16 17.5x / 20.2x / 42x;
   fp32 без изменений. Управление: `ZLUDA_GEMV_M1=0`, `ZLUDA_GEMV_TRACE=1`,
   `ZLUDA_GEMV_HSACO=<path>`. Деплой: `tools/deploy_shims.ps1`
   (versioned-копии `cublas64_11.dll` и др., которые грузит `zluda_redirect`).
3. **TF32 MMA (наше, в ветке отсутствует)** — `mma.sync.aligned.m16n8k8`
   `.tf32` в парсере/эмиттере/шиме, `bench/tf32_mma_test.py` (max_rel 0.0 против
   усечённого эталона).
4. **VMM (наше)** — полный lifecycle `cuMemCreate/AddressReserve/Map/SetAccess`
   через HIP, `bench/vmm_test.py` PASS.

### Не внедрено
- **bf16 lazy-map BB_HPA**: в ветке патч помечен SHIPPED, но сгенерированные
  библиотеки Tensile 4.44 в git отсутствуют (пути `D:/Ai_Progs/...`); у нас есть
  только `_fallback` BB_HPA-ядра. P2a (тест через `ROCBLAS_TENSILE_LIBPATH`)
  остаётся возможным, P2b (генерация Tensile) — нет генератора в ROCm 10.1.
- **q4kt / MMQ / Q4_K_T / RGA** — это llama.cpp HIP-путь; наш llama.cpp работает
  через Vulkan, поэтому перенос не имеет смысла на текущей архитектуре.
- **wave64 (A3)** — в ветке закрыто: guest-код предполагает warp-size 32,
  на уровне шима не чинится.
- **CUDA-graph G4** — перекрыто нашим работающим GraphDecoder; вывод ветки
  полезен как подтверждение: графы снимают только dispatch мелких операций
  (4.75x на 300 мелких op, 0.99x на 96 decode-matvec), а не «6x на всё».

### Факты из ветки, которые стоит помнить
- Апстрим независимо принял bf16 lazy-map правку (журнал `1053745`).
- Q4_K_T транспонированный layout: decode +8.7% (140.1→152.3 tok/s, lossless,
  PPL 2.6599), prefill −23% до MMQ.
- q4kt-MMV: tg128 +10.2% (157.7 vs 143.1), pp512 801.7.
- `ZLUDA_WAVE64` не даёт выигрыша и ломает корректность; дефолт — CU/wave32.
