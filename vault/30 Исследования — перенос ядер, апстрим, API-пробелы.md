---
tags:
  - апстрим
  - zluda
  - исследование
date: 2026-11-24
status: исследование
aliases:
  - "Перенос ядер"
  - "API-пробелы"
  - "ZLUDA vs CUDA"
  - "ROCm 10.1 vs 10.2"
  - "30 Исследования: перенос ядер, апстрим, API-пробелы"
  - "Исследования"
---

# 30 Исследования — перенос ядер, апстрим, API-пробелы

> [!info] Что внутри
> Пять разделов исходника, сведённые вместе, потому что все они отвечают на один вопрос: **что можно и нельзя получить от чужого кода**. §3 — перенос ядер RX 7000/9000 на gfx1010 (нельзя, arch-lock). §4 — ZLUDA против свежих CUDA (остаёмся на cu118). §5 — SASS в апстриме (апстрим его не планирует). §6 — наш ROCm 10.1 против 10.2.0 (остаёмся на 10.1). §7 — API-пробелы (бэклог).

## Короткий вердикт

> [!failure] Тупик
> **Прямой порт чужих ядер невозможен.** Чужие `.hsaco`/`.dat` gfx11/12 не встают на gfx1010 (arch-lock: предикат `Processor=gfx1010`, `e_flags` загрузчик отклонит). Порт ядер с MFMA/WMMA/v_dot4 возможен только как рерайт на `v_fma`/`v_pk_fma`/`v_fma_mix` — и его потолок равен уже стоящему tuned (fp32 8.2, HH→16). Пересборка hipBLASLt под gfx1010 практически не даёт выигрыша, Composable Kernel выпилен из таргетов апстрима. Рабочий путь один — Tensile-генерация под gfx1010 (трек B1 → [[25 Tensile и tuned rocBLAS]]).

## 3. Исследование: перенос ядер RX 7000/9000 на gfx1010 (2026-11-24)

Проверено по рантайму, tuned-пакету 7.1.1 и первоисточникам AMD/ROCm. Короткий вердикт: **чужие ядра не встанут, прямой порт невозможен — едем на Tensile-генерации под gfx1010.**

| Путь | Вердикт |
|---|---|
| Чужие `.hsaco`/`.dat` gfx11/12 → gfx1010 | Нет: arch-lock, разные ISA (предикат `Processor=gfx1010`, `e_flags` загрузчик отклонит) |
| Порт ядер с MFMA/WMMA/v_dot4 | Нет как порт; да как рерайт на `v_fma`/`v_pk_fma`/`v_fma_mix` — потолок = текущий tuned (fp32 8.2, HH→16) |
| Пересборка hipBLASLt под gfx1010 | Практически нет (ядра матричные по дизайну); выигрыш ~0 поверх нашего rocBLAS-фолбэка — вкладываться в B3/B4 |
| Composable Kernel | gfx1010 выпилен из таргетов апстрима; даже при сборке — только DL/DPP, проценты на conv (P2) |
| **Tensile-генерация под gfx1010 (трек B1)** | **Да, основной путь**: Tensile поддерживает (10,1,x); донорские конфиги + дотюнинг под LLM/SD-формы; нужно Tensile 7.1.x + GPU-время на боксе; цель +8–15% GEMM, HH→14–16 |
| Новый rocBLAS | Только парой с library; проверять `*gfx1010*` в library перед апгрейдом |

Приоритет: B1 → B2/B3 → остальное. Чужие ядра и CK не трогать.

Уточнение (идея отобрать только MAC-ядра без недоступных инструкций): бинарники всё равно arch-lock, но переносим **конфиги**, а не код — из донорских TensileLogic берём только решения с `MatrixInstruction=False` (без MFMA/WMMA/dot4): macro-tile, MI-геометрию заменить на MAC-эквивалент, GLVW/LDS-раскладки, Stream-K/persistent-настройки. Плюс проверить старые теги CK с DL-веткой `gfx101|gfx103` как донора для conv (трек D4). Первый шаг: скрипт-парсер выигравших MAC-решений из `TensileLibrary_Type_{SS,HH,HPA}_*gfx1010.dat` в стартовый TensileLogic YAML.

## 4. ZLUDA vs свежие CUDA (2026-11-24)

Наш форк = апстрим tip (`eb89ae3` = `v7-preview.21`, новее ничего нет — бэкпортить нечего). Заголовки свежие (cuBLAS 13.0.2, cuDNN 9.13.1, CUDA 13000), но рабочих entry points мало: cuBLAS 15, Lt 13 (эпилоги только DEFAULT/BIAS), cuDNN только legacy-conv (весь backend API — заглушки), cuFFT 32, cuSPARSE только SpMM, NVML 15, NVAPI стабы. SASS не исполняется вообще, из sm_90+ (wgmma/mbarrier/TMA) — ноль.

Главный вывод: **остаёмся на cu118 осознанно** — это последние колёса с низким PTX, который транслятор переваривает; в cu12x+ единственный PTX — newest-arch, SASS мы не едим. Обновление torch = переписывание PTX-бэкенда без выигрыша (матричных ядер всё равно нет).

Что болит уже сейчас (кандидаты в работу после A-трека): Lt-эпилоги GELU/SiLU помимо bias → `ERROR_NOT_SUPPORTED`; `MatmulDescGetAttribute`/`AlgoCheck` (torch их дёргает); cuDNN-backend graceful fallback на math вместо падения; `cusparseSpMV` (2 функции). Драйвер: нет VMM/TMA/pools — `expandable_segments` умрёт, чинится стабами.

## 5. SASS в апстриме: issues/PR (2026-11-24)

Апстрим SASS-исполнение **не планирует**: ни одного issue/PR про трансляцию SASS, вся работа с fatbin — выбор лучшего PTX (#569 merged, у нас уже есть + наши расширения; #495 живучесть при битом PTX; #388 `cuLibraryLoadData`; #398 fatbin v2). Открыт только #283 (линковка PTX, planned) — следить; #698 (dp4a mixed) — образец для наших PTX-пробелов. Симптомы SASS-only из тредов: Blender 4.2.8+ (лечится переименованием `kernel_sm_86.cubin.zst`, #146), YOLO11 `cuModuleGetFunction → NOT_FOUND` (#627: требовать `module_*.log` + греп `.ptx`), DLSS-cubin'ы с PTX внутри работают, чистый SASS (NGX) — за бортом (#87).

Вывод для нас: тащить нечего, курс «только PTX» (cu118 + `TRITON_PTXAS_PATH` + `ZLUDA_CC`) не меняем. Дешёвые wins: воркэраунд с переименованием cubin в troubleshooting; помнить про расхождение debug/release при отсутствии PTX (#495).

## 6. Наш ROCm 10.1 vs последний 10.2.0 (2026-11-24)

Наш стек с диска: ROCm Core 10.1.0, HIP 7.16, rocBLAS 5.7.0 (DLL подменена tuned 7.1.1 — в бинарнике `rocBLAS-rocm-7.1.1`), hipBLASLt 1.4.1 (без gfx1010-ядер), MIOpen 3.6.0, rocFFT 1.0.40, comgr 3.4.0; kpack-пакеты только gfx1010/1011/1012. Последний релиз AMD — **10.2.0** от 18.11.2026 (HIP 7.17, rocBLAS 5.8.0, MIOpen 3.6.2): gfx1010 в официальной матрице **отсутствует**, жив только как TheRock community-таргет (✅ build/sanity/release). Нового для gfx1010 в 10.2.0 нет: ни Tensile-ядер, ни hipBLASLt-ядер, ни CK-возврата, плюс известная проблема «ComfyUI lower performance on some Radeon GPUs».

Вердикт: **остаёмся на 10.1 + tuned 7.1.1**. Обновление даст почти ноль, а сломает много: stock 5.8.0 не подхватит tuned library (откат 7.8→~5 TF + риск `CUDA error` при смешивании), tuned-пакета под 5.8.0 не существует, HIP 7.17 потребует перевалидации всего RESULTS. Стек заморожен (сток в `rocblas.stock\`), дальше — B1/B2/B3/D1/D4.

## 7. API-пробелы после A-трека (бэклог, 2026-11-24)

1. **Lt-эпилоги**: только DEFAULT/BIAS, остальное `NOT_SUPPORTED` (`zluda_blaslt/src/impl.rs:429-452`; маппинг полный в `zluda_common/src/lib.rs:789-831`). rocBLAS epilogue-fusion недоступен через `gemm_ex` → только второй HIP-кернел как `add_bias`. План: `epilogue.rs` (pointwise RELU→GELU_BIAS→RELU→GELU), тесты в `smoke/lt_debug.py`. Средняя.
2. **DescGet/AlgoCheck/Init**: данные уже хранятся в `descs()/layouts()` — Get тривиален; Check/Init — синтетика вокруг `FALLBACK_ALGO_MAGIC`. Низкая. Разблокирует autotune/heuristic.
3. **cuDNN-backend**: держать честный `NOT_SUPPORTED` + версии (детект torch не ломать), плюс `ConvolutionBiasActivationForward` как композиция `ConvolutionForward+OpTensor`. Низкая. SDPA/conv откатятся на math/MIOpen вместо падения.
4. **SpMV**: клон SpMM-пути на `rocsparse_spmv*` (биндинги есть, `rocsparse-sys`), дескрипторы готовы. Низкая. Разблокирует `sparse.mv`/GNN.
5. **VMM/pools/TMA**: TMA/Upload — честные стабы (HW нет); pools 1:1 (`hipMemPool*` есть в `hip_runtime-sys`) — низкая; VMM 5 функций — средняя+. Снимает падения `expandable_segments`/graphs.

## Что из этого реально понадобилось

- **cu118 остаётся** — это последние колёса с низким PTX, который транслятор переваривает; обновление torch = переписывание PTX-бэкенда без выигрыша (матричных ядер всё равно нет). Проверено позже на практике: CUDA-бэкенд llama.cpp собрали на 13.2 с `-DCMAKE_CUDA_ARCHITECTURES=86-virtual` (PTX-only) — концепция подтверждена, но pp оказался медленнее HIP и Vulkan ([[33 llama.cpp-баттл (OmniCoder-9B)]]).
- **ROCm 10.2.0 не берём** — gfx1010 в официальной матрице отсутствует, нового для него нет, а stock 5.8.0 не подхватит tuned library (откат 7.8→~5 TF + риск `CUDA error` при смешивании).
- **API-пробелы из §7** частично закрыты позже: `cublasSgemv_v2` реализован ([[22 GEMV M=1 в ZLUDA]]), `cublasStrsm_v2`/`Dtrsm_v2` + `getrf/getrsBatched` — причина падений `torch.linalg`, а не отсутствие cuSOLVER ([[80 Открытые задачи]]). Остальное (Lt-эпилоги, DescGet/AlgoCheck, cuDNN-backend, SpMV, VMM/pools) — открыто.
- **SASS-путь закрыт**: апстрим не планирует трансляцию SASS, курс «только PTX» не меняем. Дешёвый воркэраунд на будущее — переименование `kernel_sm_*.cubin` в troubleshooting.

## Связанное

- Что уже закрыто по этим направлениям: [[40 Тупики и почему (сводка)]] §5.
- Аналоги и hetGPU как источники идей: [[31 Аналоги и hetGPU]].
- arXiv-обзор, из которого взяты ссылки: [[32 arXiv-обзор и Ginkgo]].
- Открытые API-пробелы: [[80 Открытые задачи]].
