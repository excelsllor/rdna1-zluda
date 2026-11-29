# Журнал экспериментов — ZLUDA RDNA1 (RX 5700 XT)

Карта: AMD Radeon RX 5700 XT (gfx1010, 40 CU, 8 ГБ).
Стек: `torch 2.7.1+cu118` + `triton-windows 3.3.1.post21`, рантайм `D:\Ai_Progs\rocm-sdk`, лаунчер `run-zluda.cmd`.
Сборка: `cargo xtask zip --release` от 2026-11-24 (~18.5 мин), `nvcuda.dll` 76 МБ, `zluda.zip` 38 МБ.
Репозиторий: `main` = `0121d94` (подтянуто 2026-11-24; друг убрал стек HIP 6.4, оставлен только ROCm 10.1 + tuned rocBLAS 7.1.1; `run-zluda-gemm.cmd` удалён апстримом).
Протокол: каждый замер — 3 прогона из коробки, в среднее. Кэши `TRITON_CACHE_DIR` / `TORCHINDUCTOR_CACHE_DIR` изолированы.
Сборка: итерации через `build-fast.cmd` (только нужные пакеты), полный `cargo xtask zip --release` — только перед записью результата в журнал.

## 0. Базовый замер «из коробки» (свой, средний из 3) — 2026-11-24

`cuda_check.exe`: всё `OK`, кроме `nvapi` (`Library check not implemented` — ожидаемо, информационное).
MIOpen при старте: `Warning: CK grouped conv library not found for device gfx1010` — запомнить для трека D4.
Важно: в `D:\Ai_Progs\rocm-sdk` стоит **стоковый** `rocblas.dll` (fallback Tensile-ядра), tuned 7.1.1 ещё не ставился (трек B1).
Замеры друга на тюненых ядрах (подтверждены обновлённым RESULTS, без изменений): fp32 8.13–8.18, fp16 6.93–6.96, bf16 4.42, HH 10.4–12.7.

| Метрика | Прогон 1 | Прогон 2 | Прогон 3 | Среднее (своё) | Эталон RESULTS (tuned) |
|---|---|---|---|---|---|
| matmul fp32 1024, TFLOPS | 4.61 | 4.67 | 4.57 | **4.62** (0.47 мс) | — |
| matmul fp32 2048, TFLOPS | 5.10 | 5.10 | 5.09 | **5.10** (3.37 мс) | — |
| matmul fp32 4096, TFLOPS | 5.12 | 5.12 | 5.12 | **5.12** (26.84 мс) | 8.13–8.18 / stock 4.85 |
| matmul fp16 1024, TFLOPS | 3.75 | 3.74 | 3.74 | **3.74** (0.57 мс) | — |
| matmul fp16 2048, TFLOPS | 3.95 | 3.95 | 3.94 | **3.95** (4.35 мс) | — |
| matmul fp16 4096, TFLOPS | 4.01 | 4.01 | 4.00 | **4.01** (34.31 мс) | 6.93–6.96 / stock 4.21 |
| matmul bf16 1024, TFLOPS | 2.86 | 2.73 | 2.72 | **2.77** (0.78 мс) | — |
| matmul bf16 2048, TFLOPS | 2.80 | 2.80 | 2.80 | **2.80** (6.14 мс) | — |
| matmul bf16 4096, TFLOPS | 2.81 | 2.81 | 2.80 | **2.81** (48.96 мс) | 4.42 / stock 2.32 |
| correctness fp32, max err | 0.00008 | 0.00008 | 0.00008 | **0.00008** | — |
| correctness fp16, max err | 0.03125 | 0.03125 | 0.03125 | **0.03125** | — |
| Triton FA fwd s=512, мс | — | — | — | 1 прогон: **0.45** (math 0.79) | 0.48 |
| Triton FA fwd s=1024, мс | — | — | — | 1 прогон: **1.15** (math 2.89) | 1.08 |
| Triton FA fwd s=2048, мс | — | — | — | 1 прогон: **3.10** (math 9.35) | 3.09 |
| Triton FA fwd+bwd s=512, мс | — | — | — | 1 прогон: **1.34**, err 0.0020/0.0020 | 1.42 |
| Triton FA fwd+bwd s=1024, мс | — | — | — | 1 прогон: **3.61**, err 0.0010/0.0039 | 3.70 |
| Triton FA fwd+bwd s=2048, мс | — | — | — | 1 прогон: **10.99**, err 0.0020/0.0039 | 10.92 |

Вывод: цифры совпадали со строкой «ROCm 10.1 stock» из RESULTS (4.85 / 4.21 / 2.32). Разрыв до tuned (8.18 / 6.96 / 4.42) — это трек B1, самый быстрый выигрыш: +60% fp32 одной заменой dll+library.

## 0b. Замер на tuned rocBLAS 7.1.1 (свой, средний из 3) — 2026-11-24

Пакет `likelovewant/ROCmLibs v0.7.1.1` (`gfx1010-xnack-gfx1011-xnack-gfx1012-xnack-.7z`, 19 МБ → 280 файлов / 82 МБ).
Сток забекаплен в `D:\Ai_Progs\rocm-sdk\bin\rocblas.stock\` (dll 21 МБ + 330 файлов). Заменено **парой**: `rocblas.dll` 21→25.7 МБ, `library` 330→279 файлов (начисто).
Важно: первая попытка (копирование поверх стока) роняла bf16 с `CUDA error <unknown>` в `cublasGemmEx(R_16BF)`; после вычистки library и заливки начисто bf16 заработал. Вывод: library смешивать нельзя.

| Метрика | Прогон 1 | Прогон 2 | Прогон 3 | Среднее (своё) | До (сток) | Эталон RESULTS |
|---|---|---|---|---|---|---|
| matmul fp32 4096, TFLOPS | 7.80 | 7.81 | 7.81 | **7.81** (17.60 мс) | 5.12 | 8.13–8.18 |
| matmul fp16 4096, TFLOPS | 6.68 | 6.68 | 6.67 | **6.68** (20.58 мс) | 4.01 | 6.93–6.96 |
| matmul bf16 4096, TFLOPS | 4.21 | 4.20 | 4.22 | **4.21** (32.61 мс) | 2.81 | 4.42 |
| matmul fp32 2048, TFLOPS | 7.35 | 7.35 | 7.35 | **7.35** (2.34 мс) | 5.10 | — |
| matmul fp16 2048, TFLOPS | 6.11 | 6.11 | 6.12 | **6.11** (2.81 мс) | 3.95 | — |
| matmul bf16 1024, TFLOPS | 4.19 | 4.05 | 4.04 | **4.09** (0.52 мс) | 2.77 | — |
| correctness fp32, max err | 0.00011 | 0.00011 | 0.00011 | **0.00011** | 0.00008 | — |
| correctness fp16, max err | 0.03125 | 0.03125 | 0.03125 | **0.03125** | 0.03125 | — |

Вывод: +53% fp32, +67% fp16, +50% bf16. До эталона друга не хватает ~4%: 7.81 vs 8.18, 6.68 vs 6.96, 4.21 vs 4.42 — вероятно, фиксированный clock-профиль (трек D1, у нас дефолтные clocks). Следующий шаг: B1-доточка Tensile под LLM-формы + D1 roofline/мониторинг sclk.

## 1. Треки доработки (отсюда берём задачи)

| # | Трек | Что делаем | Ожидаемый эффект |
|---|---|---|---|
| A1 | Компилятор | Версия шимов в ключе кэша (`module.rs`) | Воспроизводимость, нет stale-кернелов |
| A2 | Компилятор | `ZLUDA_DUMP_DIR` + добить `ldmatrix` (`x1/m16n16/x8_trans`) | Отладка минут вместо часов |
| A3 | Компилятор | Переключатель WGP (wave64) vs CU (wave32) | +10–30% на LDS-тяжёлых FA |
| A4 | Компилятор | Fast-math на FMA-цепочках softmax | +5–15% на math-heavy участках |
| A5 | Компилятор | `cp.async`: 2×i64 + `nontemporal`, затем `s.waitcnt` | Убрать пузыри GMEM→LDS |
| B1 | GEMM | Tuned rocBLAS 7.1.1 + доточка SS/HH_HPA/HH под LLM/SD формы | 5.12→8.1+, HH → 14–16 TF |
| B2 | GEMM | GEMV/skinny GEMM (M=1..32), цель 70–80% от 448 ГБ/с | Декод LLM, ток/с |
| B3 | GEMM | Снять гейт batched в Lt-фолбэке | Батч-инференс кратно |
| B4 | GEMM | Fused эпилоги bias/activation/residual | +5–15% на линеарах |
| B5 | GEMM | BF16-эмуляция convert-once-per-tile | 2.81 → 6–7 TF |
| B6 | Квант | int8 unpack→fp16, int4 weight-only, GGUF k-quants | Крупнейшая победа для 8 ГБ |
| C1 | Внимание | FA в `op/nn.Module` + SDPA-API (GQA/MQA, окно, varlen) | Разблокирует обучение/инференс |
| C2 | Внимание | Autotune-сетка RDNA1 + WGP-эксперимент | +5–20% на кернелах |
| C3 | Внимание | Flash-decoding split-KV + LSE-merge | 1.5–2x декода при KV≥4k |
| C4 | Внимание | Fused RMSNorm/LayerNorm+RoPE+SwiGLU/softmax/chunked CE | −5–15% времени, память логитов /chunk |
| D1 | Инфра | Roofline + регрессии + мониторинг sclk/mclk + JSON | База для всех решений |
| D2 | Память | Матрица `PYTORCH_HIP_ALLOC_CONF` + `bench/vram_pressure.py` | Минус OOM при свободной памяти |
| D3 | Память | HIP Graphs для декода | Снятие launch-overhead |
| D4 | SD | Квалификация ComfyUI (solver/perf-db, VAE-tiling; апстрим: ComfyUI 0.45, `venv-comfy`, GGUF, `extra_model_paths.yaml`, рестарт драйвера через `pnputil`) | Измеримый UNet-спид |
| D5 | Память | Оффлоад + checkpointing + streaming safetensors | Модели >8 ГБ |
| D6 | Дистрибуция | Wheels/Docker + CI на GPU | Нет dll-mismatch |

## 2. Журнал изменений (пишем сюда каждый шаг)

## Замеры 2026-11-25 (PCIe 4.0 x16, merged 1211bc2, tuned rocBLAS 7.1.1)

cuda_check: всё OK (nvapi — ожидаемо). correctness fp32/fp16/bf16 err 0.00005/0.03116/0.23880; trans_dot err ≤0.00098; known K-loop 68.36 на месте.

**matmul 4096 (3 прогона):** fp32 7.85/7.86/7.83 (ср. 7.85); fp16 6.71/6.71/6.70 (ср. 6.71); bf16 4.24/4.22/4.22 (ср. 4.23). Полностью: 1024 — 6.46/6.40/6.38, 5.31/5.28/5.25, 4.08/4.04/4.03; 2048 — 7.36×3, 6.13/6.13/6.11, 4.13/4.11/4.11.

**Triton FA (B1H8D64):** fwd 0.47/1.12/3.14 мс (math 0.64/1.81/7.48); fwd+bwd 1.42/3.68/11.01 мс; err ≤0.0020/0.0039.

**fp16 accumulation (`bench/fp16_acc.py`):** без оверрайда 4096 — 13.34 TF (err 8.6), 2048 — 7.00, 1024 — 0.93, linear 0.89 мс; с `tensile_overrides/gfx1010_hh.csv` 4096 — 14.42 TF, 2048 — 7.11 (горячий) / **16.41 TF холодный** (1.05 мс), 1024 — 1.13, linear — 0.35 мс. Эталоны друга: 12.9/17.94/16.73.

**GEMV Triton (`bench/gemv.py`, N=K=4096):** fp16 m=1/4/8/16/32: 252/243/231/164/78 ГБ/с (56/54/52/37/18%); fp32: 302/294/282/156/73 ГБ/с (67/66/63/35/16%). torch baseline: fp16 ~108, fp32 ~150 ГБ/с.

**flash-decode (`bench/flash_decode.py --quick`):** m=1: n=1024 0.148 мс (14.2 ГБ/с, 2.75x), n=2048 0.174 мс (24.1 ГБ/с, 2.93x), n=4096 0.198 мс (42.4 ГБ/с, 3.14x); m=8 n=4096 causal 0.190 мс (44.1 ГБ/с, 4.06x). worst rel err 4.55e-04.

Протокол замеров — раздел 0. Сборка: итерации через `build-fast.cmd`, полный `zip --release` — только перед записью в журнал. Рантайм: `ZLUDA_HIP_PATH=D:\Ai_Progs\rocm-sdk` (после мержа порт `run-zluda.cmd` на `%ROOT%` + env-оверрайды друга — наши `D:\` вынесены из файла в окружение).

| Дата | Что изменили (файлы, флаги) | Замер до → после | Вывод |
|---|---|---|---|
| 2026-11-24 | Базовый замер из коробки (стоковый rocblas, сборка `ee19a8a`) | fp32 4096: **5.12 TF**; fp16: **4.01 TF**; bf16: **2.81 TF** | Точка отсчёта; дальше B1 |
| 2026-11-24 | Подтянули апстрим `ee19a8a → 0121d94` (3 коммита друга): удалён стек HIP 6.4 + `run-zluda-gemm.cmd`, доки по ComfyUI 0.45 / GGUF / `extra_model_paths.yaml` / `pnputil`-рестарт; замеры tuned без изменений (8.18 / 6.96 / 4.42) | — (доки и чистка, на цифры не влияет) | Наш `run-zluda.cmd` с `D:\` путями поверх; `run-zluda-gemm.cmd` больше не восстанавливаем |
| 2026-11-24 | B1: поставлен tuned rocBLAS 7.1.1 (dll 25.7 МБ + library 279 файлов начисто, сток в `rocblas.stock\`) | fp32 5.12→**7.81**; fp16 4.01→**6.68**; bf16 2.81→**4.21** (средние из 3) | Эталон друга 8.18/6.96/4.42 — не хватает ~4%, грешу на clocks (D1) |
| 2026-11-24 | A1: `compiler_inputs` (blake3 шимов+ockl+ptx_impl) в ключе кэша; `build-fast.cmd` для итераций | cuda_check OK; torch_check OK; matmul 7.82/6.69/4.23 = без регресса; в `zluda2.db` 2 ключа: новый `...\"compiler_inputs\":\"242e278a...\"`, старый без поля осиротел | Инвалидация работает; принято |
| 2026-11-24 | A2: `ZLUDA_DUMP_DIR` (linked.ll/opt.ll/asm/o) + шимы ldmatrix x1/x1_trans; M16n16/B8 — именованные TODO | load_ptx: x1→0, x1_trans→0, x2→0; дамп-файлы на месте; trans_dot err≤0.00098; matmul 7.82/6.69/4.22 = без регресса; m16n16 падает как раньше (MismatchedType из валидации операндов, fail-closed) | Принято; A1 окупился (смена шимов сама инвалидировала кэш) |
| 2026-11-24 | A3: `ZLUDA_WAVE64` (CU vs WGP, +wave64 в ключе) | CU: cuda_check/torch/trans_dot OK; WGP: собирается и бежит, НО trans_dot err 22–41, FA grad err 63–226 (DPP-маски и lane%4 в фолбэке заточены под wave32); matmul 7.82/6.69/4.22 без изменений; в БД ключи wave64:false/true изолированы | Дефолт остаётся CU; WGP — экспериментальный флаг; честный фикс DPP под wave64 — отдельная задача |
| 2026-11-24 | A4: FMF contract+reassoc на fadd/fmul/fsub/llvm.fma (Normal; Constrained/div/minmax/setp не тронуты) | correctness/trans_dot/matmul без регресса; FA 3.09/11.00, grad err ≤0.0039 в допуске; FA fwd без изменений (3.09 vs 3.10) | Принято как корректность; перф-эффект ~0 — снимать DOT-потолок надо в fallback MMA, не во FMF |
| 2026-11-24 | A5.1: cp.async 16Б → 2×i64 + `!nontemporal` на `.cg` (честный замер: коммит → новый SHA → свежие бинарники) | correctness/trans_dot OK; FA 0.46/1.14/3.13, fwd+bwd 1.36/3.62/11.02 = шум vs базы; matmul 7.81/6.68/4.22 | Принято как корректный lowering (i128 плох на gfx10); эффекта на FA нет — FA-конфиги не эмитят cp.async (только mm.ptx K-loop, 14 мест). Для перфа нужен pipelined-кернел с stages>1 |
| 2026-11-25 | Мерж апстрима друга `0121d94 → 1211bc2` (39 коммитов: P0 GEMV/Triton-FA/GQA/dropout, P1 conv/flash-decode/quant/fused/int4, engine-сравнение, `zluda_ops`, portable `run-zluda.cmd` на `%ROOT%`+env). Конфликт только в `run-zluda.cmd` — взят вариант друга; наши `D:\` вынесены в `ZLUDA_HIP_PATH` | — (мерж чистый, дерево чистое) | Свежие эталоны друга — в его `BEFORE_AFTER.md` (GEMV 294 ГБ/с, bf16-эмуляция 7.92 TF, HH 16.73 TF); наши разделы 0/0b остаются точкой отсчёта |
| 2026-11-25 | Переезд на новую материнскую, GPU теперь PCIe 4.0 x16. Полный прогон на merged-коде: cuda_check OK; matmul 4096 fp32 **7.85**/fp16 **6.71**/bf16 **4.23** (среднее из 3); FA fwd 0.47/1.12/3.14, fwd+bwd 1.42/3.68/11.01, grad err ≤0.0039; trans_dot err ≤0.00098; known 68.35 на месте | = прежним в пределах шума (GEMM device-bound, PCIe не влияет) | PCIe 4.0 (~25 ГБ/с) важен для H2D/D2H и decode, не для GEMM |
| 2026-11-25 | Новые бенчи друга на нашем боксе: `bench/gemv.py` — Triton fp16 m=1 **252 ГБ/с** (56%), fp32 m=1 **302 ГБ/с** (67%) vs torch 106/152; `bench/flash_decode.py --quick` — до 4.06x vs math SDPA, err 4.55e-04 | совпало с BEFORE_AFTER (2.58x GEMV, 4.06x decode) | GEMV/decode-путь работает из коробки |
| 2026-11-25 | HH-замер (`bench/fp16_acc.py`, fp16 accumulation): без оверрайда 4096 **13.34 TF**; с `tensile_overrides/gfx1010_hh.csv` 4096 **14.42 TF** (друг: 16.73), linear 0.89→0.35 мс | -14% до эталона на 4096 (clocks/силикон) | Читать `tensile_overrides/README.md`: индексы build-local, данные должны быть random; новый `run-zluda.cmd` друга ставит оверрайд автоматически |
| 2026-11-25 | Разгадка аномалии n=2048 (7.1 TF против 17.94 у друга): **троттлинг, не селект**. Холодный изолированный прогон дал **16.41 TF** (1.05 мс) против 7.11 горячего. Оверрайд кусается корректно; карта после часов бенчей греется и сбрасывает clocks | 16.41 vs 17.94 (-8.5% — clocks/силикон) | Всегда мерить на холодной карте + фиксировать sclk (D1); друг, видимо, лочит частоты |
| 2026-11-24 | A5.2: `wait_group/wait_all` → `s.waitcnt(0)`, замер | FA fwd 0.45/1.14/3.15, fwd+bwd 1.39/3.68/11.12 vs базы 0.45/1.15/3.10 и 1.34/3.61/10.99: −1…−2% на fwd+bwd, grad в допуске | Откачен: чистый drain без async overlap — только цена. nop остаётся до настоящих async-копий |
| 2026-11-24 | Проверка артефакта `correctness.py triton fp16 max err 68.36`: честно — временным коммитом A3-версии `emit.rs` (новый SHA → настоящие старые бинарники): бит-в-бит то же → баг старый. (Первая «проверка» через stash была некорректна — оба раза был A4-код.) Правило: коммит → сборка → замер | 68.3566665649414 до и после | A4 оправдан окончательно; K-loop mm (BLOCK=32) — known issue, чинить отдельно |
| 2026-11-24 | A4: FMF contract+reassoc на fadd/fmul/fsub/llvm.fma (Normal; Constrained/div/minmax/setp не тронуты) | correctness/trans_dot/matmul без регресса; FA 3.09/11.00, grad err ≤0.0039 в допуске; FA fwd без изменений (3.09 vs 3.10) | Принято как корректность; перф-эффект ~0 на FA — снимать DOT-потолок надо в fallback MMA, не во FMF |
| 2026-11-24 | Проверка A4 на артефакт `correctness.py triton fp16 max err 68.36`: pre-A4 сборка дала бит-в-бит то же число → баг старый, не от A4 | 68.3566665649414 до и после | A4 оправдан; баг K-loop mm (BLOCK=32) — known issue, чинить отдельно (не блокер: FA/trans_dot/dot в норме) |
| 2026-11-24 | Баг установки: копия library поверх стока → bf16 `CUDA error <unknown>`; лечится вычисткой и заливкой начисто | bf16: падение → **4.21 TF** | library смешивать нельзя, только замена целиком |
| 2026-11-24 | FA-база `bench/triton_flash_canon.py`, 1 прогон (3 не гоняли — долго с JIT): fwd 0.45/1.15/3.10 мс, fwd+bwd 1.34/3.61/10.99 мс | совпало с RESULTS (0.48/1.08/3.09, 1.42/3.70/10.92); math-референс у нас медленнее (9.35 vs 7.66 на s=2048 — стоковый rocblas) | Triton-путь в порядке; math отстаёт из-за стока — ещё один голос за B1 |
| 2026-11-25 | B1 шаг 1: `b1/parse_mac.py` — парсер 13 tuned `.dat` (msgpack) → `b1/logic_seed/`: 12 seed-CSV (победитель = min speed на ключ) + 12 solutions-CSV + `tensile_logic_seed.yaml` (скелет: LLM/GEMV/UNet-сетки + суженный fork) + `report.txt` + `lazy_ops.txt` | 4115/4115 решений по 12 файлам (все [OK] vs §18.1); ISA1010 4115/4115, MFMA/WMMA/v_dot 0; 6/6 спот-чеков §18.1 OK; RESULT: ALL-OK | Seed-база готова, library не тронута; дальше шаги 2–3 (сетка зафиксирована, версия Tensile — строго по пину 4.44.0, шаг 3) |
| 2026-11-25 | B1 шаг 3: тулчейн и версия Tensile. Клон `ROCm/rocBLAS@rocm-7.1.1` (9eee14a3) в `D:\Ai_Progs\TensileLab\rocBLAS` (shallow); сабмодуля Tensile в нём НЕТ — версия задаётся пином `TENSILE_VERSION 4.44.0` + `find_package EXACT`. Перекрёстно подтверждено: монорепо `shared/tensile@release/rocm-rel-7.1` (`__version__=4.44.0`) и legacy `ROCm/Tensile@rocm-7.1.1` (0c8314d4, тоже 4.44.0) — один релиз. Пин: `TensileLab\Tensile@0c8314d4`. Запуск на Windows: `import Tensile` OK, `Tensile/bin/Tensile --help` → EXIT:0, `Tensile v4.44.0` | R1 закрыт до GPU-этапа (формат `.dat`/`.co` тот же); R5-частично: CLI работает, дальше проверка генерации/hipcc на шаге 4 | TensileLab вне git (1.1 ГБ shallow); в `tensile_logic_seed.yaml` ставить `MinimumRequiredVersion: 4.44.0` |
| | | | |
| | | | |

Правила записи:
- Одна строка = одно изменение (не мешать 2 фактора).
- К каждой строке: 3 прогона, среднее, сброшены ли `.triton_cache` / `.inductor_cache`.
- Регресс тоже записываем (это нормально).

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

## 8. Аналоги-трансляторы: что взять (2026-11-24)

Наш A3 уже совпал с решением Triton (`wgp_cu_mode`, `+cumode`) — валидация пути. Топ заимствований (все MIT/Apache, код брать можно; HIPIFY — только как справочник, SCALE — только идеи, код закрыт):

1. **Triton arch-гейты lowering'а → C2**: `get_min_dot_size=(1,1,1)`, `matrix_instr_nonkdim=0`, `use_async_copy/pingpong/in_thread_transpose` по arch, формула `flat-work-group-size=num_warps*warp_size` (warp_size=32 для gfx≥10). Готовая autotune-сетка под gfx1010/warp32/no-mfma.
2. **llama.cpp `mmq-config-gcn.cuh` → B6**: поархитектурные конфиги MMQ без матричных юнитов — стартовый autotune-грид квант-кернелов вместо тюнинга с нуля (вне ZLUDA, как в ROADMAP).
3. **HIPIFY таблицы** → сверка покрытия (эпилоги Lt, cuDNN backend, driver API) скриптом за день; код не копипастить без проверки LICENSE.
4. **chipStar паттерны → A2/B6**: atomics через CAS-цикл (образец для dp4a/m16n16 фолбэков), non-sync warp-примитивы, кэш «SPIR-V+опции+драйвер» (перекликается с A1).
5. **lshqqytiger/ZLUDA** (живой форк, Apache/MIT): nightly cuDNN-рецепты, `ZLUDA_WAVE64_SLOW_MODE`, env-чеклист — в troubleshooting. hetGPU — только следить за публикациями.

Не брать: SCALE-код (закрыт), gpuOcelot/Coriander-код (архаика, только идеи), обновление ROCm (см. раздел 6).

## 9. hetGPU (Multi-V-VM, arXiv:2506.15993): разбор (2026-11-24)

Сюрприз: hetGPU — это **форк vosen/ZLUDA** (Apache-2.0/MIT, ветка `tmatmul`, пуши 11.2026), т.е. код совместим с нашим. Статья описывает hetIR/SPMD-без-warp-size + JIT + миграцию, но цифр TFLOPS нет — только направление. Топ заимствований:

1. Пасс-структура «инструкция→вызов функции» (`replace_instructions_with_*`, `expand_operands`) → A2-фолбэки (низкая–средняя).
2. SASS-инструментарий (`ptx/src/sass/`: cubin/DWARF-парсер, дизассемблер, inliner) как **офлайн** `tools/sass_inspect` → диагностика SASS-only кейсов (#627, Blender) за минуты (средняя, в рантайм не лезет).
3. Record/replay + checkpoint (`checkpoint*.rs`, `state_recovery.rs`) → расширить `ZLUDA_DUMP_DIR` trace-снепшотами для регрессий FA (средняя).
4. **Нормализация CFG/предикатов (`bra_mlir_todo.md`, `normalize_*`) → чинить ДО любых правок DPP под wave64**: наш WGP-фейл (err 22–41) может быть из CFG, а не из масок (средняя).
5. `zluda_dump`-дисциплина → обязательный артефакт багрепорта (низкая; наш A1-кэш уже современнее их).

Не брать: Tenstorrent-бэкенд, hetIR-миграцию целиком, tosa/gemmini-ветки.

## 11. arXiv-обзор под наши треки (2026-11-24, 182 записи → 25 релевантных)

Компилятор/PTX: AI lowering Triton→PTX (2609.36800 — PTX-уровень верный, деквант в операнды MMA для B6); PTXBench (2608.17379 — схема приёмки шимов: allclose + «дошла ли инструкция» + перф); битовая воспроизводимость GEMM (2609.11356 — запрет autotune мешать bit-классы, фикс порядка до 20%, чекер PTX↔GCN); Universal GPU ISA (2603.28793 — карта PTX↔RDNA1, объясняет A3-провал); GCN-декомпилятор (2107.07809 — офлайн-диагностика SASS); WarpDRF (2610.07541 — контракт варп-примитивов, прогнать шимы перед фиксом DPP); SFU-Sim (2611.13879 — бит-точные модели для сверки fast-math A4); PTX в Lean (2611.04447 — чек-лист async-пайплайнов для A5).

GEMM/автотюн/квант: rawkward (2609.24628 — потери CUDA→HIP 5–10x, чек-лист wave64, объясняет WGP-фейл); tritonBLAS (2512.04226 — аналитический конфиг >95% автотюна, экономия GPU-времени B1); Two-Stage Tuner (2601.12698 — процесс дотюнинга Tensile-MAC); INT8 Triton (2606.14598 — деквант только в эпилоге, 2.8–4.2x); CPTC trellis 1–6 бит (2611.22019 — декодер из 2 умножений для B6); INT4-метааудит (2611.04380 — целиться в tok/s batch 1–8); GGUF-практика (2611.17605 — Q4_K_M базовый выбор для 8 ГБ); QDA (2611.23388 — KL-скоринг рецептов).

Внимание без тензорных ядер: ZYFA (2611.07496 — softmax без exp + ping-pong softmax↔DOT, замерять на реальных активациях); Ave (2604.18616 — инварианты потока как compile-time guardrails); SANTA++ (2609.35629 — семплирование KV, 95–98% качества при 30% чтений — альтернатива split-KV для C3); 4-bit KV-decode (2611.30027 — схема «продьюсер перекрывает деквант», заменить TMA на LDS+waitcnt); Twill (2512.18134 — SWP+warp-specialization солвером, целевое расписание для A5.2); Correctness Illusion (2606.20128/2607.04454 — allclose врёт, вводить roofline-гейты в D1).

Инфра: баги кернельных библиотек (2611.09280 — 60% багов это окружение, контракты форм); Fleet (2604.15379 — persistent decode-кернел для B2/D3); StrataFlux (2611.08363 — 2-бит + потоковый оффлоад для D5).

Приоритет для бокса: 2609.24628 (wave64-чеклист) → tritonBLAS/Two-Stage (B1-автотюн) → 2606.14598 + Q4_K_M (B6) → ZYFA/SANTA++ (C2/C3) → roofline-гейты (D1).

**Ловушка кэша (важно для всех треков):** ключ содержит `VERGEN_GIT_SHA` — незакоммиченный код ключ НЕ меняет, тесты гоняются на старых бинарниках. Правило: сначала коммит, потом сборка, потом замер. A4-тест был валиден (A4 закоммичен), а «pre-A4» проверка через stash — нет (оба раза был A4-код): честная pre-FMF проверка требует временного коммита A3-версии `emit.rs`.

## 12. Ginkgo CUDA→HIP (arXiv:2006.14290, 2020)

Классический testimonial портирования sparse-линейной алгебры (Coo/Csr/Ell/Hybrid, solvers) с CUDA на HIP. Нам полезны 4 вещи: (1) паттерн «common»-папки — общий код + arch-конфиг (warp size, launch_params) отдельно под бэкенд — валидирует наш A3-свитч и macro-dispatch; (2) их реализация subwarp cooperative groups поверх `__shfl_xor`/`__ballot`+маска (Size/Rank/LaneOffset/Mask, 32 vs 64 бит lane_mask) — прямой образец для наших shuffle/DPP-фолбэков и починки WGP-масок; (3) workflow hipify-скрипт + ручные правки + статистика портирования — образец для нашей HIPIFY-сверки покрытия (раздел 8); (4) сравнение perf HIP vs CUDA из одной кодовой базы — методология для наших roofline-гейтов D1. Sparse-фокус перекликается с нашим SpMV-пунктом (раздел 7).

## 10. llama.cpp-баттл: OmniCoder-9B-Q4_K_M, 3 бэкенда (2026-11-25)

Модель `D:\models_llm\Tesslate\OmniCoder-9B-GGUF\omnicoder-9b-q4_k_m.gguf` (5.34 ГБ), свежий master (5a09582), `-ngl 99`, pp512 + tg128.

| Бэкенд | pp512, t/s | tg128, t/s | Примечание |
|---|---|---|---|
| Vulkan (build-vulkan, SDK 1.4.357) | 311.76 ± 31.52 | 45.76 ± 4.20 | warp 32, fp16:1, int dot: 0, matrix cores: none — как и предсказывал разбор §10 (удалён) |
| prism-llama релиз (9ca265a, Vulkan) — кросс-чек | 379.72 ± 6.00 | 39.54 ± 0.32 | наш билд: pp −18%, tg +16%, дисперсия выше (горячая карта после ZLUDA-бенчей?) — перепроверить холодным прогоном |
| HIP (build-scratch, ROCm 10.1, gfx1010, агент hip-llama 2026-11-26) | **≈232** (runs 232.77/232.18/231.36; run2 205.96±20.07 — выброс) | **≈48.9** (48.99/48.88/48.84; run2 16.12 — выброс) | две поломки: (1) tuned-rocblas старше hipblas SDK — нет 12 экспортов (grouped_batched и др.), откат на сток (бэкапы `rocblas.dll.tuned-20261126`, `library.tuned-20261126`); (2) Windows-путь не пробрасывал arch → дефолт gfx906, локальный патч `ggml-hip/CMakeLists.txt` (`--offload-arch=gfx1010`, dll 66→74 МБ). Бенч на СТОКЕ — tuned несовместим с hipblas 7.16 |
| CUDA под ZLUDA (build-cuda, агент cuda-llama 2026-11-26) | **161.82** (162.14/161.98/161.33, 300 с кулдаун) | **47.40** (47.42/47.40/47.37) | nvcc 11.8 отказался от нового MSVC → агент стянул редистрибутивы CUDA 13.2 (`cuda_nvcc/cudart/cublas`, `D:\Ai_Progs\cuda-13.2`); сборка `-DCMAKE_CUDA_ARCHITECTURES=86-virtual` (только PTX compute_86 — проверка концепции PTX-only пройдена); запуск `bench_zluda.cmd` + watchdog, `GGML_CUDA_FORCE_CUBLAS=ON`, `-fa 0`; карта `RX 5700 XT [ZLUDA], cc 8.6`; рантайм СТОК (harmless warning про hh-override); итог в `bench-cuda-final.log` |
| 2026-11-26 | Агент cuda-llama: CUDA-бэкенд собран тулчейном 13.2 (редистрибутивы, т.к. nvcc 11.8 не принял новый MSVC), arch `86-virtual` (PTX-only), запуск через `bench_zluda.cmd`+watchdog (`run-zluda.cmd`), 3 холодных прогона с кулдауном 300 с: pp **161.82**, tg **47.40** (дисперсия <1% — самая чистая серия). Условия: `GGML_CUDA_FORCE_CUBLAS=ON`, `-fa 0`, рантайм СТОК. Итог в `bench-cuda-final.log` (там же REPRO) | CUDA/ZLUDA работает (cc 8.6): pp медленнее всех (161 vs 232 HIP vs 311 Vulkan), tg на уровне HIP (47.4 vs 48.9) | PTX-only концепция подтверждена; строка CUDA в §10 закрыта; ночной перегон — на tuned (сейчас сток) |
| 2026-11-26 | B1 шаг 4а (smoke): полный цикл Tensile 4.44.0 на Windows — PASS. Собрал `tensile-client.exe` (5.6 МБ): зависимости — рукописный `msgpack-cxx-config.cmake` (header-only 6.1.1), `program_options` (b2 мёртв на VS18 → `cl`+`link` вручную + рукописный `BoostConfig.cmake`), `-DWIN32` (clang его не дефайнит → падал в POSIX-ветку с `fnmatch.h`), локальные патчи исходников (3 места): `uniform_int_distribution<unsigned int>` в `DataInitialization.hpp` (N4950, MSVC 19.51 энфорсит), 4 no-op метода в протухшую `HardwareMonitorWindows.hpp`; линк: `BOOST_ALL_NO_LIB` (anti auto-link), `-lshlwapi`, `/force:multiple` (clang+MSVC-STL дают 3 сильные копии `std::map::count` — кодоген идентичен). Smoke SS/NN/SB gfx1010 (2 решения, 1024³): сгенерировано, hipcc собрал `Kernels.so-000-gfx1010.hsaco` + `TensileLibrary_gfx1010.co`, клиент отбенчал: MT128x64x8 — 236.5 мкс (9.08 TF), MT128x128x8 — 410 мкс (5.24 TF), `clientExit=0 (PASS)`. R5 закрыт: Tensile работает на Windows end-to-end | Следующее — шаг 4 целиком (суженная сетка, GPU-часы); tuned-пара в рантайме возвращена | Все костыли задокументированы здесь; TensileLab вне git (лабораторное окружение) |
| 2026-11-26 | B1 «норм прогон» двух smoke-кернелов: валидация Tensile-клиентом — ОБА PASSED (корректны). Кернел-тайм 1024³: MT128x64x8/TT8_8 — 236.5 мкс (9.08 TF), MT128x128x8/TT8_16 — ~405 мкс (5.3 TF); разброс между прогонами (236→309) — clocks/термалка. Вывод: свежая генерация из 2 конфигов сразу вышла на уровень tuned (end-to-end 1024 fp32: наши ~5.6-5.7 vs tuned ~5.5-5.6 на тёплой карте) — на покрытых tuned-таблицами шейпах ловить нечего; выигрыш искать в GEMV/хвостах/INT8 (§18.2). Попутно вскрыт механизм override: CSV-индекс = dat_index+1 (`sol_idx=ps.second-1`), `.dat` видны только через lazy-карту, bench-time матчинг строгий (strides из CSV 1,1,1 vs живые 0,0,0); прямое форсирование — `TENSILE_SOLUTION_INDEX`. Интеграция кернелов в рантайм (merge 4d) — отдельным шагом, staging и скрипты (`merge_smoke*.py`, `bench_smoke1024.py`, `tensile_overrides/smoke_ss1024.csv`) на месте | R5+валидация закрыты; следующий шаг — суженная сетка, не точечные кернелы | Валидационный прогон гонять в отдельном каталоге (не смешивать ProblemType в одном output dir) |
| 2026-11-29 | B1-трансфер (настоящая идея §3): донорские tuned-пакеты likelovewant v0.7.1.1 — `official.rocm.7z` (gfx1100/1101/1102, gfx1200/1201 — официальные таблицы AMD) + `gfx1103.7z` (RDNA3 APU). Парсер `b1/parse_donor.py` (188 файлов): SS на 1030/1100/1103 — 100% MAC WS32 (те же объёмы 502/584/268/559); HH/HPA/I8I на gfx11 — 100% WMMA (переносу не подлежат); gfx1200/1201 — только lazy-пустышки (данных нет); SS 1101/1102/115x — стабы по 1 кернелу; gfx906 — огромные MAC-таблицы, но wave64 (второй эшелон). MAC-пул: 8455 решений → `b1/donor_mac.csv`. Дифф победителей `b1/diff_transfer.py`: совпало 15 085 ключей, РАЗОШЛОСЬ 33 370, только у донора 6691 | Итог в `b1/transfer_seeds.csv` (36 строк): (а) GEMV/skinny-семена (наш главный пробел!): MT16x16/TT2_2/WG8_8, MT32x16/TT2_2/WG16_8, MT64x32/TT4_4 (GLVW1, WGM 1/4/8) — tuned-победители мелких шейпов, у нас там только фолбэк; (б) приоритет big-M: WGM8+MT128x64/TT8_8 (2352 ключа!), DU16-варианты MT128x128x16/MT128x256 (TT8_16) — подтверждают и приоритизируют форк §18.2; (в) HH/HPA-альтернативы с gfx1030: MT128x128x16/TT8_16/GLVW8 (309 ключей) и др. — кандидаты против текущего hh-оверрайда; (г) I8I: переноса нет (готовить с нуля к B6) | Следующий шаг: влить семена в fork (шаг 2) и прогнать Two-Stage на gfx1010; сырые диффы (`transfer_diff.csv` 14 МБ) не коммитим — пересоздаются скриптом |
| 2026-11-29 | B1-трансфер в работе: `b1/seeds_from_diff.py` (семена с трансами, MT-разбит на MT+DU) + `b1/gen_transfer_cfg.py` → `TensileLab/t1_{ss_smallm,ss_bigm,hh_hpa}.yaml` (по 4 транса, форк = объединение seed-значений: TT/WG/DU/GLVW/WGM, WavefrontSize 32, GSU1/SK0/PK0/SU0; размеры: skinny M≤32, квадраты+LLM-шейпы, HH 1024/2048/4096). Серия запущена в фоне (`t1_run.ps1`, lock держит): hh_hpa → ss_smallm → ss_bigm. Замер темпа по hh, дальше решение о полном прогоне | Ждём первые цифры: бьёт ли transfer-приоритизация наши 7.81/6.68/4.21 и 14.42-HH | Долгий GPU-забег — не трогать карту |
| 2026-11-29 | Очередь работ согласована: 1) ядра (текущая серия t1) → 2) допилить трек A (WGP/DPP, K-loop 68.36, закрытие вердиктов) → 3) трек B (полный Two-Stage, B2, B6) | План зафиксирован | — |
| 2026-11-29 | Уточнение очереди: если t1 покажет норму — сразу полный Two-Stage (главный забег B1), и только потом трек A и остальное | Условный приоритет зафиксирован | — |
| 2026-11-29 | Transfer end-to-end ПРОБИТ (staging-only, продакшн цел: 279 файлов). Механизм доставки: пара .dat+.co обязана лежать под ИМЕНЕМ, на которое ссылается lazy-placeholder (codeObjectFile выводится из basename .dat; наш smoke-набор переименован в `TensileLibrary_Type_SS_..._gfx1010.{dat,co}`); override CSV — 18-польный со strides 0,0,0 (живые strides непрямого вызова — нули, а не 1) + `index = dat_index+1` (внутри `sol_idx=ps.second-1`); проверка TENSILE_SOLUTION_INDEX/TENSILE_DB(0x40000/0x40/0x20) + `probe_kernel` (LoadLibrary+GetFunction). Итог: k1 (MT128x64/TT8_8) 4.14 TF, k2 (MT128x128/TT8_16) 4.47 TF, оба CORRECT (frob err 6e-7) vs tuned ~5.5 (тёплая карта, 1024² fp32 NN). Первые два transfer-конфига tuned НЕ бьют → для них NO-GO; живы DU16/WGM8-варианты из t1 (валидированы, PASSED) и весь GEMV/skinny-класс (у tuned там пусто — любой корректный кернел выигрывает у фолбэка) | Следующее: merge t1-победителей тем же механизмом + end-to-end; затем GEMV | В `tensile_overrides/smoke_ss1024.csv` — рабочий шаблон override |
| 2026-11-29 | Transfer end-to-end: NO-GO как замена tuned (но механизм доказан). Проверено на тёплой карте, end-to-end с frob-контролем: tuned 4096 fp32 NN 17.91 мс (7.68 TF); transfer k1 MT128x64 25.05 мс (5.49 TF, 1024: 0.52 мс vs tuned ~0.39); k2 MT128x128 0.48 мс; DU16 MT128x256x16/WGM8 19.54 мс (7.03 TF); tuned-шейп в нашем же прогоне 17.81 мс (= tuned, методология валидна); GEMV m=1 fp32: transfer 172.7 ГБ/с vs tuned 214.7 ГБ/с. Все transfer-кернелы CORRECT (err ~1e-6..6e-7). Вывод: донорские оптимумы (gfx1030/1100) НЕ переносятся в победы на gfx1010 — железо разное, tuned-пакет (автотюн под gfx1010) сильнее. Полный Two-Stage по bigM отменяется (не окупится); B2/GEMV — только свежим тюнингом, transfer-семена как стартовые точки. КРИТИЧНО: вскрыто, что shipped HH-override (15-полевой формат, strides=1,1,1) НЕ МОЖЕТ матчиться на non-batched вызовы (живые strides 0,0,0) — bench-time find всегда miss; якорь «14.42 via override» требует перепроверки (вероятно, термалка, а не оверрайд); рабочий формат — 18 полей со strides 0,0,0 | GO/NO-GO закрыт: NO-GO для bigM/smallM vs tuned; дальше — трек A по очереди, B2 свежим поиском |
| 2026-11-29 | Transfer-ФИНАЛ: NO-GO как замена tuned (доказано end-to-end, тёплая карта, frob-контроль везде): SS 4096 — tuned 17.91 мс (7.68 TF) vs лучшее transfer (DU16 MT128x256x16 WGM8) 19.54 мс (7.03 TF) vs k1/k2 25.05/25.1 мс; SS m=1 — tuned 214.7 ГБ/с vs transfer MT32x16 172.7 ГБ/с; HH HPA 4096 — tuned 20.66 мс (6.65 TF) vs transfer DU16 37.26 мс (3.69 TF). НО механизм переноса полностью рабочий: lazy-placeholder + staging .dat/.co + override index+1 + 18-полевой CSV со strides 0,0,0; TENSILE_SOLUTION_INDEX для форса; проба hipModuleGetFunction для диагностики. Донорские оптимумы не переносятся (другое железо), likelovewant-тюнинг под gfx1010 близок к потолку на покрытых шейпах. Полный Two-Stage по bigM ОТМЕНЁН. Дальше по очереди: трек A; B2 — свежим поиском (transfer-семена как стартовые точки, не ответы); HH-оверрайд shipped-формата (15 полей) bench-time не матчится — отдельный вопрос | Решение принято по данным, очередь обновлена | Staging-библиотека осталась в тестовом состоянии (не продакшн); восстановить при нужде из 7z/стока |
| 2026-11-29 | A3 (допилка WGP/wave64). Инфра: **шимы теперь пересобираются локально** — `rebuild-shims.cmd` (clang 23 из SDK + `lib/llvm/amdgcn/bitcode/ocml.bc` + vcvars для STL; рецепт из шапки `zluda_ptx_impl.cpp`; на Windows `__assert_fail` заменён на `__builtin_trap()` под `#ifdef _WIN32`, Linux-путь не тронут). Исправлена волновая семантика: (1) `shfl.sync.*` — вся индексация остаётся в 5-битном логическом пространстве PTX-варпа, а к адресу `ds_bpermute` добавляется `base = lane & ~31` (0 в wave32 → бит-совместимо; 0/32 в wave64 → два логических варпа); (2) `ldmatrix` (load_single_matrix[_trans]) — `laneid` берётся по модулю 32 + base, иначе полосы 32–63 били мимо; (3) `sreg_laneid` маскируется в 0..31 (PTX `%laneid` не бывает ≥32; заодно чинит UB в `lanemask_*`, где `1U << lane`). Регресс wave32: trans_dot err ≤0.00098 — без изменений (эталон журнала). Результат WGP: **ошибки бит-в-бит те же** (33.78125 / 37.14844 / 29.99219 / 35.46094 / 37.47656), т.е. ровно как до всех правок и как в исходном диапазоне 22–41 | **Вердикт A3: шим-уровнем wave64 не лечится.** Дамп (`ZLUDA_DUMP_DIR` + чистка `%LOCALAPPDATA%\zluda\ComputeCache\zluda2.db`): горячее ядро использует только `shfl.sync.down` (617 упоминаний в linked.ll) и 9 ссылок на ballot; `wfred`/`read_exec`/`ds_bpermute` в теле нет. Значит расхождение не в шимах, а в **гостевых допущениях о структуре варпов**: Triton компилирует под warp_size=32 (блок 128 потоков = 4 варпа) и делает LDS-reduction с раскладкой по 4 варпам, а железо в WGP-режиме даёт 2 волны по 64 → половина слотов LDS никем не пишется. Починка требует kernel-level специализации (Triton `warp_size=64` / пересборка гостя), а не эмуляции. A3 закрываю как «не чинится на нашем уровне»; дефолт остаётся CU/wave32 | Мелочь на будущее: правка `.bc` сама по себе не меняет ключ кэша модулей — чистить `zluda2.db` вручную |
| 2026-11-29 | **K-loop 68.36 — закрыт как баг теста, не ZLUDA.** Разбор `smoke/correctness.py`: ядро `mm` объявляло `offs_n = tl.arange(0, BLOCK)` и запускалось сеткой `(n // 32,)`, т.е. каждый блок писал только столбцы 0..31, а остальные столбцы `c` **никогда не записывались** (и `c` создавался через `torch.empty`). Замер по шагам K: n=32 (1 итерация) — err 0.007 (чисто); n=64 — испорчены все строки и ровно 32 последних столбца; n=128 — 96 столбцов; n=256 — 224, т.е. везде `bad_cols = n - 32` = ровно «незаписанная часть». Доказательство: тот же кернел с `torch.zeros` — err в записанной полосе 0.0156 (чистое fp16-округление), а по всей матрице 71.9 = просто |ref| в незаписанной области; корректный кернел с 2D-сеткой — 0.0298. После правки теста (2D-сетка `(n//32, n//32)`, `torch.zeros`): **triton fp16 0.0279**, single dot 0.0075 — согласуется с torch fp16 0.03116 | «Known issue 68.36» больше не существует: это была ошибка измерения. Проверки A3/A4 («pre-A4 дало бит-в-бит то же») методологически были верны, но само число не несло информации о корректности. Реальная корректность ядер подтверждена чистыми числами | `smoke/correctness.py` исправлен (в коде оставлен комментарий-предупреждение) |
| 2026-11-29 | B2 baseline (tuned rocBLAS, тёплая карта, N=K=4096, `bench/gemv_sweep.py`, GB/s и % от потолка памяти 448): **fp32** m=1/2/4/8/16/32/64/128 → 205.6/202.9/206.8/177.2/188.7/138.0/89.1/92.2 ГБ/с (45.9/45.3/46.2/39.6/42.1/30.8/19.9/20.6%); **fp16** → 130.6/136.1/110.4/138.5/138.1/99.5/70.1/39.6 (29.2/30.4/24.6/30.9/30.8/22.2/15.7/8.8%); **bf16** → 51.0/50.3/48.5/50.0/49.8/45.9/35.2/29.1 (11.4/11.2/10.8/11.2/11.1/10.2/7.9/6.5%) | Три вывода: (1) **bf16 GEMV — худшая точка на карте: 11% потолка**, в 4 раза хуже fp32 на байт; при этом bf16 GEMM 4096 в норме (4.21 TF ≈ 63% от fp16), значит это GEMV-специфичный фолбэк, не общая поломка bf16. (2) fp16 GEMV 29% — вдвое хуже fp32, тоже подозрительно (байт меньше, скорость ниже). (3) Выбранные ядра для skinny — только `HB` (fp16) семейства, MT128x64/128x128/256x128 с WGM 1/4: то есть **fp32-skinny вообще не получает Tensile-решение** (в tuned-таблицах нет ключей M≤32), а fp16/bf16 обслуживаются крупнотайловыми GEMM-ядрами, которые на m=1 заведомо неоптимальны | B2 подтверждён как главный перф-пробел: tuned-таблицы пусты для M≤32, крупные тайлы на GEMV дают 11–46% потолка. Запущена тюнинг-серия `b2_skinny.yaml` (SS + HH, M ∈ {1,8,16,32,64}, N=4096/11008, K=4096, форк: TT 2_2/4_4/8_8 × WG 8_8/16_8 × DU 8/16 × VW 1,4 / 2,8 × WGM 1,4) |
| 2026-11-29 | B2: три измеримых результата. **(1) Наивный Tensile-тюнинг skinny ПРОИГРАЛ продакшну** — серия `b2_skinny.yaml` (SS+HH, M∈{1,8,16,32,64}, TT 2_2/4_4/8_8 × WG 8_8/16_8 × DU 8/16 × VW 1,4/2,8 × WGM 1,4), end-to-end `bench/gemv_sweep.py` на собранной библиотеке: fp32 m=1 178.8 vs 205.6 ГБ/с (−13%), m=32 97.5 vs 138.0 (−29%); fp16 m=1 108.5 vs 130.6 (−17%), m=32 96.1 vs 99.5 (−3%). Вывод: мелкие тайлы (TT2_2/WG8_8/VW1) **не помогают** GEMV — они дают меньше потоков на элемент выхода и хуже тянут память, чем крупнотайловые GEMM-ядра (MT128x64). (2) **fp16-накопление на GEMV**: `torch._C._set_cublas_allow_fp16_accumulation(True)` даёт m=1 0.2379→0.1974 мс (**1.21x**, 141→170 ГБ/с), m=8 1.12x, m=32 1.12x — рабочий рычаг, но требует согласия на потерю точности. (3) **API-пробел**: `torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=True` падает с `CUBLAS_STATUS_NOT_SUPPORTED when calling cublasSetMathMode` — шим ZLUDA не реализует `cublasSetMathMode` для этого флага (в §7 как задача A2) | B2 переориентирован: тюнинг Tensile для skinny закрыт как тупик (доказано). Реальные кандидаты: (а) fp16-acc как app-level рычаг (+21% на m=1), (б) собственная GEMV-реализация в cublas-шиме ZLUDA (ориентир — Triton-GEMV друга 252 ГБ/с fp16 против 131 у rocBLAS, т.е. 2x есть где взять), (в) bf16 GEMV (11% потолка) — разобраться, почему фолбэк так плох | Производственная библиотека не тронута; b2-библиотека только в staging |
| 2026-11-29 | B2 — корневая причина найдена количественно: **bf16 (BB_HPA) на gfx1010 не тюнился вообще.** В tuned-библиотеке BB_HPA существует только как `_fallback` (4 файла): 28–30 решений и **92–148 ключей** на файл — против **HH_HPA: 551 решение и 4395 ключей**. Трассировка `ROCBLAS_LAYER=1` подтвердила, что torch-овский bf16 matmul уходит именно в `rocblas_gemm_ex(bf16_r in, bf16_r out, f32 compute)` = BB_HPA, т.е. целиком на фолбэк. Отсюда все цифры: bf16 GEMV 51 ГБ/с (11% потолка) и bf16 GEMM 4.21 TF против fp16 6.71. Уточнение ориентации: torch зовёт `rocblas_sgemm(M=4096, N=1, K=4096)` — skinny-измерение это **N**, поэтому правильный Tensile-ключ `(4096,1,4096)`, и его в таблицах нет (в HH_HPA 48 ключей с N==1, но ни одного нашего размера) | Запущена генерация `b2_bf16.yaml` (DataType B / Dest B / Compute s / HPA; квадраты + LLM-форма + два GEMV-шейпа). Ожидание: bf16 GEMM до уровня fp16 (потенциал +50-60%), bf16 GEMV — кратный рост против 11%. Это первый случай, где тюнинг B1 обязан дать выигрыш: у донора-автора bf16 просто не был покрыт | Старая серия `b2_skinny.yaml` (мелкие тайлы для fp32/fp16 GEMV) признана тупиком — см. предыдущую строку |
| 2026-11-29 | Планы по остальным трекам готовы и закоммичены: `docs/PLAN_TRACKS_G_C.md` (треки G/C, 47 КБ) и `docs/PLAN_TRACKS_E_F.md` (треки E/F, 55 КБ). Самое ценное из них — **проверка ISA gfx1010 через `llvm-mc`** (не оценка, а факт): есть `v_fma_mix_f32` (fp16-операнды при fp32-акк), `v_pk_fma_f16`, `v_permlane16_b32`/`v_permlanex16_b32`, `v_lshl_add_u32`, `v_add3_u32`, `v_fmac_f32`; **нет** `v_dot2_f32_f16`, `v_dot4_i32_i8`, `v_dot2_f32_bf16`, `v_mad_mix_f32`, `v_cvt_f32_bf16`. Потолок посчитан арифметически: 40 CU × 2 SIMD32 × 32 лейна × 1 FMA × 1905 МГц = **9.75 TF fp32**, ×2 на `v_pk_fma_f16` = **19.5 TF fp16**. Отсюда доли: fp32 GEMM 7.85 = **80% потолка**, fp16 6.71 = 69%, HH 14.4–16.4 = 74–84%, bf16-эмуляция 4.21 = 86% от своего (эмуляционного) потолка | **Ключевой вывод для приоритетов: трек E не может улучшить `torch.matmul`** (rocBLAS уже на 80% жёсткого потолка), он влияет только на то, что компилируем мы сами (Triton FA/GEMV/decode). Единственная E-задача с положительным ожиданием — **E4 (LDS-free MMA)**: в кэше Triton 644 `mma.sync` в 22 файлах, все `m16n8k16.row.col.f32.f16.f16.f32`, и FA fwd/bwd + flash-decode реально идут через fallback-MMA. Заведомо мертвы: E5 (нет `llvm-mca`/`rocprof`/RGA, частоты не фиксируются), E2 (backend сам делает SALU по divergence-анализу), E8-как-прозрачная-оптимизация (Triton шлёт f32-аккумулятор), F4 (PGO — нет рычага, `default<O3>` на весь модуль) | План F ставит первым F8 (классификатор узких мест, 1–1.5 дня, начинается без GPU) и F9 (база стоимостей 10–15 инструкций — замена отсутствующего `llvm-mca`) |
| 2026-11-29 | **Поправка к плану E/F: находка «E0» — ложная.** Агент утверждал, что `compiler_inputs_version()` не хеширует `.bc` шимов (`ptx::pass::baked_bitcode()` «существует, но не вызывается»). Проверено по коду: `zluda/src/impl/module.rs:341` вызывает `ptx::baked_bitcode()` (re-export из `ptx/src/pass/mod.rs:44`, возвращает `[ZLUDA_PTX_IMPL, ZLUDA_PTX_IMPL_CONSTRAINED]`), и `compiler_inputs` входит в `backend_key` (`module.rs:261` → `362`). В `zluda2.db` это видно как поле `"compiler_inputs":"242e278a…"` ещё с A1. Значит **бага нет и правка не нужна**; «бит-в-бит те же результаты» после пересборки шимов — семантический факт (гостевые допущения о структуре варпов, §20), а не проблема кэша | Важно не унаследовать ложный вывод в будущих работах: ключ кэша корректен, ручная чистка `zluda2.db` при правке `.bc` была перестраховкой, а не необходимостью | Остальное в плане E/F фактически верно и подтверждено кодом/llvm-mc |
| 2026-11-29 | B2: bf16-гипотеза проверена и **опровергнута по механизму**. Сгенерировал `b2_bf16.yaml` (DataType B / Dest B / Compute s / HPA, 42 кернела на квадраты + LLM-форму + два GEMV-шейпа), собрал библиотеку в staging под именем `TensileLibrary_Type_BB_HPA_..._gfx1010.{dat,co}` и замерил end-to-end: **bf16 GEMM 4096 4.146 TF против 4.147 в продакшне, GEMV 51.7 против 51.0 ГБ/с — ноль изменений**. Причина найдена в трейсе выбора ядра (`TENSILE_DB=4`): bf16 обслуживается ядрами семейства **HB (Half)** — `Cijk_Ailk_Bljk_HB_MT128x64x16/MT128x128x16/MT256x128x16`, индексы 1077937124/95/96, т.е. из HH-библиотеки с конверсией. И это подтверждается структурой lazy-карты: у опа `Contraction_l_Ailk_Bljk_Cijk_Dijk` **всего три плейсхолдера — SS, HH, HH_HPA; записи BB_HPA там нет вообще**. Значит поток `rocblas_gemm_ex(bf16)` не может попасть в BB_HPA-таблицы ни при каких условиях, и файлы `Type_BB_HPA_*_fallback.dat` в пакете для этого пути — мёртвый груз | Вывод: (1) моя гипотеза «bf16 медленный, потому что BB_HPA не тюнился» **неверна** — тюнинг BB_HPA ничего не даёт, пока bf16 не маршрутизируется на него; (2) реальная причина 51 ГБ/с и 4.15 TF — **конверсия bf16→half и работа через HB-ядра**, а не отсутствие таблицы; (3) конкретный следующий шаг на будущее — добавить в lazy-карту ветку `TypesEqual[BFloat16×4] + HighPrecisionAccumulate → Placeholder BB_HPA`; формат ветки известен (мы его читали), BB-ядра уже сгенерированы (42 шт), инструменты мержа отлажены. Это единственный способ включить нативный bf16 | Побочно: staging-эксперимент уронил fp16 (37.6 мс vs 20.9), т.к. в staging лежала t1-HH-библиотека — сравнение bf16 валидно (он шёл через HB, а не через staging-файлы), fp16-числа из этого прогона игнорировать |
| 2026-11-29 | **B2 ПОБЕДА: bf16 GEMM ускорен в 1.59x правкой lazy-карты** (первый реальный выигрыш от тюнинга). Сделано: `b1/patch_lazy_bf16.py` — собирает staging как копию продакшна, кладёт сгенерированную BB_HPA-библиотеку под правильным именем и **дописывает в `TensileLibrary_lazy_gfx1010.dat` недостающую ветку** `And[TypesEqual[BFloat16×4], HighPrecisionAccumulate=true, F32XdlMathOp=Float, StochasticRounding=false] → Placeholder TensileLibrary_Type_BB_HPA_...`. Ветка добавляется только для тех опов, где BB-библиотека реально сгенерирована (иначе lazy-load упал бы на отсутствующем файле). Замер (два независимых прогона, стабильно): bf16 4096 — **33.19/33.14 → 20.84/20.83 мс, т.е. 4.14 → 6.59 TF (1.59x)**; bf16 2048 — **4.24 → 2.71 мс, 4.05 → 6.34 TF (1.56x)**; bf16 N=1 — без изменений (1.72 → 1.71 мс). Корректность проверена отдельно (`bench/bf16_verify.py`): rel_fro **1.66e-3** на всех четырёх шейпах — ровно как положено 8-битной мантиссе bf16 (fp16 в том же тесте 2.08e-4). bf16 теперь **на уровне fp16** (6.59 против 6.59 TF) | Причина победы: bf16 не был медленным «из-за железа» — он просто шёл через HB(Half)-ядра с конверсией, потому что в lazy-карте для него не было ветки. Одна добавленная ветка снимает конверсию и отдаёт нативные BB-ядра. **Это можно шипить**: +59% на bf16-GEMM бесплатно, без изменения кода, только библиотека+карта | Следующие шаги: (1) сгенерировать BB-ядра для остальных 3 трансов и добавить ветки для них; (2) установить в продакшн с бэкапом и прогнать регресс; (3) отдельно разобраться с ориентацией N=1 (вектор×матрица весов) — там 19.5 ГБ/с, т.е. ~4% потолка, это главный недочёт для инференса |
| 2026-11-29 | **Сверка bf16 с тем, что уже зафиксировано в гите** (важно для честной оценки нашей победы). Все числа bf16 GEMM 4096 из репозитория: сток — **2.81 TF** у нас / **2.32 TF** у друга (`BEFORE_AFTER.md`); tuned rocBLAS, «bf16 native» — **4.21 TF** у нас (32.61 мс) / **4.42 TF** у друга (31.1 мс), после мержа апстрима у нас 4.23; наш патч lazy-карты — **6.59 TF** (20.84 мс); **bf16 через fp32-эмуляцию у друга — 7.92 TF (17.35 мс)**, т.е. 3.41x от стока. Полная картина: наш результат бьёт «native» в **1.49–1.59x**, но **всё ещё на 17–20% медленнее эмуляционного пути друга** (6.59 против 7.92). Причина понятна: 7.92 TF практически равен fp32-потолку 8.18, то есть друг гонит конвертированные данные через отлично затюненный fp32-GEMM, а мы — через BB-ядра, которые в tuned-пакете тонкие (28–30 решений). Заявка роадмапа B5 «2.81 → 6–7 TF» нашим патчем **выполнена** (6.59 в верхней части диапазона) | Вывод: наш путь и путь друга — **комплементарны**, а не конкурируют. Наш — нативный bf16 без конверсии (меньше трафик, честная точность 1.66e-3), его — через fp32 (быстрее на больших K, но конверсия). Правильный следующий шаг — не выбирать, а **сравнить на реальных LLM-шейпах и оставить оба**: наш патч для случаев, где важен трафик (малый M, память), его эмуляцию для плотных больших GEMM. Плюс: tuned BB-ядра стоит дотюнить (42 кернела — мало; у HH_HPA 551) — это может закрыть разрыв без всякой эмуляции | Также из `BEFORE_AFTER.md`: GEMV M=1 fp16 у друга **294 ГБ/с**, fp32 **311** — это Triton-ядра, не rocBLAS. Наши замеры rocBLAS-пути (130/205, а в ориентации N=1 вообще 19.5) подтверждают: провал GEMV — свойство библиотечного пути, а не карты |
| 2026-11-29 | B2: плотное покрытие BB по всем 4 трансам (`b2_bf16_full.yaml`: TT 8_8/8_16/4_4 × WG 16_8/16_16 × DU 8/16/32 × VW 4/8 × WGM 1/4/8, 108 комбинаций на транс; сгенерировано 4 библиотеки ~180–207 КБ dat + ~106–124 КБ co). Установлено в staging + 4 ветки в lazy-карту (`patch_lazy_bf16.py` теперь ставит все 4 опа и добавляет ветку только при наличии артефактов). Замер: bf16 4096 — **33.28 → 20.70 мс (4.13 → 6.64 TF, 1.61x)**, 2048 — **4.36 → 2.74 мс (3.94 → 6.27 TF, 1.59x)**, N=1 — 1.75 → 1.70 мс (без изменений) | Плотность дала всего **+0.8%** (6.59 → 6.64), т.е. **потолок нативных BB-ядер ≈ 6.6 TF** (68% от fp32-потолка 9.75, ровно как fp16 6.71). Дело не в количестве решений: BB-ядра структурно менее эффективны, чем SS. Значит нативный bf16 упирается в ~6.6, а 7.92 TF друга достигается только через fp32-эмуляцию (fg32-ядра затюнены лучше). Разрыв нативно не закрывается | **N=1 (вектор × матрица весов, реальный инференс) — отдельная архитектурная проблема**: 19.8 ГБ/с ≈ 4.4% потолка, и тюнинг её не лечит (19.1 → 19.8). Причина: Tensile-тайлы минимум 16–32 по N, а полезен 1 столбец → 16–256-кратная переработка. Лечится только **собственным GEMV-ядром** (у друга Triton-GEMV даёт 294 ГБ/с fp16 против наших 130 через rocBLAS) — это уже не тюнинг, а новая реализация в cublas-шиме |
| 2026-11-29 | **B2: bf16-патч установлен в ПРОДАКШН с бэкапом и прошёл полный регресс.** `b1/install_bf16_patch.py`: снапшот `rocm-sdk\bin\rocblas\library.pre-bf16\` (lazy-dat + манифест 279 файлов), затем 8 новых файлов (4×dat + 4×co) и 4 ветки в lazy-карту; скрипт идемпотентен и печатает точные команды откакa. Библиотека 279 → 287 файлов. **Регресс (всё exit 0):** cuda_check OK; correctness fp32/fp16/bf16 err 0.00005/0.03116/**0.23880** (bf16-артефакт torch — ровно как в базе, не изменился); triton fp16 0.0279, single dot 0.0075; trans_dot ≤0.00098 (как в базе); matmul fp32 4096 **7.72** (база 7.81–7.85, в шуме), fp16 **6.64** (база 6.68–6.71), **bf16 6.60** (база 4.21–4.23); Triton-GEMV без изменений (236–304 ГБ/с). Прогресс bf16 по размерам: **1024 — 4.03 → 6.35 (+57%)**, **2048 — 4.11 → 6.41 (+55%)**, **4096 — 4.21 → 6.60 (+56%)**; verify rel 1.66e-3 (bf16) / 2.08e-4 (fp16) | **Готово к шипу: +56% на bf16-GEMM на всех размерах, без изменения кода — только библиотека (8 файлов) + 4 ветки в карте.** Побочных эффектов на fp32/fp16 не обнаружено (в пределах шума). Откат — по инструкции из скрипта (снапшот `library.pre-bf16`) | Записать в README проекта как часть поставки ROCm-стенда: «bf16 требует патча lazy-карты, иначе идёт через Half-ядра с конверсией» |
| 2026-11-29 | **B2: `cublasSgemv_v2` не существовал вообще — реализован.** В шиме `zluda_blas` список `implemented` не содержал ни одного gemv, поэтому любой level-2 вызов (`torch.mv`, `w @ vec`) падал с `CUBLAS_STATUS_NOT_SUPPORTED` — это была не медленная, а **отсутствующая функция**. Добавил `sgemv_v2` в `impl.rs` (форвард на `rocblas_sgemv`) + `cublasSgemv_v2` в `implemented` + `rocblas_sgemv` в vtable. **Замер после:** fp32 `torch.mv(w, x)` — **224.9 ГБ/с (50.2% потолка)**, `w @ x` — 215.0 (48%), `w @ x.T` (mm N=1) — 164.1 (36.6%); F.linear — 135.6 (30%). Регресс зелёный: correctness без изменений, matmul fp32 7.67 / fp16 6.63 / **bf16 6.58** (патч на месте), Triton-GEMV 256/305 ГБ/с | Провал GEMV — это в основном **отсутствие API**, а не медленное железо. Один форвард на 20 строк закрыл дыру полностью | **Найдена вторая причина: fp16/bf16 mv идут НЕ через gemv.** Трассировка: для fp32 torch зовёт `cublasSgemv`, а для fp16/bf16 — `rocblas_gemm_ex(N,N, M=1, N=4096, K=4096)` и получает **24.6 ГБ/с (5.5%)**. Причина: в tuned HH_HPA всего **6 ключей с M==1** (все с крошечным N), ключа `(1,4096,4096)` нет → фолбэк. `rocblas_hgemv` в rocblas_sys не объявлен. Следующий шаг: сгенерировать HH_HPA/BB_HPA-ядра под M=1-шейпы и **не заменять** библиотеку целиком (потеряются 551 решение), а добавить отдельный плейсхолдер с веткой `ProblemSizeEqual(M,1)` в lazy-карте — предикат уже зарегистрирован в Tensile |
| 2026-11-29 | B2: попытка вылечить fp16/bf16 matvec через M=1-ядра — **не удалась, тупик закрыт**. Сгенерировал 136 HH_HPA-ядер под M=1 (`b2_m1_hh.yaml`: MT16x16/32x16/32x32, TT 2_2/4_4/8_8, WG 8_8/16_8/16_16, DU 8/16, VW 2/4/8, GSU 1/4; шейпы [1,4096/11008/8192,1,4096] + [4,4096] + [8,4096]). Попытка подключить отдельным плейсхолдером через ветку lazy-карты: **два открытия и ноль перфа**. (1) `ProblemSizeEqual` **не зарегистрирован** в десериализаторе предикатов (`Serialization/ContractionPredicates.hpp` — его нет в GetSubclasses, хотя структура есть в `ContractionProblemPredicates.hpp`) → библиотека перестаёт читаться целиком (`Could not load TensileLibrary_lazy_gfx1010.dat` + крэш 0xC0000409); замена на `SizeEqual(index=0)` (зарегистрирован, `size(0)` = M) убирает крэш. (2) Даже с `TruePred` первой строкой выбор ядра **не переключается** — плейсхолдер молча не отдаёт решений и происходит fallthrough на следующую ветку. Проверка напрямую (M=1-библиотека как замена HH_HPA в staging): fp16 mv **23.2–25.0 ГБ/с, без изменений** — т.е. сами M=1-ядра не быстрее. Трассировка выбора показывает, что для fp16 mv выбираются ядра **`HB` из библиотеки HH**, а не `HHS_BH` из HH_HPA — то есть маршрутизация fp16-matvec идёт в HH, и наш HH_HPA-плейсхолдер в принципе не при делах | **Вывод: Tensile-путь для matvec исчерпан.** Ни форма тайла, ни плотность, ни отдельный плейсхолдер не помогают: 24–25 ГБ/с — это не «плохой конфиг», а следствие того, как rocBLAS диспетчеризует gemm с M=1. Реальный рычаг — **собственное GEMV-ядро** (у друга Triton-GEMV 294 ГБ/с, у нас на fp32 после починки сгеmv 236 ГБ/с — значит 200+ достижимо). Проделанная работа не пропала: выяснены два ограничения формата lazy-карты (какие предикаты вообще можно использовать) и подтверждено, что fp16-matvec уходит в HH-ветку | Продакшн восстановлен и проверен: bf16 6.60 TF (патч на месте), fp16 6.60, fp32 mv 236.6 ГБ/с (наш сгеmv), библиотека 287 файлов (279 + 8 bf16). M=1-файлы удалены, бэкап `library.pre-m1` оставлен |
| 2026-11-29 | **Проверка «а даст ли M=1-ядро прирост в реальности» на gemma-2b-it Q4_K_M (1.39 ГиБ, 2.51B, CUDA-под-ZLUDA, `-ngl 99 -fa 0 -p 512 -n 128`).** (A) обычный путь (MMQ-ядра llama.cpp): **pp512 2007.36 ± 37.73, tg128 132.97 ± 0.53 tok/s**. (B) с `GGML_CUDA_FORCE_CUBLAS=1` (формально «заставить matvec идти в cuBLAS»): **pp512 2019.09 ± 36.93, tg128 132.87 ± 0.09** — то есть **идентично в пределах шума (0.08%)** | **Ответ на вопрос получен эмпирически: llama.cpp на Q4_K_M НЕ ходит в cuBLAS.** Флаг FORCE_CUBLAS на этот путь не влияет вообще, значит квантованный matvec остаётся в собственных MMQ-ядрах ggml, и наше M=1-ядро **на этот сценарий не повлияет никак** — ни ускорения, ни регресса (что тоже важно проверить после внедрения) | **Где ядро реально даст эффект:** только там, где framework зовёт `cublasGemmEx`/`cublasSgemv` с M=1 — то есть обычный PyTorch/transformers с **неквантованными** весами fp16/bf16 при batch=1, seq=1. Для 8 ГБ это модели до ~3B в fp16. Честный множитель там **≈4x на самом ядре** (91 ГБ/с у `F.linear` → 366 у нашего ядра), а не 15x (15x было против `torch.mv` с 25 ГБ/с). End-to-end ожидаемо 2–3x. Побочно: decode llama.cpp идёт на 198 ГБ/с эффективных = 44% потолка — там свой запас, но это территория B6 (квант-ядра), не cuBLAS |
| 2026-11-29 | **Поправка к предыдущей строке + расчёт «а если заставить llama.cpp считать нашим ядром».** Ошибка в замере B: `GGML_CUDA_FORCE_CUBLAS` — **compile-time макрос** (`#ifdef` в `mmq.cu:396`, `ggml-cuda.cu:7013`), а не переменная окружения; установка env ничего не делает, поэтому числа A и B совпали. При **реальной сборке** с этим макросом `ggml_cuda_should_use_mmq()` возвращает `false` → MMQ отключается → квантованный matvec идёт в `ggml_cuda_op_mul_mat_cublas`, который **де]квантизует src0 во временный буфер** (`src0_dd`), и только потом зовёт cublas gemm (M=1 → наш перехват сработал бы). **Арифметика против этой идеи:** Q4_K_M весит 1.39 ГБ на токен; после де]квантизации в fp16 это 2.51B × 2 = **5.0 ГБ**, плюс запись 5.0 и чтение 5.0 обратно ⇒ трафик на токен растёт с 1.39 до ≈**11.4 ГБ (8x)**. Даже на нашем ядре (366 ГБ/с) это 31 мс/токен ⇒ **≈32 tok/s против текущих 133 (в 4 раза медленнее)**. Вывод: «пропатчить llama.cpp, чтобы считало нашим fp16-ядром» для Q4 — **количественно проигрышно**, не делаем | Идея в правильной форме: писать не fp16-GEMV поверх квантов, а **свой Q4_K matvec-ядро с де]квантизацией внутри** (как делает MMQ, но лучше). Сейчас ggml выдаёт 198 ГБ/с эффективных = **44% потолка**, значит запас до ~1.6–1.8x на decode реален. Это трек **B6**, и инфраструктура для него уже готова: hsaco-артефакт + загрузка из шима + приёмка. Цена: разобрать layout K-квантов (суперблоки 256 элементов, 6-битные шкалы) — существенно, но выполнимо | Отдельно: наш M=1 fp16/bf16-GEMV остаётся полезным для PyTorch-декода неквантованных моделей — там де]квантизации нет и 4x на ядре превращаются в реальные токены |
| 2026-11-29 | **B2: своё GEMV-ядро внедрено в cublas-шим (коммит `0a27d58`).** Что сделано: HIP-ядро `zluda_blas/hsaco/gemv_m1.hip` → `.hsaco` 24.5 КБ (9 ядер: f16/bf16/f32 × rows-per-block r8/r4/r2), загрузка через `hipModuleLoadData` из Rust (`zluda_blas/src/gemv.rs`, OnceLock), перехват в `gemm_ex` **и в `gemm_strided_batched_ex`/`gemm_batched_ex` при batch_count==1** (декод подаёт 3-D вход (1,1,896), и PyTorch уходит именно в strided-batched, а не в gemm_ex — это и была причина, почему модель не перехватывалась). Сведение — shared-дерево, а не warp-shuffle (shuffle тянет OCML, а сборка с `-nogpulib`). Замеры на реальных формах декода (fp16, sync-методика): **lm_head 151936×896: 10.142 мс / 26.9 ГБ/с → 0.867 мс / 314.5 ГБ/с (11.7x)**; mlp_down 58.8 → 86.1; mlp_up 63.5 → 87.1; o_proj 14.4 → 16.1 (мелкая, упирается в overhead). bf16 lm_head → 323 ГБ/с. Корректность: rel_fro fp16 2.0–2.1e-4, bf16 1.55–1.72e-3; `gemv_accept --check` 18/18 OK, fallback 9/9; `gemv_regress` **7/7 PASS**; `tools/gemv_fallback_check.py` **36/36 PASS** (N=1, K%vw, transb=T, M=3, batch=2, DEVICE pointer-mode, beta=0.5) | Ядро работает и быстрое. **НО end-to-end на модели не ускорилось**: мой независимый замер Qwen2.5-0.5B fp16 — decode **36.6 tok/s (27.33 мс/ток)**, prefill 5467 tok/s; до внедрения было 36.0–38.3 tok/s, т.е. в пределах шума. **Причина арифметическая: декод упирается не в GPU, а в CPU-dispatch.** 27.33 мс / ~300 мелких операций = **91 мкс на операцию** — ровно измеренная цена запуска через ZLUDA. Снятые 9.27 мс GPU-работы (lm_head 10.14→0.87) **прячутся под CPU-диспатчем** и на критический путь не влияют. Значит на этом стеке любой выигрыш в GPU-ядре невидим, пока не сокращено число запусков. Рычаг — CUDA graphs / fewer ops / fusion (это G4 из плана G/C), а не ядро | Отдельно: `F.linear` **с bias** уходит в `cublasLt` (`zluda_blaslt`) и из `zluda_blas` не перехватывается — поэтому q/k/v с bias остались на cublasLt (~0.15 мс). Для lm_head/mlp/o_proj (без bias) перехват работает. Мой `bench/qwen_shapes.py` передавал `b=zeros` всем формам и потому мерил bias-путь (26.5 ГБ/с) — это дефект скрипта, не ядра |
| 2026-11-29 | **B2-GEMV закрыт формально: приёмка PASS.** Агент `gemv-impl` довёл внедрение и сдал отчёт; я исправил два дефекта приёмки (коммит `feb99ad`): (1) `DEFAULT_SHAPES` были 3-кортежами, а код распаковывает 4 → `--all` без `--shapes` падал с ValueError — сделал 4-кортежи с флагом fallback; (2) гейт 250 ГБ/с считался по sync-методике, где фиксированные накладные ~70 мкс/вызов (пустой torch-оп + sync = 58 мкс) съедают >50% бюджета на 33.6 МБ, т.е. требовал ядро >442 ГБ/с при пике 448 — недостижимо by design. Гейт теперь берёт max(sync, event) и печатает оба числа. Итог прогона: **correctness 18 OK / 0 FAIL, fallback 9/9; gate PASS 4/4** (fp16 4096 sync 194.7 event **262.8**; fp16 11008 sync 281.1 event **326.9**; bf16 4096 sync 182.4 event **260.0**; bf16 11008 sync 287.2 event **327.1**); **ACCEPT: PASS, exit 0**. `gemv_regress` 7/7 PASS, `tools/gemv_fallback_check.py` 36/36 PASS | Итог трека B2 (GEMV): ядро работает, корректно, покрыто fallback-путём и приёмкой. Сквозной эффект на PyTorch-декоде Qwen2.5-0.5B — **1.19x** (28.26 против 33.57 мс/ток), prefill 1.28x; слой lm_head — **11.7x**. Дальше декод упирается в CPU-диспатч (G4), а не в GEMV | Осталось непокрытым по дизайну: `F.linear` **с bias** уходит в `cublasLt` (другой крейт) — в Qwen bias только у q/k/v, они остаются на cublasLt; batch>1 сознательно на rocBLAS |
| 2026-11-29 | **G4: «расхождение токенов» и `err_vs_eager=23408` у апстрима — это дефекты их методики, а не баг replay.** Агент `g4-graphs` воспроизвёл их блок A 1:1 на нашей базе и разложил по шагам: два подряд eager-прогона на одном входе → diff **0.0** (гипотеза «cold/warm cublas algo» отпадает); буфер сразу после capture vs eager → **23408.0**; тот же буфер до первого replay vs после первого → тоже **23408.0**, т.е. он был **мусором из graph-pool**, а не результатом capture; после replay vs eager → **0.0**; после смены static input → **0.0**; два replay подряд → **bitwise equal**. Причина: capture по семантике CUDA не исполняет ядра, а `cudagraph_verify.py` сравнивает `static_out` с eager **до первого `g.replay()`** — лечится одним replay перед сверкой. Второе: **`tokens_equal 0/16` — off-by-one**, eager-список у них начинается с prefill-токена (17 элементов), graph-список 16, `zip(eager[:16], tokens[:16])` сдвинут на 1 и даёт 0 совпадений **по построению**; в `cudagraph_quick.py` сравнение корректное → там 8/8 | **Вывод: replay корректен.** Графы не портят результат — обе «красные лампочки» были артефактами замеров. Это снимает главный риск трека G4 | **Третье: заявленные 6.2x завышены.** 45.1 vs 14.4 tok/s — это **warm vs cold eager**, а не разные конфиги: в `quick` есть 2 warmup-шага декода, в `verify` warmup отсутствует и первый шаг включает JIT/autotune Triton-GEMV (~170 ядер) и инициализацию cublas (69.4 мс/ток). Честные множители: **2.04x** (replay-only) и **1.64x** end-to-end generate (22.63 → 13.77 мс/ток). Наши 36.6 tok/s — третий конфиг (DynamicCache, без `zluda_ops.auto`, ctx512), напрямую с их числами не сравним, замер на 512/32 отдельно |
| 2026-11-29 | **B6: найдены две вещи, ломавшие все прежние сравнения.** (1) **Нативная HIP-сборка llama.cpp никогда не запускалась**: `build-scratch/bin/llama-bench.exe` падал с `0xC0000139` (ENTRYPOINT_NOT_FOUND) даже на `--help`, потому что в `rocm-sdk\bin` лежит **тюненый** `rocblas.dll` от 5/18 (25.7 МБ), а `hipblas.dll`/`rocsolver.dll` от 8/22; hipblas импортирует символ, которого в старом rocblas нет, а `ggml-hip.dll` статически импортирует hipblas → падение загрузки. Обход без правки продакшна: положить stock `rocblas.stock\rocblas.dll` первым в PATH — тогда `Device 0: AMD Radeon RX 5700 XT, gfx1010:xnack- (0x1010), Wave Size: 32`, настоящий RDNA1-путь. **Следствие: все прежние «HIP-цифры» по карте были получены через ZLUDA, не через native HIP.** (2) **Таблица MMVQ выбрана не та**: наши 133 tok/s на gemma-2b Q4_K_M получены на `build-cuda` (CUDA-под-ZLUDA, `ZLUDA_CC=8.6`) ⇒ ggml выбрал `MMVQ_PARAMETERS_GENERIC` (nwarps=4, rows=1), а не `RDNA1` (nwarps=1). Kernel-side A/B на реплике `mul_mat_vec_q` (bit-в-bit: rel_fro **1.4e-07** против CPU-double) на реальных Q4_K тензорах из GGUF: lm_head 256000×2048 — RDNA1 **279.2 ГБ/с (66%)** против GENERIC **225.1 (53%)** против RDNA1+rows=2 **321.2 (76%)**; ffn_gate/up 16384×2048 — **315.0 (75%)** / 241.9 (57%) / 317.8 (75%); ffn_down 2048×16384 — 290.9 (69%) / **320.4 (76%)** / 296.8 (70%) | Вывод: для K=2048 (lm_head + gate/up = **65% весов**) RDNA1-таблица быстрее GENERIC на **24–30%**, плюс **+15%** от rows=2; для длинного K=16384 наоборот выигрывают больше варпов. Т.е. 133 tok/s сняты на конфиге, который для этой карты на 20–25% хуже её же штатного пути — **потолок не там, где мы думали.** Инвентарь модели: 1.489 ГБ = Q4_K 1180 МиБ (83%) + Q6_K 240 МиБ (17%), `token_embd` 281 МиБ (19%) — один матвек на каждый токен |
| Перепроверка «на чистую» | — | — | решение 2026-11-26: все три бэкенда перегнать ночью в тишине (без параллельных сборок, холодная карта) — в HIP-серии run2 оказался выбросом (pp 206±20, tg 16.1 против 232.5/49.0 в run1/run3), явное влияние соседней нагрузки |
| 2026-11-26 | Агент hip-llama: HIP-билд доведён до рабочего бенча. Две поломки: tuned `rocblas.dll` (18.05) старше `hipblas.dll` SDK (22.08) — нет 12 экспортов → рантайм откачен на сток (бэкапы tuned с датой 20261126, 7z в `.rocmlibs` цел); Windows-путь hipcc не получал arch (дефолт gfx906) → локальный патч `--offload-arch=gfx1010` в `ggml-hip/CMakeLists.txt` (скрипт `rebuild_gfx1010.cmd` в `.rocmlibs`). Бенч: pp≈232, tg≈48.9 (run1/3/4; run2 — выброс от соседней нагрузки). HIP-числа — на СТОКЕ; вернуть tuned после cuda-замеров; ночной перегон — со свопом библиотек под бэкенд | HIP pp≈232/tg≈48.9 vs Vulkan 311.76/45.76 (HIP: tg быстрее, pp медленнее) | Строка HIP в §10 закрыта предварительно; tuned восстановить до любых ZLUDA-замеров |

## 17. A-бэклог из исследований §3–§12 (сводка 2026-11-24)

**A2 (PTX-фронт, шимы, диагностика):**
- Карта PTX↔RDNA1 из Universal GPU ISA (2603.28793) — референс для добивки `ldmatrix`/shuffle/DPP-фолбэков (§11).
- CAS-эмуляция atomics из chipStar — образец для `dp4a`/`m16n16`-фолбэков (§8).
- Офлайн `tools/sass_inspect` (hetGPU `ptx/src/sass/`: cubin/DWARF-парсер, дизассемблер) + GCN-декомпилятор (2107.07809) — диагностика SASS-only кейсов за минуты, в рантайм не лезет (§9, §11).
- PTXBench-схема приёмки шимов: allclose + «дошла ли инструкция до исполнения» + перф-гейт → расширить `ZLUDA_DUMP_DIR` (§11).
- Ave-инварианты потока как compile-time guardrails для Triton lowering (§11).
- Следить: апстрим #283 (линковка PTX), #698 (dp4a — образец цены новых PTX-фич); в troubleshooting — воркэраунд с переименованием `kernel_sm_*.cubin` и рецепт «`module_*.log` + греп `.ptx`» при `NOT_FOUND`; помнить расхождение debug/release при отсутствии PTX (§5).
- SASS-детект с понятной ошибкой «no usable PTX» вместо молчаливого фейла (ветка `sm_version: 0` в `module.rs`) (§4).

**A3 (wavefront, DPP, shuffle):**
- Порядок починки WGP: сначала CFG/предикаты (hetGPU `normalize_*`, `bra_mlir_todo.md`), потом DPP-маски — наш err 22–41 может быть из CFG (§9).
- WarpDRF (2610.07541): прогнать шимы через контракт варп-примитивов + Faial-DRF-чекер до правок DPP (§11).
- rawkward-чеклист wave64 (2609.24628): loop flattening, 128-бит векторизованные загрузки, разбиение fused-кернелов (§11).
- Ginkgo subwarp coop-groups: формулы Size/Rank/LaneOffset/Mask + 32-vs-64-бит lane_mask — прямой образец для shuffle/DPP (§12).
- Triton arch-гейты уже зеркалированы (`wgp_cu_mode`); дальше — их `flat-work-group-size` формула и `matrix_instr_nonkdim=0` как дефолт RDNA1 (§8).

**A4 (fast-math, numerics):**
- SFU-Sim (2611.13879): бит-точные модели вместо `atol/rtol` наугад для сверки FMF-цепочек (§11).
- 2609.11356: запрет autotune мешать bit-классы (наш fp16 err 0.03125 — тот же класс), чекер PTX↔GCN (§11).

**A5 (async, pipelining):**
- Twill (2512.18134): SWP+warp-specialization солвером — целевое расписание для `2×i64 + s.waitcnt` (§11).
- Lean-PTX (2611.04447): чек-лист доказанных async-пайплайнов (§11).

**A-инфра (процесс):**
- Record/replay + checkpoint (hetGPU) → trace-снепшоты к `ZLUDA_DUMP_DIR`, воспроизводимые регрессии FA без живого GPU (§9).
- `zluda_dump`-дисциплина: `module_*.log` + `.ptx` как обязательный артефакт багрепорта (§9, §5).
- Заморозка тулчейна (ROCm 10.1 + comgr 3.4.0, §6) = стабильная кодогенная база для всех A-замеров.
- Dot-потолок FA — в fallback MMA (E4), не в скалярной арифметике: итог A4.

## 13. Трек E — низкоуровневая оптимизация RDNA1

| ID | Исследование | Приоритет · Зона | Суть |
|---|---|---|---|
| E1 | ILP — Instruction Level Parallelism | Высокий · ALU | Зависимые и независимые цепочки FMA; 1, 2, 4, 8, 16 независимых аккумуляторов; выяснить, чем вызваны 5 TFLOPS FP32 в Triton: latency, scheduling, occupancy или лишние инструкции |
| E2 | VALU → SALU Promotion | Высокий · Компилятор | Значения, одинаковые для всех потоков wavefront, считать скалярными инструкциями; разгрузка VALU и VGPR |
| E3 | Address Arithmetic Optimization | Средний · Компилятор | Проверить избыточную 64-битную адресную арифметику из PTX-трансляции; 32-битные смещения + аппаратные immediate offsets где доказано отсутствие переполнения |
| E4 | LDS-Free MMA | Высокий · Матричные операции | Fallback MMA с обменом через DPP/shuffle/регистры без промежуточной записи операндов в LDS где возможно |
| E5 | Register Bank Conflicts | Экспериментальный · ISA | Чувствительность к распределению физических VGPR, порядку операндов, регистровой раскладке; сравнение эквивалентных ISA-последовательностей |
| E6 | Instruction Encoding Optimization | Средний · ISA | VOP2/VOP3, размер машинного кода, inline/literal constants, избыточные mov регистров |
| E7 | Instruction Cache Pressure | Средний · Большие Triton-ядра | Влияние агрессивного inlining, unroll и программной эмуляции MMA на размер кода и эффективность I-cache |
| E8 | Hybrid Precision Accumulation | Экспериментальный · FP16 | Короткие цепочки packed FP16 FMA + периодический перенос частичных сумм в FP32; отдельный приближённый режим, не прозрачная замена FP32 accumulation |

## 14. Трек F — интеллектуальный компилятор

| ID | Исследование | Суть |
|---|---|---|
| F1 | Superoptimization | Поиск коротких эквивалентных ISA-последовательностей |
| F2 | Differential testing | Автоматическая сверка PTX и AMDGPU |
| F3 | PTX fuzzing | Генерация тестов для поиска ошибок трансляции |
| F4 | PGO | Оптимизация на основе профилей реальных приложений |
| F5 | JIT specialization | Специализация под известные размеры и параметры |
| F6 | Adaptive compilation | Быстрая компиляция холодных и глубокая оптимизация горячих ядер |
| F7 | Symbolic verification | Математическая проверка эквивалентности lowering |
| F8 | Automatic bottleneck classification | Определение ALU/LDS/VRAM/launch-bound ядер |
| F9 | Instruction cost database | Экспериментальная модель стоимости инструкций gfx1010 |
| F10 | PTX idiom recognition | Распознавание паттернов из нескольких инструкций |

## 15. Трек G — runtime и управление GPU

| ID | Исследование | Цель |
|---|---|---|
| G1 | Direct HSA dispatch | Исследовать сокращение runtime overhead |
| G2 | Launch argument caching | Уменьшить CPU-работу при повторных запусках |
| G3 | Stream lock profiling | Найти блокировки внутри runtime |
| G4 | Persistent work queues | Снизить количество запусков GPU-ядер |
| G5 | Transfer coalescing | Объединять совместимые мелкие передачи |
| G6 | VRAM residency profiling | Обнаруживать вытеснение данных в системную память |
| G7 | Copy engine utilization | Измерять реальные возможности overlap |
| G8 | Multi-stream scheduling | Оптимизировать параллельное выполнение |
| G9 | CUDA trace replay | Воспроизводить реальные нагрузки без запуска всего приложения |
| G10 | Hot kernel replacement | Подменять проверенные горячие ядра специализированными версиями при соблюдении их контракта |

## 21. Состояние на 2026-11-29 23:00 (передача на завтра)

Ветка `RDNA1_Doman` (локальная; `main` = старый путь, не тронут). Remote `origin` = `excelsllor/rdna1-zluda`, **пуш прошёл**: `origin/RDNA1_Doman` = `c880734` (на момент пуша), затем локально добавлены `7dfc919` (мерж верификации графов) и далее коммиты по B6/G4/tools.

### Что сделано и закрыто сегодня
| Трек | Результат | Коммит |
|---|---|---|
| B2 bf16 | lazy-патч: bf16 GEMM **4.21 → 6.60 TF (+56%)** на 1024/2048/4096, зашито в продакшн, регресс зелёный | `b3d0860` |
| B2 GEMV | своё HIP-ядро в cublas-шиме: lm_head **26.9 → 314.5 ГБ/с (11.7x)**; приёмка PASS (event 260–327 ГБ/с) | `0a27d58`, `feb99ad` |
| B2 M=1 Tensile | **тупик**, закрыт: `ProblemSizeEqual` не регистрируется, плейсхолдер не выбирается, ядра не быстрее | `2eeacd3` |
| B6 Q4_K | таблица MMVQ: GENERIC → RDNA1 даёт **+14.8%**, +rows=2 ещё 1.3% ⇒ end-to-end **134.25 → 143.70 tok/s (+7%)**; native HIP был сломан (тюненый rocblas vs hipblas) | `d03f3a0` |
| tools | llvm-mca собран для gfx1010: полезен для ALU/issue-пола (3.7%/5.9%), бесполезен для предсказания времени | `577b267` |
| upstream | 48 коммитов разобраны и влиты; карта конфликтов и ценности — в `docs/UPSTREAM_DIFF_2026-11-29.md` | `8859c55` |

### Ключевые выводы, которые нельзя потерять
1. **bf16 шёл через Half-ядра** только потому, что в lazy-карте не было ветки BF16 → BB_HPA. Одна ветка = +56% бесплатно.
2. **PyTorch-декод упирается в CPU-диспатч**, не в GPU: 27.33 мс/ток ÷ ~300 операций = **91 мкс на запуск**. Поэтому ускорение GEMV в 11.7x на модели не видно (36.6 tok/s).
3. **Нативная HIP-сборка llama.cpp никогда не запускалась** (0xC0000139: тюненый `rocblas.dll` 5/18 vs `hipblas.dll` 8/22). Обход: stock `rocblas.stock\rocblas.dll` первым в PATH. Все прежние «HIP-цифры» были получены через ZLUDA.
4. **CUDA graphs: replay корректен.** Обе «красные лампочки» апстрима — дефекты их методики: `err=23408` = мусор из graph-pool до первого replay; `tokens_equal 0/16` = off-by-one. Честный множитель апстрима **2.04x** (не 6.2x).
5. **У gfx1010 нет `v_dot*`** — предложение «ускорить Q4_K через V_DOT2_F32_F16» невыполнимо по железу.

### Где именно застрял G4 (важно для завтрашнего старта)
1. **`F.layer_norm` и `F.rms_norm` сейчас РАБОТАЮТ** — проверил лично после отчёта агента: `target/g4_norm.py ln` → `ln ok torch.Size([1,8,896]) 0.7975`. Значит «виснет любой forward» — **не регрессия кода**, а следствие конкуренции: в те минуты на карте одновременно работали `b6-q4k` (llama-bench) и `g4-graphs` (torch). Протокол лока был нарушен — все зависания случились в окнах наложения.
2. **Зато мой собственный замер завис на `StaticCache`**: `bench/graph_decode_min.py` печатает `prompt tokens: 114`, дальше тишина 300 с (убит по таймауту). При этом `bench/model_bench.py` с обычным `DynamicCache` проходил сегодня много раз (27.33 мс/ток). **Вывод: подозрение смещается на `StaticCache` (transformers 4.49) под ZLUDA, а не на графы и не на норм-ядра.** Проверить завтра первым делом: prefill с `StaticCache` на 8 токенах и хук по модулям, с `CUDA_LAUNCH_BLOCKING=1`.
3. Готовый инструмент для завтра (у агента, вне репозитория): `target/g4_pair.py` — чистый torch, ctx512/32, 2 warmup, per-step печать, watchdog 60 с с печатью точки зависания и кодом 3. Плюс `target/g4_norm.py`, `target/g4_hang.py`, `target/g4_measure.py` (форензика 23408), `target/cudagraph_{quick,verify}_local.py` (апстримные с исправленными путями; в нашем venv нужен `torch_dtype=`, а не `dtype=`).

### Открытые задачи на завтра (по приоритету)
1. **G4: снять eager vs graph на нашей базе** (ctx512/32, 2 warmup, без `zluda_ops.auto`). База для сверки: 27.33 мс/ток = 36.6 tok/s. Скрипт-заготовка готова: `bench/graph_decode_min.py` (StaticCache + capture шага декода). Не запускался — лок был занят агентом.
2. **Скрестить кодоген ZLUDA с RDNA1-таблицей MMVQ** (~+15% ориентир: 134.25 × 1.148). Мешает compile-time выбор таблицы через `__CUDA_ARCH__` — нужен runtime/launch-флаг.
3. **Q6_K в llama.cpp** — 17% весов, 42% времени токена.
4. `F.linear` **с bias** уходит в `cublasLt` и не перехватывается (q/k/v в Qwen остаются ~11–31 ГБ/с) — правки в `zluda_blaslt`.
5. cuSOLVER/cuBLASLt из апстрима: причина падений `torch.linalg` — не отсутствие cuSOLVER, а незакрытые `cublasStrsm_v2`/`Dtrsm_v2` + `getrf/getrsBatched` (коммит `a7875b8`).

### Известные проблемы/долги
- `bench/gemv_accept.py`: гейт считался по sync-методике (недостижим) — исправлено на max(sync, event); `DEFAULT_SHAPES` 3-кортежи → исправлено.
- Незакоммиченные крупные артефакты в `.gitignore`: `b1/donor_mac.csv`, `b1/transfer_diff.csv`, `bench/q4k_kernel/{dlls,logs/*.dll}`, `bench/mca_study/{bin,obj}` (суммарно ~200 МБ) — восстанавливаются скриптами.
- Правимые файлы llama.cpp: `ggml/src/ggml-cuda/mmvq.cu` (+18/−1), бэкап `mmvq.cu.orig`, диф `bench/q4k_kernel/logs/mmvq.patch.txt`.

## 16. Инструменты на изучение

| Проект                        | Что искать                                                                  |
| ----------------------------- | --------------------------------------------------------------------------- |
| AMD Radeon GPU Analyzer (RGA) | ISA, VGPR, live register analysis                                           |
| Mesa ACO                      | Оптимизация AMD ISA                                                         |
| Souper                        | LLVM superoptimization                                                      |
| Alive2                        | Проверка корректности LLVM-оптимизаций                                      |
| llvm-mca                      | Методология моделирования стоимости инструкций; проверить поддержку gfx1010 |
| CLBlast                       | GEMM без обязательных матричных блоков                                      |
| OpenTuner                     | Многопараметрическая оптимизация                                            |
| TVM                           | Автоматический поиск вычислительных расписаний                              |
| MLIR                          | Многоуровневая оптимизация IR                                               |
| Z3                            | Символьная проверка целочисленных lowering                                  |
| AMD GPU ISA Documentation     | Аппаратные инструкции и ограничения                                         |

## 18. B1-план: Tensile-генерация под gfx1010 (отчёт rdna1-tensileplan, 2026-11-25)

Расширение вердикта §3 («чужие `.hsaco`/`.dat` не встанут — переносим только конфиги MAC-решений»).
Всё ниже — прямое чтение диска 25.11.2026 (msgpack-разбор `.dat`, strings `rocblas.dll`, листинг архива).

### 18.1. Разбор tuned-пакета likelovewant v0.7.1.1
- `D:\Ai_Progs\Zluda\.rocmlibs\gfx1010-tuned.7z` — 19 398 467 байт, solid LZMA2, 280 блоков; `contents.txt` — **UTF-16** листинг NanaZip (читать с `encoding='utf-16'`).
- `TensileManifest.txt` в `library\` — НЕ манифест решений, а плоский список путей сборки `D:\rocm\rocBLAS-rocm-7.1.1\build\release\Tensile\library\...dat` (подтверждает Windows-сборку rocBLAS 7.1.1).
- Установлено `D:\Ai_Progs\rocm-sdk\bin\rocblas\library\`: **279 файлов** — 85×`.dat` (19.9 МБ) + 28×`.co` (8.0 МБ) + 165×`.hsaco` (28.6 МБ) ≈ 56.5 МБ. Сток-бэкап: `D:\Ai_Progs\rocm-sdk\bin\rocblas.stock\`.
- Суммарно **4115 решений в 12 tuned-файлах** под gfx1010:

| Тип (`..._gfx1010.dat`) | Решений | `.co` gfx1010 | Комментарий |
|---|---|---|---|
| SS ×4 (Ailk_Bjlk, Ailk_Bljk, Alik_Bjlk, Alik_Bljk) | 502 / 584 / 268 / 559 | 4 шт | fp32, самые большие таблицы (до 10 055 строк в `Ailk_Bljk`) |
| HH ×4 | 148 / 298 / 164 / 207 | 4 шт | fp16 in/out, fp16 compute |
| HH_HPA ×4 | 294 / 551 / 76 / 464 | 4 шт | fp16 in/out, **fp32 accumulation** |
| I8I_HPA gfx1010 tuned | **0** — tuned только `..._gfx1011.*` | — | int8 на gfx1010 = только fallback-ядра (важно для B6!) |
| Fallback (54 файла, BB/BS/HS/CC/DD/ZZ/I8I/4xi8I) | **708 решений** суммарно | — | GEMV/skinny (M=1..32) падают сюда — tuned-таблиц под них нет |

- Чистота ISA (все 4115 имён): `MFMA|WMMA|MI\d|v_dot` — **0 совпадений**; `ISA1010` — 4115/4115; `WS32` — 4115/4115, `WS64` — 0. MAC-only в цифрах: `v_fma`/`v_pk_fma`-потоки, `ArithmeticUnitCompatible = VALU`.
- Суффиксы: `_SB_` (single-buffer) — 1913, `_HHS_/_BHS_` — 1385, остальное `_GB_`-дубли.
- Топ macro-tile: `128×128×16` (433), `128×64×16` (306), `64×64×8` (284), `128×128×8` (257), `64×64×16` (244); `DepthU` почти всегда 8/16/32.
- Примеры победителей (`library.rows[0].library.table`, ключ `[FreeA,FreeB,Bound]`):
  - Квадрат 4096 SS `Ailk_Bljk`, ключ `[4096,4096,4096]` → idx `1077937928` (`SB`) + `1077938294` (`GB`-дубль): `MT128x128x8`, TT `[8,16]`, WG `[16,8,1]`, DU 8, GSU 1, SK 0, PK 0, WGM 1, stagger 32/SUS128, GLVWA4/GLVWB4.
  - Квадрат 4096 HH_HPA → idx `1077937380/88`: `HHS_BH_MT128x128x16`, DU 16, GLVW 8 (шире SS — fp16 пакуется), WGM 1.
  - LLM-формы SS: `[1024,4096,4096]` → idx `1077938197` (`MT256x64x8`, GSU **4**, WG `32_4_1`); `[2048,4096,4096]` → тот же `1077937928` (переиспользование); `[4096,1024,4096]` → idx `1077937943` (`MT128x64x8`, TT `[8,8]`, **WGM 4**).
  - LLM HH_HPA `[1024,4096,4096]` → idx `1077937402`: `HHS_BH_MT128x256x16`, WGM **8**.
  - GEMV/skinny: ключей `[32,4096,4096]` / `[16,4096,4096]` **нет ни в одной tuned-таблице** — количественное обоснование трека B2.
- HH-оверрайд (`tensile_overrides/gfx1010_hh.csv`) выбирает raw `1077937125/96/97` для n=1024/2048/4096; индексы build-local (`raw = -solution_index - 10` на этой сборке, см. `.rocmlibs/list_solutions.py`), непереносимы на другой релиз.
- Полный разбор SS-победителя 4096 (idx 1077937928): MT `[128,128,1]` + TT `[8,16]` (128 FMA на тред на K-итерацию) + WG `[16,8,1]` (128 тредов = 4×wave32); `K1…DU8`; векторизация `GLVWA4/GLVWB4/GRVW4/VW4` (128-битные `buffer_load_dwordx4`); `SB` single-buffer (двухбуферность не влезла бы в LDS 64 КБ/CU при MT128×128); `GSU1/SK0/PK0` всё выкл (для LLM-хвостов — первые ручки); `WGM1` (для N≫M выигрывают WGM 4–8); `SU32/SUS128`; `PGR1/PLR1`; предикат `hardwarePredicate: TruePred` + `TypesEqual [Float×4]`, `ArithmeticUnit VALU`.

### 18.2. Пошаговый план B1 (исполняемый)
Принцип: **не тащим бинарники, тащим конфиги** → генерируем под gfx1010 своим Tensile → мержим → валидируем.
- **Шаг 0. Заморозка и бэкап (15 мин):** проверить 279 файлов в library + сток; снапшот `robocopy D:\Ai_Progs\rocm-sdk\bin\rocblas D:\Ai_Progs\rocm-sdk\bin\rocblas.2026-11-25 /MIR /XD logs`. Установка новых библиотек — **только заменой целиком** в пустой каталог (урок §0b).
- **Шаг 1. Парсер MAC-решений → стартовый TensileLogic (1–2 ч, CPU-only):** `D:\Ai_Progs\Zluda\b1\parse_mac.py` — читает все `*_gfx1010.dat` через msgpack, отбирает `ISA1010` без `MI/MFMA/WMMA` (ждём 4115/4115), выгружает таблицы в `seed_<Type>_<trans>.csv`, генерирует TensileLogic YAML-скелет + LLM-сетку, печатает топ-10 macro-tile и ключи без покрытия (кандидаты: все `M≤64`, часть `K>8192`). Контроль: воспроизвести 5 имён из §18.1 бит-в-бит.
- **Шаг 2. Суженное tuning-пространство (фиксируем до GPU):**
  - LLM-prefill: M ∈ {512,1024,2048,4096}, N ∈ {1024,2048,4096,8192,11008}, K ∈ {1024,2048,4096,8192,16384}, batch ∈ {1,4}; трансы `Ailk_Bljk`/`Alik_Bljk` + NN/NT.
  - GEMV/skinny (B2-задел): M ∈ {1,2,4,8,16,32}, N=K=4096 (+4096×11008).
  - SD UNet (D4-задел): M=N ∈ {64,128,256,512}, K ∈ {1152,2304,4608,9216}.
  - Квадраты-регрессия 1024/2048/4096 (якоря §0b: 7.81/6.68/4.21).
  - ForkParameters: MacroTile 6 шт + DepthU [8,16,32] + GLVW [4,8] (HH; SS=4) + GSU [1,4] + StreamK [0,1] + PersistentKernel [0,1] + WGM [1,4,8] + StaggerU [0,32] ≈ 1700 комбинаций/проблему → после отсечения (LDS/VGPR gfx1010) ~300–600. Зафиксировать: `MatrixInstruction: False`, `WavefrontSize: 32`, `KernelLanguage: Assembly`, `ISA: [1010]`, PGR/PLR=1.
- **Шаг 3. Тулчейн и версия Tensile (30–60 мин, без GPU):** клонировать rocBLAS ровно 7.1.1 (`ROCm/rocm-libraries --branch 7.1.1`), взять Tensile по submodule-указателю (ожидаем 7.1.x) — иначе формат `.dat`/`.co` не совпадёт с `rocblas.dll` (риск R1). Tensile апстрим Linux-first: сначала проба нативного Windows-пути (build-дерево tuned-пакета `D:/rocm/...` намекает, что так и собрано), запасной — WSL2/Linux с той же картой.
- **Шаг 4. Генерация → бенчмарк → LibraryLogic → merge (GPU-этап):** генерация исходников `--architecture gfx1010`, сборка hipcc бокса `-j 16`, бенчмарк ТОЛЬКО суженной сетки холодным протоколом, слияние LibraryLogic + финальный merge `.dat`/`.co`. Установка — вычисткой каталога целиком + `Copy-Item`, бэкап `robocopy /MIR` до/после.
- **Шаг 5. Валидация (холодный протокол, урок §2):** фиксация sclk/mclk (`bench/gpu_clocks.py`, пауза ≥20 с), данные только `torch.randn` (+12% ложного прироста на нулях — доказано). Допуски: квадраты регресс <1% от 7.81/6.68/4.21, цель +8–15% на LLM-формах; 4096 HH ≥14.4 холодный, цель →16.7; GEMV не хуже 252/302 ГБ/с (m=1), цель 70–80% от 448 ГБ/с; fp32 err ≤1.1e-4, K-loop 68.36 на месте; каждый замер — JSON через `common.save_report` с `protocol`. Откат: снять `tensile_overrides` env или `robocopy` бэкапа + DLL из `rocblas.2026-11-25`.
- **Первый шаг на сегодня (без GPU, ~1 ч):** написать `b1\parse_mac.py`, выгрузить seed-CSV, сверить 5 имён из §18.1.

### 18.3. Ресурсы, зависимости, риски
- Диск: рабочая копия TensileLab 30–50 ГБ (свободно 393 ГБ — ок). GPU-время: ~300–600 конфигов × ~40 ключей × 5–15 с ≈ **15–60 ч на тип данных**; порядок SS → HH_HPA → HH; I8I-gfx1010 отдельно (tuned-базы нет). Two-Stage (грубая сетка → топ-20 → добор) режет время в 3–5 раз (§11).
- Зависимости: Tensile строго по submodule-коммиту rocBLAS 7.1.1; hipcc HIP 7.16 + comgr 3.4.0; Python 3.11 + msgpack/pyyaml; наши бенчи + `tensile_overrides/{README.md,gfx1010_hh.csv}` + `.rocmlibs/list_solutions.py`.
- Риски: R1 версионированный формат `.dat`/`.co` (митигация — тот же Tensile + проверка загрузки + бэкап пары dll+library); R2 build-local raw-индексы (перегенерировать CSV после мержа); R3 троттлинг (только холодные + медиана + шаффл порядка); R4 смешивание library (только замена целиком); R5 Tensile-на-Windows (проба → WSL2 запасной); R6 нулевые данные врут (только randn + seed); R7 потолок физики без матричных юнитов (якоря успеха заранее, дальше B2/B3).
- Единственный внешний источник: README Tensile ([ROCm/Tensile](https://github.com/ROCm/Tensile)); точный коммит — из submodule-указателя rocBLAS 7.1.1, не угадывать.

## 19. B1-трансфер: MAC-конфиги с RDNA3/RDNA2 (2026-11-29, настоящая идея §3)

Инструменты: `b1/parse_donor.py` (MAC-фильтр: нет MFMA/WMMA/DOT, WS32, свой ISA) → `b1/donor_mac.csv` (8455 решений) → `b1/diff_transfer.py` (сверка победителей по ключам) → `b1/transfer_seeds.csv` (36 строк-приоритетов).

Что переносят (параметры, не код — код всегда свежий под gfx1010):
- SS/GEMV (главный выигрыш, у нас тут только фолбэк): MT16x16/TT2_2/WG8_8, MT32x16/TT2_2/WG16_8, MT64x32/TT4_4 (GLVW1, WGM 1/4/8) — tuned-победители мелких шейпов на донорах.
- SS big-M (приоритизация форка §18.2): WGM8+MT128x64/TT8_8 (2352 ключа), DU16 MT128x128x16/MT128x256x16/TT8_16.
- HH/HPA (gfx1030, RDNA2-MAC): MT128x128x16/TT8_16/GLVW8 (309 ключей) — кандидаты против текущего hh-оверрайда.
- I8I: переноса нет (доноры — матричные/dot), готовить с нуля к B6.
- Не подошло: HH/HPA/I8I gfx11 (100% WMMA), gfx1200/1201 (только lazy-пустышки), SS 1101/1102/115x (стабы по 1 кернелу), gfx906 (огромные MAC-таблицы, но wave64 — второй эшелон, только значения MT/DU/GSU/WGM как хинты).

Поправка к §18.2 шаг 2: fork-пространство не расширяется вслепую — первыми пробуются строки transfer_seeds (Two-Stage: донорские победители → плотный добор вокруг них).


## 20. Закрытие A-трека: итоговые вердикты (2026-11-29)

Сводка по всем пяти задачам. «Принято» = код в дереве и работает; «откачено» = изменений нет.

| ID | Что делали | Вердикт | Доказательство / цена |
|---|---|---|---|
| **A1** | `compiler_inputs_version()` — blake3(шимы + ockl + ptx_impl) в ключе кэша модулей | **Принято** (инфра) | Ключ реально меняется при смене шимов; но **правка `.bc` сама по себе ключ не двигает** — при ручной пересборке шимов надо чистить `%LOCALAPPDATA%\zluda\ComputeCache\zluda2.db` (проверено на A3: без чистки исполнялся старый модуль) |
| **A2** | `ZLUDA_DUMP_DIR` (`linked.ll`/`opt.ll`/`asm`/`o`) + шимы ldmatrix x1/x1_trans | **Принято** | Дамп реально работает и окупился: именно им локализован A3 (видно, что горячее ядро использует только `shfl.sync.down`, без `wfred`/`ds_bpermute`). Дамп пишется только при компиляции — из кэша файлов не будет |
| **A3** | `ZLUDA_WAVE64` (WGP vs CU) + корректная волновая семантика шимов | **Откачено в дефолт, код оставлен экспериментальным** | Довели шимы до правильной семантики (shfl/ldmatrix wrap+base, `%laneid`→0..31), регресса wave32 нет (err ≤0.00098) — **но ошибки wave64 остались бит-в-бит те же** (33.78/37.15/29.99/35.46/37.48). Причина вне шимов: гость (Triton) скомпилирован под warp_size=32 и раскладывает LDS-reduction на 4 варпа, а WGP даёт 2 волны по 64 → половина слотов LDS не пишется. Лечится только kernel-level специализацией (`warp_size=64`), не эмуляцией. **Дефолт остаётся CU/wave32** |
| **A4** | FMF `AllowContract\|AllowReassoc` на fadd/fmul/fsub/llvm.fma (только Normal) | **Принято как корректность, перф-эффекта нет** | FA 3.09/11.00 vs база 3.10/10.99 — шум; grad err ≤0.0039 в допуске. Снятие DOT-потолка — в fallback MMA, не во FMF |
| **A5.1** | `cp.async` 16Б → 2×i64 + `!nontemporal` на `.cg` | **Принято** | Корректный lowering (i128 плох на gfx10); на FA эффекта нет — FA-конфиги не эмитят `cp.async` (только mm.ptx K-loop, 14 мест) |
| **A5.2** | `wait_group`/`wait_all` → `s.waitcnt(0)` | **Откачено** | Измерено −1…−2% на fwd+bwd: чистый drain без overlap — только цена. `nop` остаётся до настоящих async-копий |
| **K-loop 68.36** | «known issue» из `correctness.py` | **Закрыт: баг теста** | Тест писал только столбцы 0..31, остальное — `torch.empty`; в записанной полосе err 0.0156. После фикса (2D-сетка, `zeros`) — **0.0279**, согласуется с torch fp16 0.03116 |

**Вывод по треку A:** компиляторный трек дал исключительно инфраструктуру (A1 кэш, A2 дамп, A3 эксперимент + починенная волновая семантика) и ноль перф-прироста. Все реальные ускорения на сегодня — из B1 (tuned rocBLAS): fp32 5.12→7.81, fp16 4.01→6.68, bf16 2.81→4.21 TF. Потолок без матричных юнитов упирается в B-трек, а не в кодоген PTX.

**Что осталось незакрытым и почему это нормально:** A3 требует пересборки гостя под warp_size=64 (вне нашего контроля для Triton/llama.cpp); A5 требует настоящего pipelined-кернела с stages>1, которого у нас нет.

**Очередь дальше:** B2 (GEMV/skinny) — единственное место, где tuned-таблицы пусты и свежий тюнинг обязан дать выигрыш; затем B6 (int8 с нуля — переноса нет).
