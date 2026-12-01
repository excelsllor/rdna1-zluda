---
tags:
  - треки
  - планы
date: 2026-11-24
status: активно
aliases:
  - "Треки"
  - "Планы E/F/G"
  - "A-B-C-D треки"
---

# 60 Треки и планы (E, F, G, B)

> [!info] Что внутри
> §1 — таблица треков A/B/C/D с ожидаемыми эффектами (отсюда берутся задачи). §13/§14/§15 — исследовательские треки E (низкоуровневая оптимизация RDNA1), F (интеллектуальный компилятор), G (runtime и управление GPU). Всё дословно.

## Как этим пользоваться

- **Треки A (компилятор)** закрыты: инфраструктура внедрена, перф-прироста нет — итоговые вердикты в [[40 Тупики и почему (сводка)]] (§20).
- **Трек B (GEMM/квант)** — источник всех реальных ускорений: tuned rocBLAS ([[20 Базовые замеры (24-25.11)]]), bf16-патч ([[21 bf16-маршрутизация]]), GEMV ([[22 GEMV M=1 в ZLUDA]]), Q4_K_T/MMV/MMVQ ([[23 Q4_K_T и MMV в llama.cpp]]), Tensile ([[25 Tensile и tuned rocBLAS]]).
- **Трек E** не может улучшить `torch.matmul` (rocBLAS уже на 80% жёсткого потолка) — влияет только на то, что компилируем мы сами (Triton FA/GEMV/decode). Единственная E-задача с положительным ожиданием — **E4 (LDS-free MMA)**; заведомо мертвы E5, E2, E8-как-прозрачная-оптимизация. F4 мёртв (PGO — нет рычага), F8/F9 — первые в плане F.
- **Трек G** дал G4 (CUDA graphs): replay корректен, честные множители 2.04x / 1.64x — [[80 Открытые задачи]] и §21.
- Актуальный список открытого — [[80 Открытые задачи]].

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

## Связанное

- Тупики, включая «мертвые» E-задачи: [[40 Тупики и почему (сводка)]].
- Планы E/F в исходнике (`docs/PLAN_TRACKS_*.md`, 47 и 55 КБ) — закоммичены отдельно; в журнале от них остались выводы (записи 2026-11-29).
- Открытые задачи: [[80 Открытые задачи]].
