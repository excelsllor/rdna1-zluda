---
tags:
  - апстрим
  - аналоги
  - hetgpu
date: 2026-11-24
status: исследование
aliases:
  - "Аналоги"
  - "hetGPU"
  - "Что взять у других"
---

# 31 Аналоги и hetGPU

> [!info] Что внутри
> §8 — аналоги-трансляторы и что у них взять; §9 — разбор hetGPU (arXiv:2506.15993), который оказался форком того же ZLUDA. Оба раздела — дословно.

## Главное

- Наш A3 (`ZLUDA_WAVE64`, CU vs WGP) **совпал с решением Triton** (`wgp_cu_mode`, `+cumode`) — это валидация пути, а не случайность.
- hetGPU — не сторонний проект, а **форк `vosen/ZLUDA`** (ветка `tmatmul`), то есть код совместим с нашим; цифр TFLOPS в статье нет, только направление.
- Брать: arch-гейты Triton, `mmq-config-gcn.cuh` из llama.cpp, HIPIFY-таблицы, паттерны chipStar, рецепты `lshqqytiger/ZLUDA`.
- Не брать: закрытый SCALE, архаичный gpuOcelot/Coriander, обновление ROCm.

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

## Связанное

- A-бэклог, выросший из этих разделов: [[80 Открытые задачи]].
- arXiv-обзор (там же WarpDRF и rawkward, которые нужны для DPP): [[32 arXiv-обзор и Ginkgo]].
- Почему WGP-путь всё равно закрыт: [[40 Тупики и почему (сводка)]].
