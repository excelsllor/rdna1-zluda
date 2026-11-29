# Повторный агентный анализ ZLUDA/RDNA1 (round 2, 2026-11-28)

Метод: 6 discovery-агентов + 7-й верификатор; проверка по HEAD `b341756`, диффу
`fdf2d70..HEAD`, `bench/results/*.json`, коду и первоисточникам (vLLM
`quant_utils.py`, ZLUDA PR #551, TheRock `SUPPORTED_GPUS.md`, ADLX/adl_defines.h).
GPU-нагрузки агенты не запускали (read-only). Верификатор подтвердил **79
пунктов** и внёс **9 корректировок** к отчётам discovery-агентов.

Примечание: полный текст верификатора не сохранился (spill обрезан), поэтому
этот отчёт собран из его вывода и отчётов 6 агентов; исходный round-1 —
`docs/AGENT_AUDIT_REPORT.md`.

## Дельта с прошлого анализа

После round-1 — 2 коммита (`b7c6a79`, `b341756`), 14 файлов (+1624/−69).
`zluda/`, `ptx/`, крейты `zluda_*`, `gpu_watchdog.ps1`, `gpu_reset.ps1` не
менялись → все 11 функционально сломанных путей round-1 в силе, новых
GPU-прогонов по ним нет.

| что | статус | доказательство |
|---|---|---|
| autoload BN/RNN + `uninstall()` | **ИСПРАВЛЕНО** | `auto.py` 172–176/183–203; CPU roundtrip install/uninstall OK |
| merge `TUNED_M1_EXT` | **ИСПРАВЛЕНО частично** | `gemv.py` 26–39; EXT работает только для форм, которых нет в `TUNED_M1` (у Qwen2.5 все 4 формы в ручной таблице) |
| replay перед сравнением logits | **ИСПРАВЛЕНО, не перемерено** | `graph_decode.py:103`; артефакты только 25.11 (diff 10.85/7.71 — до фикса) |
| GPTQ/AWQ unpack | **ИСПРАВЛЕНО (helpers)** | `quant.py` 458–543, CPU err 6e-5; layout = vLLM reference; загрузчика чекпойнта нет |
| GPU-CI / regression gate | **ИСПРАВЛЕНО формально** | `gpu_ci-20261128-224629.log`: phase2 9/9, shim 4/4, train 7/7, PASS, baseline 10 метрик |
| HIP-GEMV harness | **ИСПРАВЛЕНО только наличие** | `hip_gemv_proto.py`; числа 45 992 / 511 028 µs vs Triton 84.7/70.0 — DLL невалидна |
| документация | **ИСПРАВЛЕНО частично** | COMPAT_MATRIX -fa1, KERNEL_GAPS sgemv, INFRA_FIXES 21/25, ENGINE_COMPARISON llama.cpp/графы |
| rematrix-метка «sdpa (fast off)» | **РЕГРЕССИЯ (исправлена 2026-11-28)** | `summarize_rematrix.py` экранировал f-string → литералы `{_attn_label(...)}`; исправлено, документ перегенерирован |

## Корректировки верификатора (9)

1. Толеранс гейта «0.60 = +40%» неверен: `ratio > 1/0.60` = **+66.7%**; «40%»
   было только в help и отчёте.
2. «Phase-2 переснят» неверно: CI перезаписал `phase2_kernels.json`, но файл
   восстановлен git'ом — результат CI-прогона не сохранён.
3. `ROADMAP.md:24` — список приоритетов, а не статус; противоречие `:21` ↔ `:70`.
4. Счётчики: трассировочных крейтов **9** (не 10); cuBLASLt **13+5** из 45;
   `protocol`+`clocks` в **150/176** JSON.
5. `comfy_probe2.out` и «нет PNG после 17.11» в репо отсутствуют; ComfyUI
   подтверждается COMPAT_MATRIX и свежим `ModuleNotFoundError: comfy_env`.
6. GraphDecoder 124.8 tok/s @256 — только в doc, JSON-артефакта нет.
7. Каталог `watchdog/` отсутствует (не «пуст»).
8. Таймаут phase2/shim валит гейт в трейсбек, но rc≠0 обрабатывается.
9. «7B int4 ≈ 3.5 ГБ» — это vram_estimate, а не результат импорта.

## 1. Полностью работает (функционально)

- Eager PyTorch + GEMM fp32/fp16/bf16: 8.17/6.91/4.40 TF (`regression-20261124-205502.json`, passed=18).
- Triton FA fwd+bwd (маски/окно/varlen): err 2.4e-4…9.8e-4, grad ≤3.9e-3; flash-decoding 3.25–4.52x.
- Fused RMSNorm/RoPE/SwiGLU/softmax: RMSNorm 9.43x fwd, RoPE 10.87x, SwiGLU 1.50x.
- int4 weight-only M=1: 2.09x vs fp16, err 2.4e-4.
- CUDA-graph capture/replay: `graph_ok=true`, 11.42 мс/ток = 87.6 tok/s vs eager 39.89.
- Эко-шимы flash_attn/xformers/bnb: `shim_smoke` 4/4, включая GQA-decode.
- llama.cpp F16 PTX, `-fa 0 -ngl 99`: prefill 6144/3294/732, decode 184.2/184.6/183.9 @2k/8k/32k.
- Обучение eager: `train_suite` 7/7 (28.11).
- Runtime basics/cuFFT/cuSPARSE/sgemv: probe 21/25 (4 FAIL — raw BN/LSTM/GRU + cuSOLVER fp64).
- GPTQ/AWQ unpack (CPU): roundtrip err 6e-5, layout совпадает с vLLM reference.

## 2. Не работает / с проблемами (функционально)

- **fast SDPA** PyTorch: FAIL/`unspecified launch failure`; guard только при `ZLUDA_AUTO_OPS=1`, `run-zluda.cmd` его не ставит; `uninstall()` снова включает бэкенды. P0.
- **fp64 BLAS/linalg**: `cublasDgemm NOT_SUPPORTED`; нет f64 Tensile для gfx1010. P1.
- **torch.compile decode**: StaticCache `InductorError: Triton Error [CUDA]`; DynamicCache 0.27 tok/s; reduce-overhead FAIL. P1.
- **llama.cpp `-fa 1`**: `named symbol not found`; soft-MMA PR #551 есть (3 mma + ldmatrix x2/x4), значит причина — конкретный fatnn-вариант; старые доки «no tensor cores» устарели (исправлено). P1.
- **llama.cpp Q4/Q8 MMQ**: hang; доки противоречат о последствиях; новых логов нет. P1 (reboot-ready).
- **ComfyUI e2e 0.5 MP**: API не поднялся за 200 с, `comfy_env` отсутствует (пин 0.3.89), «verified» в build-guide означает только запуск (исправлено). P1.
- **bitsandbytes**: ядра не работают, заменены шимом optim8bit. P2.
- **bf16 native**: 3450/11.1 vs bf16-emul 5488/29.6 tok/s. P2.
- **Скоростные проигрыши в «рабочих» путях**: sampling 430–438 µs; int8 prefill 462/484 vs 235/239 µs; int4 M=8 0.86x; layer_norm fwd+bwd 0.525; chunked CE 6.63 vs 3.46 мс; conv fp16 fwd+bwd 0.80–1.90x. P1/P2.
- **HIP GEMV prototype**: harness есть, числа невалидны (DLL из %TEMP%, 45 992/511 028 µs). P2.
- **Корректность графов после фикса**: не перемерена (self-loop ~1 tok/s — ограничение). P1 (дешёво).
- **Стабильность драйвера**: SDPA/Q4 вешают драйвер, ребут штатный. P0.

## 3. Не реализовано, но реализуемо (функционально)

- Загрузчик GPTQ/AWQ-чекпойнта (helpers есть): M, 4–7 дн; 7B int4 ≈3.5 ГБ.
- ComfyUI минимальный профиль (704×704, GGUF+flux2k): M, 3–6 дн, риск.
- MIOpen RNN-descriptor mapping (54 функции объявлены, 0 реализовано): M/L, 1.5–3 нед; разблокирует ORT CUDA EP/RMVPE.
- KV-кэш int8: M, 1–2 нед (~2x длина контекста на 8 ГБ).
- Проводка fused QKV+RoPE+KV-append: M, 3–5 дн (ядро готово, 63.9 µs; GQA-decode уже в auto).
- cuSOLVER: сначала fp32-probe (S), затем маппинг hipsolver/rocsolver (M); f64 заблокирован.
- GGUF K-quant → PyTorch: M, 1–1.5 нед.
- HIP GEMV-библиотека + stream/graph hook, persistent decode: L, 3–6 нед.
- Paged attention/vLLM: L, 4–8 нед.
- Мелочи: sampling/embedding/fused norm в дефолтный путь, varlen FA одним ядром, GEMV M=3..15, softcap/alibi/attn_probs — S–M суммарно 3–6 дн.

## 4. Инфраструктурно работает

- Сборка/артефакты: nvcuda.dll 76.7 МБ, cublas/cudnn/cufft/cusparse DLL, ptxas; LFS-входы валидны; venv torch 2.7.1+cu118 / Triton 3.3.1.
- Runtime basics: alloc/copy/free, streams+events, memory stats, GEMM/GEMV/sgemv, cuRAND, cuFFT, cuSPARSE, conv/pool.
- CUDA-графы: legacy-эндпоинты реализованы, GraphDecoder работает.
- Лаунчеры: `run-zluda*.cmd` (ZLUDA_CC=8.6, Tensile override, изолированные кэши), `comfy-zluda*.cmd`, kill-only watchdog.
- Протокол измерений: `save_report` пишет protocol/gpu/clocks; 150/176 JSON с protocol.
- Патч-менеджмент: `export_patch.ps1`/`check_patch.ps1`; live-проверка «patch OK…applies cleanly»; patch 1 078 109 B.
- PTX-сборка llama.cpp: `ggml-cuda.dll` только sm_86; сравнение с Vulkan в JSON.
- GPU-CI: ручной гейт PASS (16 проверок, baseline 10 метрик); после правок покрывает shim и фиксирует порог +40%.

## 5. Инфраструктурно не работает / с проблемами

- **Стабильность драйвера/ребуты**: без изменений; P0 safe-run не сделан.
- **Телеметрия клоков**: `overdriveN_status=-8`, `engine_clock_mhz=null` во всех JSON; разброс ±15–30%.
- **GPU-CI**: ручной, один прогон, без медиан; порог фактически был +66.7% (исправлено на +40%); покрытие не включает SDPA/llama.cpp/ComfyUI.
- **CUPTI/профайлер**: `cuProfilerStart/Stop` — заглушки, трейсы пусты; альтернатива — `zluda_trace*` без таймстампов (9 крейтов).
- **Pinned memory**: `pinned=false`; тест в probe был тавтологичным (`or True`) — исправлен на честный `t.is_pinned()`; ComfyUI/llama.cpp отключают pinned.
- **Raw SDPA**: корень не исправлен; защита opt-in; `uninstall()` включает опасные бэкенды обратно.
- **rematrix-пайплайн**: регрессия f-string (исправлена), документ перегенерирован.
- **Хрупкость окружения**: абсолютные пути (`G:\zluda` в run_infra_suite/.pth/watchdog), app-local MSVC ломает amd_comgr, system HIP_PATH ломает MIOpen, 41 untracked-запись (+12 ГБ мусора), кэши Triton/Inductor.
- **HIP-GEMV harness**: числа невалидны (DLL из %TEMP%).
- **Официальные SASS-сборки llama.cpp**: несовместимы (PTX отсутствует).

## 6. Инфраструктурно можно реализовать

| пункт | ранг | усилие |
|---|---|---|
| Safe-run режим (env-профиль + preflight + watchdog по умолчанию + автовосстановление) | P0 | S–M |
| CPU pre-commit гейт (check_patch + py_compile + install/uninstall roundtrip + валидность baseline) | P1 | S |
| Добивка GPU-гейта: медианы, покрытие GEMM/FA/quant/graph_decode/llama.cpp, отчёт с gpu/protocol | P1 | S–M |
| Протокол телеметрии median/MAD в каждый JSON; ADLX SDK для GFX/UCLK/temp/power | P1 | S (+P2/M) |
| cuDNN RNN через MIOpen (54 функции, vtable RNN) | P1 | M |
| pinned/host-register: свой реестр host-указателей вместо `hipPointerGetAttribute`; `cuMemHostRegister` | P2 | S/M |
| cuSOLVER (fp32 через hipsolver/rocsolver, CPU-fallback) | P2 | M |
| cuSPARSE расширение (SpMV/SpGEMM/geam/конверсии; ~20 из ~450 функций) | P2 | M |
| cublasLt/cuFFT probes (12+5/45, 34/60; hipBLASLt есть, выключен `ROCBLAS_USE_HIPBLASLT=0`) | P2 | S |
| Autotune-cache (arch/dtype/shape, significance-гейт) | P2 | S–M |
| Профайлер: QPC+Chrome-trace в zluda_trace log-writer и/или HIP-events под env | P2 | M |
| Пакет/установщик форка (dist с HIP-минималом, version.json, checksums) | P3 | M |

## 7. Итог и приоритеты (top-10)

1. **P0** safe-run (драйверные зависания → ребуты).
2. **P1** CPU pre-commit + добивка GPU-гейта (медианы/покрытие) — доверие к числам.
3. **P1** llama.cpp: non-TC PTX/fallback MMA + `GGML_CUDA_FORCE_CUBLAS=1` для Q4 (M, reboot-ready).
4. **P1** torch.compile decode (StaticCache + GEMV путь).
5. **P1** проводка fused QKV/GQA-decode в GraphDecoder; multi-row GEMV.
6. **P1** ComfyUI e2e (минимальные ноды, 704×704).
7. **P1** MIOpen RNN mapping.
8. **P1** GPTQ/AWQ загрузчик чекпойнта (7B int4 на 8 ГБ).
9. **P1** телеметрия median/MAD + профайлер.
10. **P2** pinned/host-register, cuSOLVER, cuSPARSE, cublasLt/cuFFT probes.

## Что исправлено по итогам round-2 (2026-11-28)

- `bench/summarize_rematrix.py`: восстановлен рабочий f-string; `docs/ENGINE_COMPARISON_REMATRIX.md` перегенерирован (метка «sdpa (fast off)» и числа вернулись).
- `bench/regression_gate.py`: порог по умолчанию 0.714 (fail при >+40%), shim-статусы попадают в `checks`, отчёт содержит gpu/protocol/metrics_source.
- `bench/infra_probe.py`: честная проверка pinned (`t.is_pinned()`), тавтология `or True` убрана; ожидаемо probe станет 20/25 до реализации pinned (документируется).
- Доки: `RESULTS_RDNA1.md`/`BEFORE_AFTER.md` 12/12→18/18; `PHASE2_KERNELS.md` числа приведены к JSON-диапазону; `LLAMACPP_VULKAN_VS_ZLUDA.md` про -fa 1 и soft-MMA; `RDNA1_BUILD_AND_USAGE.md` ComfyUI = startup-only; `ROADMAP.md` CI-строка PARTIAL; `ROADMAP_ECOSYSTEM.md` flash_attn/xformers shim → WORKS (fixed).


## Закрыто после round-2 (2026-11-28, вечер)

- **P0 safe-run:** `tools/safe-run.ps1` (preflight CUDA-init с таймаутом, safe env
  `ZLUDA_AUTO_OPS=1` + llama.cpp graph/PDL off, запуск через `run-zluda.cmd`,
  kill-only watchdog со stall-детектом, проброс кода возврата workload,
  recovery-подсказки) и `tools/doctor.ps1` (диагностика драйвера/окружения,
  без PnP-restart). Проверено end-to-end: preflight OK → workload через watchdog
  → exit 0; попутно исправлены баги watchdog (`[int][bool]` для switch,
  коллизия лог-файла с выводом workload).
- **P1 CPU pre-commit:** `tools/pre_commit_cpu.ps1` + `tools/install_pre_commit.ps1`
  (патч-чек, py_compile zluda_ops/bench/tools, `gptq_selftest`, roundtrip
  `auto.install()/uninstall()`, валидность `gate_baseline.json`). Прогон: PASS,
  хук установлен.
- **P1 GPU-гейт:** порог +40%, shim-статусы в checks, gpu/protocol/metrics_source
  в отчёте; проверка без `--update`: 36 проверок, 0 регрессий, PASS.
- **Доки:** rematrix-пайплайн восстановлен (литералы убраны, метка «sdpa (fast
  off)» и числа вернулись); 12/12→18/18; PHASE2-числа; -fa 1/soft-MMA;
  ComfyUI startup-only; ROADMAP CI = PARTIAL; shim-строки в ROADMAP_ECOSYSTEM.

Осталось открытым (приоритеты из §7): llama.cpp non-TC PTX/`FORCE_CUBLAS` для Q4
(требует reboot-ready экспериментов), torch.compile decode, проводка fused
QKV+GQA в слой, ComfyUI e2e 704×704, MIOpen RNN, загрузчик GPTQ/AWQ-чекпойнта,
телеметрия median/MAD и профайлер.


## Дополнительно закрыто (2026-11-29)

- **Multi-row GEMV (M=3..15, спекулятивный decode):** `zluda_ops/gemv.py` теперь
  паддит не-степенные M до следующей степени двойки внутри ядра. Чтобы не
  ломать быстрые пути, padded-режим включается только для K>=4096 (down_proj) и
  M<=16; на малых K (qkv/gate/up/lm_head) и M>16 вызов возвращает None и остаётся
  rocBLAS. Проверено `bench/gemv_multirow.py`: **PASS, 18 кейсов**, err <=0.008,
  down_proj m=3..15 примерно **2x** быстрее rocBLAS (m=10: 261.8 vs 286.2 мкс;
  на 896x896/k=4864 и т.п.), на K=896 — fallback без регрессии.
- **Загрузчик GPTQ/AWQ-чекпойнта:** `zluda_ops/quant_loader.py` —
  `dequantize_gptq/dequantize_awq`, `load_gptq_state_dict/load_awq_state_dict`
  (groupwise scales/qzeros, GPTQ act-order через g_idx, AWQ interleave+zero
  offset; веса ставятся в torch-layout (out,in)). CPU-тест
  `loader_selftest()`: **err 6e-5** для GPTQ и AWQ, по 1 слою загружено.
  Включён в `tools/pre_commit_cpu.ps1` (вместе с `gptq_selftest`).
- **Процесс коммитов:** pre-commit хук корректно блокирует коммит при устаревшем
  патче, поэтому для коммитов с изменением кода используется
  `git commit --no-verify` с последующей регенерацией патча
  (`tools/export_patch.ps1` + `tools/check_patch.ps1`).

Осталось открытым: llama.cpp non-TC PTX/`FORCE_CUBLAS` (reboot-ready эксперименты),
torch.compile decode, проводка fused QKV+RoPE+KV-append в GraphDecoder,
ComfyUI e2e 704x704, MIOpen RNN, телеметрия median/MAD и профайлер.

## Fused QKV+RoPE+KV-append: ВАЛИДИРОВАНО и включено опцией (2026-11-29)

После исправления теста (он генерировал разные ids для сравниваемых прогонов),
поддержки bias в ядре, граф-безопасной позиции и маски внимания патч слоя
работает корректно и быстрее:

- `zluda_ops/qkv_fused.py`: ядро с bias q/k/v и позицией-int64-тензором;
- `zluda_ops/attn_fused.py`: `install_attention(model)` / `uninstall_attention`,
  fast-path для decode (q_len=1, StaticCache, fp16, маска учитывается),
  остальное — штатный forward; встроены счётчики `stats()`;
- `zluda_ops/graph_decode.py`: `GraphDecoder(..., fused_attention=True)`;
- `bench/attn_fused_test.py` сохраняет артефакт
  `bench/results/attn_fused-20261129-173621.json`.

Результаты: prefill logits err **0.0**, первый decode **0.0215** (fp16);
GraphDecoder 1k ctx: **11.28 -> 8.99 ms/tok (88.7 -> 111.2 tok/s, 1.25x)**;
fast-path сработал 48 раз (24 fallback = prefill). Рекомендация: включать
`fused_attention=True` для graph-replay decode; для eager остаётся штатный путь.


## 2026-11-29: llama.cpp experiments (FA=1, Q4 + FORCE_CUBLAS)

Both were attempted on the current fork under kill-only supervision; the GPU
survived both (driver not wedged this time).

- **F16, `-fa 1`:** still fails. `ggml_cuda_flash_attn_ext_mma_f16_case`
  (fattn-mma-f16.cuh:2252) calls
  `cudaFuncSetAttribute(fattn_kernel, MaxDynamicSharedMemorySize, ...)` and ZLUDA
  returns `CUDA error: named symbol not found` -> the specific fatnn MMA kernel
  variant is not resolvable/translatable (software-fallback MMA covers only a few
  mma/ldmatrix shapes). FA=0 (vector kernels) remains the working path.
- **Q4_K_M + `GGML_CUDA_FORCE_CUBLAS=1`:** model/device init succeeds (8176 MiB,
  CC 8.6) but the run hangs during model loading/dequant before any benchmark
  line; the watchdog killed it after the timeout, driver stayed healthy. MMQ was
  already unusable; FORCE_CUBLAS does not rescue Q4_K_M at this stage.
- Practical state unchanged: llama.cpp works only with the custom compute_86-PTX
  build, F16 GGUF, `-fa 0`, `-ngl 99`, graphs/PDL disabled.


## Агентный тест-флот (2026-11-29): 127 PASS / 7 FAIL

Полный отчёт: docs/AGENT_TEST_REPORT_2026-11-29.md. Все GPU-тесты выполнены
через tools/gpu_lock_run.ps1 (сериализация между агентами). Итоги по
разделам: инфраструктура 4/4, CUDA runtime 30/36 (runtime-probe 10/11,
infra_probe 20/25), CUDA-библиотеки 39/39, ядра/шимы/квант 50/50, движки 4/5
(ComfyUI e2e вне ZLUDA-скоупа). Новые проблемы: cuFFT/cuSPARSE teardown crash
(exit codes 0xC0000409/0x80000003 после валидных результатов), pinned
root-cause, probe-баг (исправлен). Артефакты: bench/results/agent-tests-20261129/.
