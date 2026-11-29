# Агентные тесты ZLUDA/RDNA1 (2026-11-29)

Верификация по артефактам на диске (read-only): 5+1 агентов флота `zluda-agent-test-fleet`
отработали GPU/CUDA/инфраструктурные наборы 29.11.2026, их структурированные отчёты
в транзите обрезаны. Здесь всё пересобрано и перепроверено по JSON/логам/скриптам.
Тяжёлые GPU-тесты не запускались; выполнены только две лёгкие независимые проверки:
(1) быстрый torch-import + `is_pinned()` через `run-zluda.cmd`; (2) CPU pre-commit гейт
`tools/pre_commit_cpu.ps1`. Стенд: RX 5700 XT (gfx1010, 8 ГБ), torch 2.7.1+cu118,
CUDA 11.8, Triton 3.3.1, cuDNN 91301, `AMD Radeon RX 5700 XT [ZLUDA]`, CC 8.6, 20 CU,
8176 МБ (подтверждено и артефактами, и быстрым чеком).

Важные оговорки по методике:
- Агенты работали параллельно; для сериализации GPU-доступа в 18:09 добавлен
  `tools/gpu_lock_run.ps1` (named mutex `zluda_gpu_lock`, строки `GPU LOCK: acquired/released`
  в логах). Ранние прогоны (гейт 17:48) и гейт-обёртки lock не использовали, поэтому
  тайминги между прогонами несравнимы (разброс до ~1.7x, клоки не фиксируются:
  `overdriveN_status=-8` во всех JSON).
- Часть JSON пишется в фиксированные пути и перезаписывается параллельными прогонами.
  Ниже указано, какие копии сохранены (`*_agent17`, `probe_agent20`, `phase2_before_agent20`).
- `bench/results/infra/probe.json` был обновлён уже после прогонов тестеров: на момент
  начала проверки (18:49) там был `NameError`, в 18:50–18:51 файл и `bench/infra_probe.py`
  исправлены и перезапущены (см. §6.3). Исходные артефакты сохранены.

---

## 1. Инфраструктура (гейт, launchers, safe-run, pre-commit)

**Гейт (`bench/regression_gate.py`, `tools/run_gpu_ci.ps1`).**
- `bench/results/infra/gpu_ci-20261129-181244.log`: phase2 9/9, attn_fused_gen
  `ctx=1024:1.265x, ctx=2048:0.994x`, shim 4/4, train 7/7, `checks=36 bad=0 regressions=0`,
  **REGRESSION GATE: PASS**.
- `bench/results/infra/gpu_ci-20261129-174830.log`: те же 4 набора rc=0, checks=36 bad=0
  regressions=0, PASS (attn 1.213x/1.01x).
- `bench/results/regression_gate.json` (tag `ci-20261129-181244`): `ok=true`, `failures=[]`,
  `regressions=[]`; метрики против `gate_baseline.json` (10 метрик, 2026-11-28T22:49:27):
  gqa_decode 87.6 против 146.1 мкс, add_rms_norm 33.3 против 70.8, gqa_m1 91.2 против 138.5,
  embedding 21.2 против 46.0, sampling 323.3 против 437.7, int8_prefill 474.4 против 484.3,
  dequant 207.4 против 239.3 мкс; attnfused 1.265/0.994. Ни одна метрика не хуже baseline на
  порог +40% (ratio>1/0.714). Гейт добавил `attn_fused_gen.py` в обязательные прогоны
  (диф `bench/regression_gate.py`).
- Ранее 28.11 гейт падал трейсбеком `UnboundLocalError: local variable 'checks'` на
  `regression_gate.py:92` (`gpu_ci-20261128-231915.log`, `-232002.log`); после правки
  232040 PASS. Сегодняшние прогоны чистые.
- Косметика: `checks=36` — это 20 уникальных проверок сьютов + 16 ключей-дублей,
  добираемых `collect_metrics()` из JSON-файлов; на pass/fail не влияет.

**Launchers.** `run-zluda.cmd` используется всеми прогонами (все логи `GPU LOCK`/`SUMMARY`
через него). `comfy-zluda.cmd`/`comfy-zluda-nodes.cmd` в рабочем дереве изменены сегодня:
добавлен `--disable-cuda-malloc` (плюс уже были `--disable-pinned-memory`,
`--disable-smart-memory`, `--use-pytorch-cross-attention`, `--force-fp16`).

**Safe-run.** `tools/safe-run.ps1` + `tools/doctor.ps1` + `tools/gpu_watchdog.ps1`.
- `G:\zluda\watchdog\watchdog-20261129-181442.watchdog.log`:
  START → poll `device=OK` → workload completed(exit=0) → END reason=completed(exit=0).
- `%TEMP%\safe_run_20261129-181442.log`: то же, `reason=completed(exit=0)`.
- preflight: `%TEMP%\safe_run_preflight.log` — `cuda_available: True`, `sanity_sum: 256.0`,
  `free_mb: 8004`; `%TEMP%\doctor_probe.log` — `cuda: True`.
- Историческая деталь: в `watchdog-20261128-23*.log` три прогона падали
  `RuntimeError: Found no NVIDIA driver` — запуск python напрямую без `run-zluda.cmd`;
  итоговый wrapper (`safe_run_wrap_*.cmd` → `run-zluda.cmd`) это лечит, финальные
  28.11 и 29.11 прогоны завершились exit=0.

**Pre-commit.** `tools/pre_commit_cpu.ps1` (в `git status` чист, в HEAD). Артефакта прогона
тестеров не сохранилось (только `%TEMP%\precommit_selftest.py`), поэтому гейт перезапущен
верификатором 18:59: **PRE-COMMIT: PASS**: patch `patch OK: UTF-8/LF, matches
v7-preview.21..HEAD, applies cleanly to v7-preview.21`; py_compile без ошибок;
`gptq_selftest`/`loader_selftest` err 6e-5 (1 слой), `auto roundtrip: True True False True`;
`baseline metrics: 10`.

**Итог §1: PASS 4 / FAIL 0** (гейт ×2, safe-run, pre-commit; по исходным артефактам тестеров
pre-commit был «требует перепроверки» — проверен отдельно).

---

## 2. CUDA runtime (память, стримы, события, графы, pinned)

`bench/results/infra/cuda_runtime_probe.json` (18:21:19) — **10/11 PASS**, 1 FAIL:

| проверка | итог | цифры |
|---|---|---|
| device_context | PASS | RX 5700 XT [ZLUDA], cu118, CUDA 11.8, CC 8.6, 20 CU, 8176 МБ |
| alloc/copy/free | PASS | 16 МиБ, h2d/d2h/d2d bit-exact, memset ok, reserved 54→0 МБ после free |
| streams/events | PASS | 2 стрима, 3 события, elapsed 0.655 мс, fork_join_err 0.0, async H2D bit-exact |
| **pinned flag** | **FAIL** | `empty(pin_memory=True).is_pinned()=False`, `plain.pin_memory().is_pinned()=False` (все 4 варианта False; payload при этом bit-exact) |
| mem_get_info | PASS | total 8176 МБ, free 6467.4 → 6211.4 → 6467.4 МБ (drop/recover ровно 256 МБ) |
| pinned transfer timing | PASS* | 128 МБ: pageable host_call 7.695 мс (17.44 ГБ/с) vs pinned host_call 0.053 мс (2033.6 ГБ/с), sync_wait 4.797 мс; *примечание probe: асинхронного overlap нет, H2D блокирует host |
| event timing | PASS | event 19.699 мс vs wall 20.382 мс (0.966) |
| CUDA graph capture/replay | PASS | side-stream, capture in/out context ok, 3 replay, err 0.0, deterministic |
| driver/hip/cudart pointer diag | PASS | диагностика; cudart на pin/device тензоры отдаёт **type=3 оба раза** |

`bench/results/infra/probe.json` (актуальный, 18:50:59, после исправления probe) —
**SUMMARY 20/25**, 5 FAIL: `runtime_pinned_memory` (честный FAIL: `is_pinned() is False`),
`cudnn_batchnorm` (CUDNN_STATUS_NOT_SUPPORTED), `cudnn_lstm`/`cudnn_gru`
(CUDNN_STATUS_INTERNAL_ERROR, MIOpen launch error), `cusolver_linalg`
(`cublasDgemm NOT_SUPPORTED`). Fallback-проверки BN/LSTM — OK; sdpa_math OK.
Исходный артефакт тестеров (18:23–18:39) давал тот же 20/25, но pinned падал с
`NameError: name 't' is not defined` — это баг самого probe, не ZLUDA (см. §6.3).

**Pinned root cause (диагностика).** `bench/results/infra/pointer_attr_micro{,2,3_bisect}.json`:
- `pointer_attr_micro.json`: для «сырых» буферов всё правильно — cudart `cudaHostAlloc` → type 1
  (host), `cudaMalloc` → type 2 (device); nvcuda `cuPointerGetAttribute` для тех же буферов
  тоже 1/2; `cudaHostGetFlags` = rc 801 (не реализовано) и у nvcuda, и у cudart.
- `pointer_attr_micro2.json`: в свежем процессе torch-тензоры классифицируются правильно
  (pin → 1, device → 2), nvcuda attr2 = 1/2, hip = 1/2.
- `pointer_attr_micro3_bisect.json`: в другом процессе cudart уже на t0 (до matmul/empty_cache)
  отдаёт **type=3** и для pin, и для device; операции состояние не меняют.
- Вывод: слой nvcuda/hip в порядке; ломается путь `cudart64_110.dll` (torch `isPinnedPtr` →
  `cudaPointerGetAttributes` → type=3 вместо 1), причём недетерминированно между процессами.
  Точный механизм **требует перепроверки** (генератор `zluda_pinned_minimal.py` создан, но
  артефакта его прогона нет). Обходы: `--disable-pinned-memory` (ComfyUI), не полагаться на
  `is_pinned()`; тест `pinned_transfer_timing` показывает, что фактические копии bit-exact.
- Независимая быстрая проверка верификатора подтвердила: `torch 2.7.1+cu118`, CUDA 11.8,
  устройство `AMD Radeon RX 5700 XT [ZLUDA]`, `is_pinned` = False и для
  `torch.empty(..., pin_memory=True)`, и для `.pin_memory()`.

**Итог §2: PASS 30 / FAIL 6** (30 = 10 runtime-probe + 20 infra-probe; 6 = 1 + 5,
pinned учтён в обоих probe; raw cuDNN/cuSOLVER — известные документированные пробелы).

---

## 3. CUDA-библиотеки (BLAS/FFT/SPARSE/RAND/DNN/SOLVER)

`%TEMP%\agent16_cuda_libs_combined.json` — **39/39 функциональных проверок PASS**
(merge: blas 20, dnn 9, expected 4, fp64 6; отдельными прогонами fft 3/3 и sparse 4/4).
Ключевые числа:
- **BLAS** (cublas): fp32 GEMM rel_l2 5.7e-7, fp16 2.1e-4, bf16 1.7e-3; batched fp32 2.0e-7;
  gemv fp32 8.4e-8 / fp16 2.1e-4; addmm 5.7e-7; F.linear fp16 3.0e-4 — в допусках.
- **FFT** (cufft): fft/ifft 1D-4096 roundtrip max_abs 7.15e-7, vs CPU rel_l2 1.36e-7;
  c2c roundtrip 9.5e-7; rfft2/irfft2 8.3e-7.
- **SPARSE** (cusparse): COO/CSR mm на целочисленных значениях — точно 0.0 (nnz 3073);
  random rel_l2 5.8e-8.
- **RAND** (curand): randn mean −8.5e-5, std 1.00117; rand mean 0.49984, std 0.28880;
  dropout zero_fraction 0.2996, kept scale 1.42857 — детерминизм по seed подтверждён.
- **DNN**: conv2d fp32/fp16 3x3/5x5, maxpool 2x2/3x3, conv_transpose2d fp32/fp16 — PASS;
  нативные fallback BN и LSTM — PASS (в допусках).
- **SOLVER/fp64**: h2d/d2h fp64 bit-exact; `cublasDgemm`/`cublasDgemv` —
  CUBLAS_STATUS_NOT_SUPPORTED; `linalg.solve` — CUSOLVER_STATUS_INTERNAL_ERROR;
  fp32 GEMM после пойманных ошибок работает (rel_l2 2.05e-7). Дополнительно
  `%TEMP%\agent20_extra.log`: fp32 `linalg.solve` тоже недоступен для 4–64 (Sgetrf/Sgetrs
  → CUSOLVER_INTERNAL/CUBLAS_NOT_SUPPORTED), т.е. cuSOLVER не замаплен вообще, а не только fp64.
- 6 проверок «expected_fail» (raw BN/LSTM, fp64 GEMM/GEMV/solve, процесс жив) — PASS как
  ожидаемое поведение, они же входят в 39.

Оговорки:
- Первый прогон `agent16_cuda_libs_run.log` (18:25) дал 8 FAIL — это баги тест-харнесса
  (`view_as_real` на вещественном тензоре, random вместо integer для exact-проверки cuSPARSE,
  неверный bias в convT, device-mismatch в fallback BN), а не ZLUDA. После правки харнесса
  (`agent16_cuda_libs_test.py`, 18:29:30) блас/ффт/спарс/днн/фп64 прогоны чистые;
  «39/39» относится к финальному харнессу.
- **Новый дефект платформы (см. §6.1):** процессы, использовавшие cuFFT/cuSPARSE, завершаются
  аномально (0xC0000409 / 0x80000003) уже после записи корректных результатов, на detach DLL;
  cuBLAS/cuDNN/cuSOLVER такого не дают. На функциональный PASS не влияет, но ломает rc в CI.
- `rocblaslt error: Cannot read "TensileLibrary_lazy_gfx1010.dat"` — известный шум fallback'а
  rocBLASLt, на результаты не влияет.

**Итог §3: PASS 39 / FAIL 0** (+1 дефект code-path: teardown crash, §6.1).

---

## 4. Ядра Triton / шимы / квантизация

**Phase-2 ядра.** `bench/results/phase2_kernels_agent17.json` (сохранённая копия агента 17) —
9/9 OK (он же в гейт-логах `SUMMARY 9/9`): gqa_decode_correctness 5.6e-5/3.0e-5/6.9e-5;
gqa_decode_speed 151.1 мкс (1.15x, gate-прогон 87.6 мкс, agent20 — 88.4 мкс, разброс из-за
нагрузки); add_rms_norm speed 70.3 vs 107.7 мкс (1.53x); m1 148.1 мкс (1.19x); embedding 40.5 мкс;
sampling 434.5 мкс, top50 40/40; int8_prefill 490.5 vs 236.5 мкс (корректно, но медленнее
dequant-пути); qkv_rope err 1.8e-3/9e-4/1e-3. Gate-лог подтверждает те же 9/9.
- Дисклеймер: `bench/results/phase2_kernels.json` (фиксированный путь) перезаписан агентом 20
  в 18:37; сохранены `phase2_kernels_agent17.json` и `%TEMP%\phase2_before_agent20.json`
  (идентичны), копия агента 20 — `phase2_kernels_agent20.json`. Числа скорости между копиями
  разные (та же нестабильность окружения).

**Шимы.** `shim_smoke` 4/4 PASS: flash_attn_prefill, flash_attn_decode_gqa, xformers_decode_gqa,
bitsandbytes_adamw8bit (`%TEMP%\agent17_logs\shim_smoke.log`; также в гейт-логах).

**Обучение (train_suite).** 7/7 OK: linear fwd/bwd, conv2d fwd/bwd, sdpa_math bwd,
triton_fa bwd, autocast fp16/bf16, bn_rnn fallback bwd, optim8bit step
(`bench/results/train_suite-20261129-181335.json`).

**Fused attention.** `bench/results/attn_fused-20261129-173621.json`:
logits_err 0.0/0.0215 (fp16), baseline 11.2785 мс → fused 8.9935 мс = **1.254x**,
fast-path 48 / fallback 24. Повторно `attn_fused-20261129-181222.json` = 1.2544x.
`attn_fused_gen-*.json` (4 независимых прогона): ctx=1024 speedup **1.213–1.274x**
(89–90 → 109–114 tok/s), ctx=2048 — 0.994–1.01x (выигрыша нет); `tokens_equal` **32/32
в каждом прогоне и на 1k, и на 2k**. Гейт фиксирует 1.265x/0.994x. Итог: заявленные
«1.25x@1k, token equality 32/32» подтверждаются (диапазон 1.21–1.27x).

**GEMV multi-row.** `bench/results/gemv_multirow-20261129-181345.json` — `ok=true`,
**PASS 18 кейсов**: padded-путь (n=896,k=4864, m=3..15) err 0.00195–0.00391,
speedup 2.75/2.40/2.36/2.47/1.06/1.22x vs rocBLAS (triton 99–262 мкс против 266–298 мкс);
12 fallback-кейсов (K=896) без регрессии (34–108 мкс). Лог:
`%TEMP%\agent17_logs\gemv_multirow.log` — `SUMMARY PASS (18 cases)`.

**Квантизация.** `bench/results/quant_checks_agent17-20261129-181531.json` — `status=PASS`,
`fails=[]`, 4 int4 + 4 int8 кейса + GPTQ/AWQ:
- int4 fused GEMV vs fp16: **1.07–3.24x** (4096x4096 m=1: 87.3 vs 282.9 мкс; 2048x1024: 61.9
  vs 168.0; 896x1024 m=4: 58.7 vs 62.9), err vs dequant-ref 0.0039–0.0078;
- int8 fused vs dequant-путь: **2.94–12.09x** (деquant-only занимает 53–80% пути),
  err vs dequant-ref 0.0039–0.0078;
- GPTQ/AWQ unpack round-trip (CPU): gptq_err = awq_err = 6e-5, shapes 256x128.
Числа полностью совпадают с `%TEMP%\agent17_logs\quant_checks.log`.

**Итог §4: PASS 50 / FAIL 0** (20 проверок сьютов гейта + 18 GEMV + 8 quant + 2 loader + 2 attn).

---

## 5. Движки (llama.cpp F16/F32/FA1, ComfyUI startup)

**llama.cpp** (кастомный compute_86-PTX билд `a28feb4`, `-ngl 99`, `GGML_CUDA_DISABLE_GRAPHS=1`,
`GGML_CUDA_PDL=0`, модель qwen2.5-0.5b):
- F16 `-fa 0`: `bench/results/llamacpp_f16_fa0.log` — pp64 **869.36 ± 16.77 t/s**,
  tg8 **25.84 ± 0.05 t/s** (18:11). Повтор 18:41 (`llamacpp_f16_fa0_agent20.log`) —
  pp64 **1070.57 ± 7.23**, tg8 **25.70 ± 0.04**.
- F32 `-fa 0`: `bench/results/llamacpp_f32_fa0.log` — pp64 **639.19 ± 0.52 t/s**,
  tg8 **12.16 ± 3.99 t/s**.
- F16 `-fa 1` (ожидаемый FAIL): `bench/results/llamacpp_f16_fa1.log` — `CUDA error: named symbol
  not found` в `ggml_cuda_flash_attn_ext_mma_f16_case` (fattn-mma-f16.cuh:2252, вызов
  `cudaFuncSetAttribute(...MaxDynamicSharedMemorySize...)`); ни одной строки бенчмарка нет.
- Q4_K_M + `GGML_CUDA_FORCE_CUBLAS=1`: `%TEMP%\llama_q4_fc3.log` содержит только
  `ggml_cuda_init` (154 Б) и не доходит до бенчмарка (fc/fc2 логи пустые); после попыток
  `%TEMP%\san_llama.out`/`san_fa1.out` показывают живую GPU (matmul 2.6–2.8 мс,
  8192x4096 x10 157–194 мс). Документированный «завис → watchdog kill» отдельным логом
  НЕ подтверждён — **требует перепроверки**.
- **Расхождение с документацией:** `%TEMP%\llama_f16_fa0.log`/`llama_f32_fa0.log` (26.11) и
  `docs/LLAMACPP_VULKAN_VS_ZLUDA.md` дают F16 pp64 **1762**, tg4 **172**; F32 pp64 **2841**,
  tg4 **139**; долгоконтекстные 6144/3294/732 prefill и 184 decode @2k/8k/32k. Сегодняшние
  короткие прогоны в 2–7 раз медленнее (tg стабильно ~25.7 в двух прогонах), при том что
  бинарь/модель/флаги те же. Причина не установлена (нагрузка CPU/GPU, клоки, фон агентов) —
  числа за сегодня считать валидными только как «работает/crash-free», абсолютные —
  **требует перепроверки на простое**.

**ComfyUI startup.** `bench/results/comfyui_startup-20261129-181413.json`:
`ready=true`, `startup_seconds=16.0`, версия 0.45.0, `node_count=1058`, `object_info_seconds=0.3`,
`ready_stable=true`, `port_closed_after_kill=true`; устройство cuda:0 RX 5700 XT [ZLUDA],
VRAM 8573157376/8411807744; лог `bench/results/comfyui_startup.log` заканчивается
`To see the GUI go to: http://127.0.0.1:8188`. Запуск с обходами: `--disable-pinned-memory`,
`--disable-cuda-malloc`, `--disable-smart-memory`, `--use-pytorch-cross-attention`,
`--force-fp16`, `--disable-all-custom-nodes` (`ZLUDA_AUTO_OPS=1` в launcher'е).
`%TEMP%\comfyui_startup.log` из задания отсутствует — лог пишется в `bench/results/`.

**ComfyUI e2e (доп. артефакт).** `%TEMP%\comfy_e2e.log` + `%TEMP%\comfy_e2e_result.json`
(comfy-zluda-nodes.cmd, Flux2 GGUF, 704x704, 4 шага): сервер поднялся, модель загрузилась
(Flux2 TE 2813.5 МБ), но KSampler (node 16) упал:
`AttributeError: 'dict' object has no attribute 'get_model_object'` в
`comfy/sample.py:48 fix_empty_latent_channels`; `outputs={}`, prompt executed 263.31 с.
Ошибка workflow/GGUF-загрузчика (модель пришла как dict), не похожа на дефект ZLUDA-рантайма;
e2e-генерация **не достигнута** — требует перепроверки на поддерживаемой связке моделей.

**Итог §5: PASS 4 / FAIL 1** (F16 fa0, F32 fa0, ожидаемый FAIL FA1 подтверждён, ComfyUI startup;
FAIL — ComfyUI e2e, вне ZLUDA-атрибуции; Q4_K_M — требует перепроверки).

---

## 6. Новые найденные проблемы

### 6.1. Падение процессов на detach после cuFFT/cuSPARSE (новое)
Корректная работа с `torch.fft.*` или `torch.sparse.mm` в ZLUDA-injected python приводит к
аномальному завершению **после** печати результатов и записи JSON: `-1073740791` =
`0xC0000409 STATUS_STACK_BUFFER_OVERRUN` (чаще) либо `-2147483645` = `0x80000003
STATUS_BREAKPOINT`. Доказательства:
- `%TEMP%\agent16_cuda_libs_run3_blas.log` — blas 20/20 PASS, `GPU LOCK: released
  rc=-1073740791`; `run4_blas_exitfast.log` — даже с `os._exit()` (`EXIT_FAST rc=0`) процесс
  всё равно `0xC0000409`; `run5_diag.log` — fft 3/3 и sparse 4/4 PASS, rc=-1073740791 у обоих;
- `%TEMP%\agent16_cuda_libs_run6_minsections.log` — минимальные 3-строчные репро:
  matmul-only control exit=0, fft-only exit=0x80000003, sparse-only exit=0xC0000409;
- `%TEMP%\agent20_infra.log` — инфра-проба: SUMMARY 20/25 и probe.json записан, но
  `INFRA_PROBE_RC=-1073740791`; `%TEMP%\agent20_verify.log` — rc=-1073740791;
- `%TEMP%\agent16_cuda_libs_combined.json` (`stability_note`) — «4 из 5 blas-прогонов»;
  cuBLAS/cuDNN/cuSOLVER-only секции выходят с 0.
Функциональные результаты не затронуты (данные верны, артефакты записаны), но **CI не должен
доверять exit code** на путях cuFFT/cuSPARSE (наблюдение интермиттентное; причина —
в `DLL_PROCESS_DETACH`, требует дампа/отладки). Ранг: P1/P2.

### 6.2. Pinned memory: корень сужен до cudart, но не устранён
`is_pinned()` = False всегда, хотя `is_pinned`-независимые копии bit-exact. ZLUDA-слой
(nvcuda `cuPointerGetAttribute`) и hip отдают корректные type 1/2, а `cudart64_110.dll`
(через который torch вычисляет `isPinnedPtr`) — type=3; `cudaHostGetFlags` = 801
(не реализовано). Классификация недетерминирована между процессами (micro2 — верно,
micro3/probe — type=3 с t0), т.е. это не следствие matmul/empty_cache. Требует
инструментированного разбора пары cudart↔nvcuda; обход — `--disable-pinned-memory`.
Ранг: P2.

### 6.3. Баг probe исправлен (методическая находка)
В `bench/infra_probe.py` (коммит 50ee16f) проверка pinned содержала `bool(t.is_pinned())`
при неопределённой `t` → `NameError`; любой свежий прогон давал FAIL и SUMMARY 20/25, тогда как
`docs/INFRA_FIXES.md` всё ещё утверждает 21/25. Исправление (рабочее дерево):
явная честная проверка с `RuntimeError`, если `is_pinned()` == False. Перепрогон 18:50:59
(`bench/results/infra/probe.json`) даёт **20/25**, pinned теперь FAIL по реальной причине.
Промежуточная правка в 18:49 дала ложный PASS **21/25** (`%TEMP%\probe_fixed.out` — pinned
«OK» без проверки); финальная версия — 20/25 (`%TEMP%\probe_fixed3.out`). Исходные артефакты
тестеров с NameError сохранены: `%TEMP%\probe_agent15_backup.json`,
`bench/results/infra/probe_agent20.json`, `bench/results/infra/infra_probe-agent15.log`.
Ранг: P2 (доверие к отчётности).

### 6.4. llama.cpp: FA1 и Q4 по-прежнему заблокированы
`-fa 1` воспроизводимо падает `named symbol not found` на `cudaFuncSetAttribute` в
`ggml_cuda_flash_attn_ext_mma_f16_case` (fattn-mma-f16.cuh:2252) — нужен конкретный
MMA-fatnn-вариант (soft-MMA PR #551 покрывает лишь несколько shapes). Q4_K_M +
`GGML_CUDA_FORCE_CUBLAS=1` не доходит до бенчмарка (лог 154 Б, только init; после — GPU жива).
Рабочий путь без изменений: F16/F32 GGUF, `-fa 0`, `-ngl 99`, graphs/PDL off.
Ранг: P1 (функциональный), но известен с 28–29.11.

### 6.5. cuSOLVER не работает и для fp32 (уточнение)
Кроме заявленного `cusolver fp64` (Dgemm NOT_SUPPORTED), `torch.linalg.solve` fp32 для 4–64
тоже падает (Sgetrf/Sgetrs → CUSOLVER_INTERNAL/CUBLAS_NOT_SUPPORTED;
`%TEMP%\agent20_extra.log`, `bench/results/verify_agent20-extra-20261129-184219.json`).
Формулировка «cusolver только fp64» неточна — маппинга cuSOLVER нет вовсе. Ранг: P2.

### 6.6. Прочее
- ComfyUI startup впервые достигнут (16 с, 1058 нод) с обходами pinned/cuda-malloc;
  e2e-генерация упирается в GGUF/Flux2-модель (`dict.get_model_object`), не в ZLUDA.
- Шум измерений: gqa_decode 87.6 (гейт) vs 151.1 мкс (agent17) — до ~1.7x; клоки
  недоступны (`overdriveN_status=-8`), параллельные агенты; lock (`gpu_lock_run.ps1`)
  введён только в 18:09. Абсолютные числа между прогонами не сравнивать.
- Артефакт `verify_agent20-20261129-183437_INVALID-own-comparison-bug.json` помечен
  самим агентом как невалидный (ошибка сравнения комплексного FFT, rel_l2 0.71);
  исправлено в `verify_agent20-fftfix-20261129-183613.json` (rel_l2 1.37e-7, 6/7 PASS,
  FAIL только pinned). Хороший пример самокоррекции.

---

## 7. Сводная таблица PASS/FAIL + артефакты

| Раздел | PASS | FAIL | Артефакты (ключевые) |
|---|---:|---:|---|
| 1. Инфраструктура | 4 | 0 | `bench/results/infra/gpu_ci-20261129-174830.log`, `-181244.log`; `bench/results/regression_gate.json`; `bench/results/gate_baseline.json`; `G:\zluda\watchdog\watchdog-20261129-181442.*`; `%TEMP%\safe_run_*.log`; независимый прогон `tools/pre_commit_cpu.ps1` (PASS) |
| 2. CUDA runtime | 30 | 6 | `bench/results/infra/cuda_runtime_probe.json` (10/11); `bench/results/infra/probe.json` (20/25); `bench/results/infra/pointer_attr_micro{,2,3_bisect}.json`; `bench/results/infra/infra_probe-agent15.log` |
| 3. CUDA-библиотеки | 39 | 0* | `%TEMP%\agent16_cuda_libs_combined.json`; `agent16_cuda_libs_{blas,dnn,expected,fp64,fft,sparse}.json`; `%TEMP%\agent16_cuda_libs_run*.log`; `%TEMP%\agent16_min_*.py` |
| 4. Ядра/шимы/квант | 50 | 0 | `bench/results/phase2_kernels_agent17.json`; `shim_smoke`/`train_suite` (гейт-логи); `bench/results/attn_fused-20261129-{173621,181222}.json`; `attn_fused_gen-*.json`; `gemv_multirow-20261129-181345.json`; `quant_checks_agent17-20261129-181531.json`; `%TEMP%\agent17_logs\*.log` |
| 5. Движки | 4 | 1** | `bench/results/llamacpp_f16_fa0*.log`, `llamacpp_f32_fa0.log`, `llamacpp_f16_fa1.log`; `bench/results/comfyui_startup-20261129-181413.json` + `comfyui_startup.log`; `%TEMP%\comfy_e2e.*`; `%TEMP%\agent20_llama.log` |
| **Итого** | **127** | **7** | — |

\* функционально 39/39; отдельно зафиксирован дефект завершения процессов (teardown crash, §6.1) —
в счётчик FAIL не входит, т.к. результаты и данные корректны.
\*\* FAIL — ComfyUI e2e (вне ZLUDA-атрибуции); Q4_K_M — «требует перепроверки», в счётчик не включён.
Счёт pinned в §2 учитывается дважды (в двух разных probe); это разные наборы проверок.

Дополнительно: 3 утверждения помечены **«требует перепроверки»** — механизм pinned
(недетерминизм cudart), причина/частота teardown crash, Q4_K_M-«завис» (нет лога kill),
плюс абсолютные числа llama.cpp (расхождение с документацией).

---

## 8. Что не проверено и почему

1. **Полный llama.cpp-матрикс** (prefill/decode на 2k/8k/32k, 6144/3294/732 и 184 tok/s из
   доков) не перемерялся: сегодня только короткие pp64/tg8 на загруженной машине; числа
   расходятся с документацией в 2–7 раз. Нужен чистый прогон на простое с зафиксированными
   флагами (и, по возможности, с телеметрией клоков).
2. **Q4_K_M hang**: в артефактах только 154-байтный лог инициализации и последующая sanity-проверка
   живой GPU; лога kill от watchdog нет. Утверждение «завис и был убит» опирается на доки,
   не на артефакт → перепроверить под safe-run/watchdog.
3. **Pinned root cause**: определён слой (cudart64_110 → type=3 вместо 1; `cudaHostGetFlags`=801),
   но точный механизм и недетерминизм между процессами не доказаны; минимальный репро
   `%TEMP%\zluda_pinned_minimal.py` создан, но его вывод не сохранён. Нужен парный прогон
   «cudart-only / nvcuda-only / через torch» с логированием загрузки DLL.
4. **cuFFT/cuSPARSE teardown crash**: причина не изолирована (интермиттентные 0xC0000409 /
   0x80000003 на DLL_PROCESS_DETACH; `os._exit()` не помогает); нужен WER-дамп/отладчик,
   для CI — временный workaround «не доверять rc».
5. **Pre-commit**: исходного артефакта прогона тестеров нет, гейт перепроверен верификатором
   вручную (PASS); проверка не покрывает незакоммиченные изменения рабочего дерева
   (`bench/infra_probe.py`, `bench/regression_gate.py`, `comfy-zluda*.cmd` сейчас modified).
6. **ComfyUI e2e**: не достигнут; ошибка в GGUF/Flux2-загрузчике (`dict.get_model_object`),
   к ZLUDA не отнесена. Нужна поддерживаемая связка checkpoint+VAE+CLIP или fix узла.
7. **Телеметрия клоков/питания** недоступна (`overdriveN_status=-8` во всех JSON), поэтому
   абсолютные performance-числа (включая 1.25x attention и 1.87–3.24x quant) подтверждены
   как относительные в пределах одного прогона, но не как воспроизводимые абсолюты.
8. **Не запускались тяжёлые GPU-тесты повторно** (по условию задачи) — всё выше основано на
   артефактах 29.11 + двух лёгких проверках (torch-import/is_pinned, CPU pre-commit).
