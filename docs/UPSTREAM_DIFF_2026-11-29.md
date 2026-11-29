# Апстрим ZLUDA: разбор 48 новых коммитов и план мержа

Дата анализа: 2026-11-29. Только чтение — ничего не мержилось, не черри-пикалось, не коммитилось.

- Репозиторий: `D:\Ai_Progs\Zluda`
- Наша работа: ветка `main` = `565b051`, а также `RDNA1_Doman` = `0916697` (тот же `565b051` + 1 коммит доков `docs/OUR_COMMITS_RDNA1_Doman.md`; эта ветка была создана и закоммичена параллельно во время анализа — на цифры ниже не влияет). На момент отчёта выchecked-out именно `RDNA1_Doman`
- «Апстрим»: `origin/main` = `50203b0` (было `1211bc2`)
- Merge-base: `1211bc2c4e93b46f7842929f2b9eba1519592777`
- Расхождение: **+61 наш / +48 апстрим**, 198 файлов у апстрима (diff `1211bc2...50203b0`: **+55 579 / −9 397**)
- Автор всех 48 коммитов — `artyom`, даты 2026-11-25 … 2026-11-29
- `origin/rdna1-gfx1010`: `0865b47` → `82a2fc0` (в этом отчёте не разбиралась)

---

## 0. Главные выводы (TL;DR)

1. **Текстовый конфликт ровно один** — `zluda_blas/src/lib.rs` (1 хунк в списке `rocblas_function_declarations!`). Проверено `git merge-tree --write-tree HEAD origin/main`.
2. **Но есть три «тихих» поломки, которые git конфликтом не считает** и которые валят сборку:
   - `zluda_blas/src/impl.rs` мержится автоматически («Auto-merging») и содержит **два определения `fn sgemv_v2`** → `E0428`;
   - в `zluda_blas/src/lib.rs` после разрешения конфликта остаются **дубли в макросе**: `cublasSgemv_v2` ×2 (строки 73 и 75) и `rocblas_get_stream` ×2 (169 и 183) → `E0124`;
   - апстрим добавил в `zluda_blas/src/lib.rs` строку `mod stubs;`, **а файла `zluda_blas/src/stubs.rs` не существует** (он лежит в `zluda_blaslt/src/stubs.rs`) → `E0583`. То есть **`origin/main` в таком виде не собирается**; это надо чинить в нашей ветке, а не «принимать theirs».
3. **Наши критичные файлы апстрим не трогал вообще**: `zluda/src/impl/module.rs` (A1/A2/A3 кэш), `ptx/lib/zluda_ptx_impl.cpp`/`.bc`/`_constrained.bc`, `llvm_zluda/src/compile.rs`, `ptx/src/pass/llvm/emit.rs`, `zluda_blas/src/gemv.rs`, `zluda_blas/hsaco/*`, `rebuild-shims.cmd`, `smoke/correctness.py`, наши 5 доков и все наши `bench/gemv_*|bf16_*`. Конфликта по ним не будет.
4. **cuSOLVER закрывается не тем путём, который мы планировали.** Корневая причина падений `torch.linalg` — не отсутствие cuSOLVER-шима, а незакрытые символы **cuBLAS**: `cublasStrsm_v2`/`cublasDtrsm_v2` и `cublasS/DgetrfBatched`/`getrsBatched`. После них `torch.linalg.solve/inv/lu/svd/det/batched_solve` работают на **вендорном** cuSOLVER. Крейт `zluda_solver` апстрим собрал, но **намеренно не включил** (ABI hipsolver не сошёлся).
5. **cuBLASLt от апстрима брать нечего**: реального `cublasLtMatmul` нет, `cublasLtGetVersion` не реализован; 63 «стаба» лежат в `zluda_blaslt/src/stubs.rs`, не компилируются (нет `mod`) и имеют сигнатуру `fn () -> i32` — то есть ABI-небезопасны. Плюс их же канонический тест **опровергает** нашу гипотезу про «мусор» в cuBLASLt.
6. **CUDA graphs — мы сделали ту же работу параллельно.** Апстрим независимо закрыл ровно те три entry point'а, что лежат у нас в незакоммиченном WIP (`cuStreamBeginCapture`, `cuStreamGetCaptureInfo`, `cuGraphInstantiate`). Это самый «горячий» участок мержа после `zluda_blas`.

---

## 1. Что нового в апстриме: 48 коммитов по темам

### T1. cuSOLVER / `torch.linalg` — 2 коммита

`a7875b8` cuSOLVER/LU path fixes, `50203b0` cuSOLVER support files

**Суть.** Диагноз: `torch.linalg` падал не из-за cuSOLVER, а из-за того, что `torch_cuda` импортирует `cublasStrsm_v2`/`cublasDtrsm_v2` и `cublasS/DgetrfBatched`/`getrsBatched`, которые в нашем cuBLAS-алиасе были unimplemented-стабами. Из-за этого вендорный cuSOLVER ловил ошибку внутри своего LU-пути и отдавал `CUSOLVER_STATUS_INTERNAL_ERROR`. Добавлены реальные `#[no_mangle]`-обёртки. Плюс новый крейт `zluda_solver` (cuSOLVER→hipSOLVER) — собран, но **не включён** в окружение.

**Файлы (+строки):**
| файл | изменение |
|---|---|
| `zluda_blas/src/impl.rs` | +500/−4: `strsm_raw`, `sgetrs_batched_raw`, `dgetrs_batched_raw`, `sgetrf_batched_raw`, `dgetrf_batched_raw`, `getrf_batched_impl_f32/f64`, `solver_stream`, конвертеры `cublas_side/fill/diag/op_to_rocblas`, `sgemv*` |
| `zluda_blas/src/lib.rs` | +214/−3: 6 новых `#[no_mangle]` экспортов (`cublasStrsm`, `cublasStrsm_v2`, `cublasDtrsm`, `cublasDtrsm_v2`, `cublasSgetrsBatched`, `cublasDgetrsBatched`, `cublasSgetrfBatched`, `cublasDgetrfBatched`) |
| `zluda_solver/{Cargo.toml,build.rs,src/lib.rs(590),src/stubs.rs(268)}` | новый крейт, `[lib] name = "cusolver64_11"`, `crate-type = ["rlib","cdylib"]` |
| `Cargo.toml`, `zluda_blas/Cargo.toml`, `Cargo.lock` | `+ "zluda_solver"` в workspace и в deps `zluda_blas` |
| `zluda_blaslt/src/stubs.rs` | +190 (см. T3) |
| `bench/{solver_direct_test.py,solver_torch_test.py,blas_params_probe.py}`, `bench/results/{linalg_summary.json,torch_cusolver_imports.txt,torch_cublas_imports.txt,missing_cublas_exports.txt,missing_cublaslt_exports.txt}` | новые харнессы/артефакты |
| `docs/{COMPAT_MATRIX.md,THIRD_PARTY_AUDIT_VERIFICATION.md}` | матрица `torch.linalg` + разбор |

**Ключевая связка:** `impl.rs` вызывает `cusolver64_11::cusolverDn*` в 18 местах → `zluda_blas` получает **жёсткую зависимость** от `zluda_solver`, а тот в рантайме грузит `hipsolver.dll`/`libhipsolver.so`. Нет hipsolver → `NOT_SUPPORTED` (аккуратный деграданс, но только в рантайме).

**Итоговая матрица из доков:** `matmul, solve(8/64/256), inv(8/64/256), lu, svd, det, batched_solve` — OK; **`eigvalsh` — FAIL** (вендорный `cusolverDnSsyevj` отдаёт INTERNAL_ERROR под ZLUDA, открытый вопрос).

### T2. cuBLAS level-2 / `cublasSgemv` — 1 коммит

`3f3cd05` cublasSgemv fix

**Суть.** `sgemv`/`sgemv_v2` вообще отсутствовали → любой `torch.mv`/`w @ vec` получал `NOT_SUPPORTED`. Добавлено отображение на `rocblas_sgemv`.

**Файлы:** `zluda_blas/src/impl.rs` +61 (`sgemv_v2`, `sgemv`), `zluda_blas/src/lib.rs` +5 (`cublasSgemv_v2` в implemented, `rocblas_sgemv` в rocblas-список), `docs/INFRA_FIXES.md`, `ROADMAP.md`.

Позже `a7875b8` дорастил это до `cublasSgemv`, `cublasSgemv_v2_64`, `rocblas_sgemv_64`, `rocblas_get_stream`, `rocblas_strsm`, `rocblas_dtrsm`.

> **Это прямое пересечение с нашим треком B2/GEMV** — см. §2.

### T3. cuBLASLt — 2 коммита

`779fdb1` cuBLASLt canonical test and teardown workaround, `3694f9f` canonical cuBLASLt note

**Суть.** Написан канонический тест `bench/cublaslt_canonical.py` (preference → `MatmulAlgoGetHeuristic` → `Matmul` с 32 MB workspace, на обоих DLL: ZLUDA-алиас и вендорный `torch/lib/cublasLt64_11.dll`). Результат: **6/6 `rc=0`, relerr 1.0e-4…2.3e-3** против fp64-эталона. Вывод апстрима: класс «cuBLASLt f16 SUCCESS + мусор (relerr 45.8)» на этом билде **не воспроизводится**, а ранние `INVALID_VALUE(7)` были следствием неполного вызова. Второй коммит — обход teardown-краша cuFFT/cuSPARSE через `sluda_ops/exit.py` (`hard_exit()` → `TerminateProcess`, env `ZLUDA_HARD_EXIT=1`).

**Файлы:** `bench/cublaslt_canonical.py` (160), `bench/results/cublaslt_canonical.json`, `bench/regression_gate.py` (+16/−3), `zluda_ops/exit.py` (56), `docs/THIRD_PARTY_AUDIT_VERIFICATION.md` (§8, §9), `ROADMAP.md`.

**Чего НЕ сделано:** реального `cublasLtMatmul` нет, `cublasLtGetVersion` не реализован. `zluda_blas/src/impl.rs` по-прежнему резолвит `cublasLtCreate`/`cublasLtDestroy` из вендорной DLL через `get_cublaslt_file_name`.

### T4. CUDA graphs и graph-replayed decode — 4 коммита

`4a879d8` CUDA graphs support, `26b7285` decode-gap analysis, `437fdd0` graph-replayed decode, `d98635e` GraphDecoder module

**Суть.** PyTorch ходит в runtime-API, runtime шимит старые (не-`_v2`) entry point'ы в драйвер. Трёх не хватало, и `torch.cuda.graph()` падал в `capture_begin` с «operation not supported». Добавлены: `cuStreamBeginCapture` (legacy, без mode), `cuStreamGetCaptureInfo` (legacy, 3 аргумента), `cuGraphInstantiate` (без flags). Проверено: `torch.cuda.CUDAGraph` на side stream → `capture ok`, `replay ok, max err 0.0`. Плюс `zluda_ops/graph_decode.py` (GraphDecoder) и замеры decode.

**Файлы:** `zluda/src/impl/graph.rs` (+12: `create`, `instantiate`), `zluda/src/impl/stream.rs` (+14/−2: `begin_capture`, `get_capture_info`), `zluda/src/lib.rs` (+6: три функции в `implemented` + `ZLUDA_DEBUG_UNIMPLEMENTED` в макросе `unimplemented`), `zluda_ops/{graph_decode.py,auto.py,__init__.py}`, `bench/graph_decode.py`, `docs/CUDA_GRAPHS_ZLUDA.md`.

> **Полное пересечение с нашим незакоммиченным WIP** — см. §5, риск R4.

### T5. JIT cold-start — 1 коммит

`afae232` JIT cold-start note

**Суть — только документация, кода ноль.** Зафиксировано: после пересборки `nvcuda.dll` ZLUDA инвалидирует JIT-кэш ядер, первый прогон `phase2_kernels.py` занял >600 с (холодная компиляция), повторные — нормальные; после прогрева 8192×4096 mul ×10 = 206 мс, `matmul_correctness.py` 19/19 PASS. Вывод: «при обновлении ZLUDA-библиотек ожидайте разовый долгий первый запуск, не трактуйте как деградацию».

**Файлы:** только `docs/THIRD_PARTY_AUDIT_VERIFICATION.md` (+10) и `local-patches/zluda-rdna1-gfx1010.patch` (+12/−2).

> Для нашего трека A это значит: апстрим **не трогал** ни `module.rs`, ни ключ кэша, ни инвалидацию. Наша работа A1/A2/A3 остаётся уникальной, а их заметка полезна как объяснение «первый прогон после мержа будет долгим».

### T6. cuDNN / MIOpen и выбор солвера — 4 коммита

`2b17ede` cuDNN fallbacks, `15bff33` solver audit, `ae378c9` conv solver selection, `e9e7fc8` int4 solver audit

**Суть.** Патч в `zluda_dnn`: `get_workspace_size` больше не возвращает `UnsupportedOp` для незнакомых алгоритмов свёртки (клиенты cuDNN перебирают все алгоритмы; старый код отдавал `BAD_PARAM` для algos 0..5 и ломал весь conv-путь) — теперь `SUCCESS` с размером 0. На питоне — `zluda_ops/cudnn_fallback.py` и переписанный выбор солвера в `conv.py`, аудит int4.

**Файлы:** `zluda_dnn/src/impl.rs` (+5/−2), `zluda_ops/{cudnn_fallback.py(91),conv.py(+124/−34),gemv.py,flash_attention.py,flash_decode.py,auto.py}`, `docs/{SOLVER_AUDIT.md(87+20),INFRA_FIXES.md}`, `bench/infra_probe.py`.

### T7. bf16 — 1 коммит

`5ca6d1e` bf16 emulation results

**Суть — только документация.** Результаты bf16-эмуляции в `docs/CROSS_BACKEND_COMPARISON.md` и `CUDA_GRAPHS_ZLUDA.md`, правки `ROADMAP.md`. **Ни строчки кода**: ни `bf16`-шимов, ни патчей rocBLAS. Для нашего трека bf16 (`bench/bf16_gemm.py`, `bf16_verify.py`) брать нечего, кроме цифр для сравнения.

### T8. Инференс-ядра на Python (`zluda_ops`) — 8 коммитов

`ee81cee` fused SwiGLU GEMV, `e63b8b0` Phase 2 start, `a3a09b4` fused QKV kernel, `cbe7eea` Phase 2 validation, `1d70863` Phase 2 completion, `3785c0b` Phase 2 finish, `d4a5a7e` experimental fused-attention wiring, `a833a9e` validated fused QKV attention

**Суть.** Основная масса работы: Triton-ядра поверх ZLUDA для декода — fused SwiGLU, fused QKV, GQA-decode, embedding-gather, sampling, int8-autotune, `attn_fused`. Всё это **Python-слой** (`zluda_ops/*.py`), не Rust.

**Файлы:** `zluda_ops/{fused.py,qkv_fused.py,gqa_decode.py,embedding.py,sampling.py,quant.py,model_patches.py,attn_fused.py,tuned_gemv_ext.py,graph_decode.py,__init__.py}`, `bench/{phase2_kernels.py,autotune_gemv.py,tune_int8.py,roofline.py(+116/−171),attn_fused_test.py,attn_fused_debug.py,attn_fused_gen.py}`, `docs/{PHASE2_KERNELS.md,KERNEL_GAPS.md}`.

### T9. Аудит ядер / Triton-HIP — 2 коммита

`0031b3f` kernel gaps audit, `fe37244` Triton/HIP kernel audit

**Файлы:** `docs/{KERNEL_GAPS.md(76),TRITON_HIP_AUDIT.md(106)}`, `tools/hip_proto/{build_gemv.cmd,gemv_fp16.cpp}`, `zluda_ops/{quant.py(+62/−1),fused.py}`.

> `tools/hip_proto/gemv_fp16.cpp` — прототип HIP-GEMV, концептуально близок к нашему `bench/gemv_kernel/gemv_hip.cpp`. Файлы разные, конфликта нет, но полезно сравнить.

### T10. Инфраструктура и харнессы — 4 коммита

`ebd400e` Phase-1 infrastructure fixes, `6c95d94` Phase 1 completion, `f38188b` agent test harnesses, `14adf56` agent test fleet results

**Суть.** Закрыты дыры в `zluda_fft` (`cufftXtMakePlanMany`, `cufftXtExec`) и `zluda_sparse` (новые API + `ZLUDA_DEBUG_UNIMPLEMENTED`), написаны шимы `integrations/bitsandbytes` (4 новых файла), переписаны `integrations/flash_attn`, `xformers.ops`; куча скриптов `tools/` и `bench/`.

**Файлы:** `zluda_fft/src/{impl.rs+84,lib.rs+42}`, `zluda_sparse/{Cargo.toml,impl.rs+96,lib.rs+53}`, `Cargo.lock`, `integrations/bitsandbytes/{__init__.py,functional.py,nn.py,optim/__init__.py}`, `integrations/flash_attn/__init__.py` (+38/−61), `integrations/xformers/ops/__init__.py`, `bench/{infra_probe.py(292),shim_smoke.py(81),train_suite.py(164),comfy_*.py}`, `tools/{run_infra_suite.ps1,gpu_lock_run.ps1}`, `docs/{INFRA_FIXES.md,AGENT_TEST_REPORT_2026-11-29.md}`.

### T11. Кросс-бэкенд / engine comparison — 5 коммитов

`cc132e8` cross-backend comparison, `fa1ade3` cross-backend rematrix runner, `7bb2363` rematrix hardening, `93d754c` engine comparison status, `7e22eef` 2026-11-27 engine comparison

**Файлы:** `ENGINE_COMPARISON.md`, `docs/{CROSS_BACKEND_COMPARISON.md,ENGINE_COMPARISON_REMATRIX.md}`, `bench/{attention_matrix.py,run_attention_matrix.py,maxctx_matrix.py,summarize_rematrix.py,apply_rematrix_to_engine_comparison.py}`, ~35 JSON в `bench/results/`, `tools/run_cross_backend_rematrix.ps1`.

### T12. Доки / roadmap / заметки — 5 коммитов

`93d57a1` ecosystem roadmap, `1c25452` torch.compile StaticCache note, `92da03d` compatibility matrix, `0075cbc` compile decode retry note, `aa06241` llama.cpp experiment log

**Файлы:** `docs/ROADMAP_ECOSYSTEM.md` (191), `docs/COMPAT_MATRIX.md` (97), `docs/LLAMACPP_VULKAN_VS_ZLUDA.md`, `ROADMAP.md`.

### T13. Аудит и верификация (включая правки кода) — 8 коммитов

`45c01aa` agent audit, `5505f8d` audit follow-up, `996731e` round-2 audit fixes, `8e443ba` P0/P1 close-out, `471d749` third-party audit verification, `c1ca6eb` third-party verification report, `6e74270` verification harnesses, `471af94` third-party audit fixes

**Суть.** Самая содержательная часть помимо T1: цепочка аудитов, которая **дописала код** в пяти крейтах. Именно `471af94` вносит реальные фиксы:
- `zluda_common`: любой `cublasMath_t` теперь маппится в ближайший rocBLAS-режим вместо `NOT_SUPPORTED` (фреймворки ставят `CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION` и падали);
- `zluda/src/impl/memory.rs`: `cuMemAllocAsync`/`cuMemFreeAsync`, `cuMemAllocManaged`, `cuMemHostRegister(_v2)`/`cuMemHostUnregister`, `cuMemsetD2D8(_v2|Async)`;
- `cuda_macros/src/cusparse.rs`: `cusparseScoo2csr`, `cusparseScsrmv`, `cusparseSdense2csr`;
- `zluda_sparse`: +167 строк API.

**Файлы:** `cuda_macros/src/cusparse.rs(+38)`, `zluda/src/{impl/memory.rs+76,impl/graph.rs+5,lib.rs+9}`, `zluda_blas/src/impl.rs(+3/−2)`, `zluda_common/src/lib.rs(+11/−4)`, `zluda_dnn/src/impl.rs(+5/−2)`, `zluda_sparse/src/{impl.rs+109,lib.rs+58}`, `bench/{regression_gate.py(127),hip_gemv_proto.py(116),matmul_correctness.py(93),thirdparty_claims.py(577)}`, `tools/{doctor.ps1,safe-run.ps1,pre_commit_cpu.ps1,install_pre_commit.ps1,gpu_watchdog.ps1,run_gpu_ci.ps1}`, `docs/{AGENT_AUDIT_REPORT.md(203),AGENT_AUDIT_REPORT_V2.md,THIRD_PARTY_AUDIT_VERIFICATION.md(88)}`.

### T14. Multirow GEMV и GPTQ-лоадер — 1 коммит

`5a10f88` multirow GEMV and GPTQ loader

**Файлы:** `zluda_ops/gemv.py` (+18/−5), `zluda_ops/quant_loader.py` (161), `bench/gemv_multirow.py` (71), `docs/KERNEL_GAPS.md`, `tools/pre_commit_cpu.ps1`.

### T15. HIP / ROCm-версии — 0 коммитов

Кода и версий **никто не менял**: `ext/rocblas-sys`, `ext/hip_runtime-sys` — пусто в диффе; `Cargo.lock` менялся только на `zluda_solver`. Есть лишь текстовое уточнение в `docs/THIRD_PARTY_AUDIT_VERIFICATION.md`: используется только `G:\zluda\hip` (ROCm 10 user space, PATH: `target/release;hip/bin`), установка `C:\Program Files\AMD\ROCm\6.4` на диске есть, но репозиторием и лаунчерами **не используется**.

**Сводка по темам:** T1 cuSOLVER 2, T2 GEMV 1, T3 cuBLASLt 2, T4 graphs 4, T5 JIT 1, T6 cuDNN/solver 4, T7 bf16 1, T8 Python-ядра 8, T9 kernel audit 2, T10 инфра 4, T11 сравнение 5, T12 доки 5, T13 аудит 8, T14 multirow GEMV 1, T15 HIP/ROCm 0 = **48**.

---

## 2. Пересечение с нашими изменениями

Наши 61 коммит трогают **79 файлов**; апстрим — 198. Пересечение — **2 файла**.
Классификация: (a) конфликт, (b) апстрим менял, мы нет — безопасно подтянуть, (c) только мы.

### (a) Конфликты — 2 файла

| файл | мы | апстрим | что будет |
|---|---|---|---|
| `zluda_blas/src/lib.rs` | +5 (mod `gemv`, `cublasSgemv_v2`, `rocblas_get_pointer_mode`, `rocblas_get_stream`, `rocblas_sgemv`) | +219/−3 | **ТЕКСТОВЫЙ конфликт** (1 хунк в `rocblas_function_declarations!`). После разрешения остаются **дубли** `cublasSgemv_v2` ×2 и `rocblas_get_stream` ×2 → E0124. Плюс `mod stubs;` без файла → E0583 |
| `zluda_blas/src/impl.rs` | +206 (`try_gemv_m1`, `sgemv_v2`, перехваты в `gemm_ex`/`gemm_batched_ex`/`gemm_strided_batched_ex`) | +562/−4 (`blas_debug`, `sgemv_v2`, `sgemv`, `sgemv_v2_64`, `strsm_raw`, `*getrf/getrs_batched_raw`, конвертеры) | Текст **мержится автоматически** («Auto-merging»), но в результате **два `fn sgemv_v2`** → E0428. Наши перехваты в `gemm_ex` и т.д. конфликта не дают (апстрим их не касается) |

Проверено: `git merge-tree --write-tree --name-only HEAD origin/main` → единственный `CONFLICT (content): zluda_blas/src/lib.rs`; в дереве `139ddae9` `impl.rs` содержит `fn sgemv_v2` дважды.

**Важно:** `sgemv_v2` у обеих сторон — почти идентичный тонкий форвард в `rocblas_sgemv` (наш даже с комментарием «Forwarding to rocBLAS gives a working level-2 path»). Дедуп тривиален: **оставить апстримовский**, наш удалить. `sgemv`, `sgemv_v2_64` — только у апстрима. Наши `try_gemv_m1` + перехваты в `gemm_ex`/`gemm_batched_ex`/`gemm_strided_batched_ex` — только у нас, их сохраняем.

### (b) Апстрим менял, мы — нет (196 файлов, безопасно подтянуть)

Ключевые для нас: `zluda_solver/*` (новый крейт), `zluda_blaslt/src/stubs.rs` (новый), `Cargo.toml`/`Cargo.lock`/`zluda_blas/Cargo.toml`, `zluda/src/impl/{memory.rs,graph.rs,stream.rs}`, `zluda/src/lib.rs`, `zluda_common/src/lib.rs`, `zluda_dnn/src/impl.rs`, `zluda_fft/*`, `zluda_sparse/*`, `cuda_macros/src/cusparse.rs`, все `zluda_ops/*` (20 файлов), `integrations/*` (7 файлов), 31 новый файл в `bench/` + `bench/roofline.py`, 15 новых доков, `tools/*` (9 файлов), `local-patches/zluda-rdna1-gfx1010.patch`.

Замечание: `zluda/src/impl/{graph.rs,stream.rs}` и `zluda/src/lib.rs` — «безопасно» только пока наш WIP не закоммичен; см. §5 R4.

### (c) Только мы (77 файлов, конфликта не будет)

`zluda/src/impl/module.rs` (A1/A2/A3), `ptx/lib/zluda_ptx_impl.cpp`, `ptx/lib/zluda_ptx_impl.bc`, `ptx/lib/zluda_ptx_impl_constrained.bc`, `rebuild-shims.cmd`, `llvm_zluda/src/compile.rs`, `ptx/src/{lib.rs,pass/mod.rs,pass/llvm/emit.rs,pass/replace_instructions_with_functions.rs}`, `zluda_blas/src/gemv.rs`, `zluda_blas/hsaco/*` (3 файла), `bench/{gemv_accept.py,gemv_regress.py,gemv_apis.py,gemv_fp16acc.py,gemv_sweep.py,bf16_gemm.py,bf16_verify.py,qwen_shapes.py,gemv_kernel/*}`, `tools/{build-gemv-hsaco.cmd,gemv_fallback_check.py,gemv_model_shapes.py}`, `smoke/correctness.py`, `docs/{CUDA_STACK_COMPAT.md,PLAN_TRACKS_G_C.md,PLAN_TRACKS_E_F.md,PLAN_GEMV_INTEGRATION.md,GEMV_ACCEPTANCE.md}`, `b1/*` (30 файлов), `EXPERIMENTS_RDNA1.md`, `tensile_overrides/*`, `build-fast.cmd`.

Проверено `git log --oneline HEAD..origin/main -- <file>` по каждому: **пусто** для всех перечисленных.

---

## 3. Ценность для наших треков

| приоритет | что взять | коммит(ы) | почему / привязка к трекам |
|---|---|---|---|
| **1** | Фиксы cuBLAS для `torch.linalg`: `cublasStrsm_v2`/`Dtrsm_v2` + `getrfBatched`/`getrsBatched` | `a7875b8` (часть) | **Закрывает cuSOLVER-пробел без cuSOLVER-шима.** Наша задача «`torch.linalg.solve/svd` падают» решается 8 экспортами в cuBLAS + `strsm_raw`/`*_batched_raw`. Цена: ~500 строк в `impl.rs` + 4 `#[no_mangle]`. Это в разы дешевле, чем писать и отлаживать cuSOLVER-шим |
| **2** | CUDA graphs: `cuStreamBeginCapture`, `cuStreamGetCaptureInfo`, `cuGraphInstantiate` | `4a879d8`, `437fdd0` | Уже сделано у нас **в незакоммиченном виде**. Мерж даёт «закоммиченную, протестированную апстримом» базу и снимает риск потерять WIP. Наш «CUDA graphs» трек перестаёт быть форком |
| **3** | Level-2 BLAS: `cublasSgemv`, `cublasSgemv_v2_64`, `rocblas_sgemv(_64)`, `rocblas_get_stream` | `3f3cd05`, `a7875b8` | Прямо наш трек B2/GEMV: убирает наш дубликат `sgemv_v2`, оставляя нашему `try_gemv_m1` только M=1 fast-path. Плюс `_64`-вариант, которого у нас нет |
| **4** | Мелкие, но «ядовитые» фиксы: math-mode без `NOT_SUPPORTED`, `cuMemHostRegister`/`alloc_managed`/`alloc_async`/`D2D8`, `get_workspace_size` для cuDNN | `471af94`, `2b17ede` | Это те места, где стек **абортится**, а не деградирует. Диффы крошечные (`+11/−4`, `+76`, `+5/−2`), риск почти нулевой, а выигрыш — целые пути (conv, host-регистрация, math-mode) |
| **5** | Верификационные харнессы: `matmul_correctness.py` (19/19), `cublaslt_canonical.py`, `thirdparty_claims.py`, `regression_gate.py` + `gate_baseline.json` | `6e74270`, `471d749`, `779fdb1`, `5505f8d` | У нас нет единого correctness-гейта. `regression_gate.py` с базой метрик — готовый «стоп-кран» после мержа; `cublaslt_canonical.py` **прямо проверяет нашу гипотезу про мусор** |

**Отдельно по нашим пунктам:**

- **cuSOLVER-пробел** — цель достигается косвенно (см. п.1). `zluda_solver` **не включать**: апстрим сам его выключил из-за несовпадения ABI hipsolver в ROCm 10 («bufferSize отдаёт неизвестный статус»). Если включать — только как эксперимент, установив `target/release/cusolver64_11.dll` в `torch/lib` (бэкап `cusolver64_11.dll.vendor-backup`). Остаётся `eigvalsh` (open).
- **cuBLASLt-мусор** — **апстрим нашу гипотезу не подтверждает** (6/6 rc=0, relerr ≤2.3e-3 на обоих DLL). Прежде чем чинить, надо перепроверить нашим сценарием; возможен артефакт старого ad-hoc теста. `cublasLtGetVersion = todo!()` апстрим **не закрыл** — риск abort'а остаётся, если вендорная DLL не резолвится.
- **JIT cold-start** — кода нет, только заметка. Наш A1 (ключ кэша) остаётся нашей уникальной работой; заметка полезна как объяснение «первый прогон после мержа — долгий, это норма».
- **bf16** — только цифры, кода нет.
- **GEMV** — см. п.3; наш `hsaco`/`gemv.rs` не тронуты.
- **CUDA graphs** — см. п.2.

---

## 4. План мержа (не выполнять без отдельного согласования)

### Выбор стратегии

Рассматривались три варианта:

- **(а) один `git merge origin/main` + ручное разрешение** — да;
- **(б) черри-пик по темам** (сначала только cuSOLVER/cuBLASLt) — **нет**;
- **(в) мерж в отдельную ветку с тестами** — да, как оболочка для (а).

**Аргументируем:** текстовый конфликт **один**, поэтому «страшный конфликтный мерж» из 61/48 — иллюзия: 79 наших файлов и 198 апстримных почти не пересекаются (2 общих). Черри-пик по темам был бы **дороже и рискованнее** мержа:
- `a7875b8` тащит за собой новый крейт `zluda_solver` + `Cargo.toml` + `Cargo.lock` + `zluda_blas/Cargo.toml` + 18 вызовов `cusolver64_11::` → черри-пик без мержа манифестов просто не соберётся;
- `471af94` зависит от `memory.rs`-функций и `cuda_macros`;
- `3f3cd05` всё равно конфликтует с нашим `sgemv_v2`, то есть «чистого» черри-пика не существует;
- история из 48 коммитов апстрима линейна и ссылается на общий `local-patches/*.patch`, который апстрим перегенерирует **в каждом** коммите — черри-пик даст 48 конфликтов в этом файле.

Итог: **(в) как оболочка + (а) как операция**, без черри-пиков.

### Шаги

**Шаг 0. Зафиксировать точку возврата (до всего).**
```
git branch backup/pre-merge-<HEAD>       # ветка-якорь на текущий HEAD (RDNA1_Doman/0916697)
git tag    pre-merge-<HEAD>              # тег, чтобы ветку нельзя было «потерять»
```
Обе команды только создают ссылки, рабочее дерево не трогают. Якорь нужен на **ту** ветку, в которой лежит наша работа (`RDNA1_Doman`, если мерж делаем в ней; `main` — если в `main`).

**Шаг 1. Разобраться с незакоммиченным WIP (блокер!).**
Сейчас грязные: `zluda/src/impl/driver.rs`, `zluda/src/impl/graph.rs`, `zluda/src/impl/stream.rs`, `zluda/src/lib.rs` (+115/−4), и 6 untracked (`b1/donor_mac.csv`, `b1/donor_scan.txt`, `b1/transfer_diff.csv`, `bench/q4k_kernel/`, `smoke/graph_repro.py`, `tensile_overrides/smoke_hpa1024.csv`).
Апстрим трогает **три из этих четырёх** файлов (все, кроме `driver.rs`) → `git merge` **откажется** с «Your local changes to the following files would be overwritten by merge».
→ Закоммитить WIP одним коммитом в нашей ветке (или спрятать в отдельную ветку), untracked — либо в коммит, либо в `.gitignore`/`git stash` — **осознанно**, не «на автомате».

**Шаг 2. Ветка мержа.**
```
git switch -c merge/upstream-50203b0     # от ветки с нашей работой (RDNA1_Doman)
git merge --no-commit --no-ff origin/main
```
`--no-commit` обязателен: даёт возможность починить «тихие» поломки до создания мерж-коммита.

**Шаг 3. Ручное разрешение — 4 точки (в этом порядке).**

3.1. `zluda_blas/src/lib.rs` — **единственный текстовый конфликт**. Хунк такой:
```
            rocblas_sgemv,
<<<<<<< HEAD
=======
            rocblas_sgemv_64,
            rocblas_get_stream,
            rocblas_strsm,
            rocblas_dtrsm,
>>>>>>> origin/main
```
Разрешение: **взять theirs (все 4 строки)**. `rocblas_sgemv` уже смержен (1 шт.).

3.2. `zluda_blas/src/lib.rs` — **убрать дубли в макросе** (git их не покажет):
- `cublasSgemv_v2` — удалить нашу строку (оставить апстримовскую, рядом с `cublasSgemv`/`cublasSgemv_v2_64`);
- `rocblas_get_stream` — удалить нашу строку (апстримовская уже в списке).
**Не удалить `rocblas_get_pointer_mode`** — апстрим его не добавлял, а наш `try_gemv_m1` на нём держится; после мержа он в единственном экземпляре, так и оставить.

3.3. `zluda_blas/src/lib.rs` — `mod stubs;` в первой строке. Файла `zluda_blas/src/stubs.rs` нет → **удалить строку** (это ошибка апстрима; cuBLASLt-стабы к `zluda_blas` отношения не имеют). Альтернатива, если стабы зачем-то нужны: перенести `zluda_blaslt/src/stubs.rs` → `zluda_blas/src/stubs.rs`. Рекомендую первое.
Сохранить при этом `mod gemv;` (наш) — он в мерже уцелел.

3.4. `zluda_blas/src/impl.rs` — удалить **один из двух `fn sgemv_v2`** (оставить апстримовский, он с `blas_debug`). Сохранить целиком наши: `try_gemv_m1` и три перехвата (`gemm_ex`, `gemm_batched_ex`, `gemm_strided_batched_ex`).

**Шаг 4. Проверить сборку.**
```
cargo check -p zluda_blas -p zluda -p zluda_blaslt -p zluda_solver
cargo test  -p zluda_blas
.\build-fast.cmd
```
Ожидаемые ошибки, если что-то упущено: `E0583` (mod stubs), `E0428` (`sgemv_v2` ×2), `E0124` (дубль поля в макросе), `E0433`/`E0425` (`rocblas_get_pointer_mode`).

**Шаг 5. Разрешить graph-пересечение (см. R4) — если Шаг 1 закоммитил WIP.**
`zluda/src/lib.rs`, `zluda/src/impl/graph.rs`, `zluda/src/impl/stream.rs`: взять апстримовскую версию как базу, поверх вернуть **только наши излишки**, которых у апстрима нет:
- `graph.rs`: `exec_get_flags`, `instantiate_v2`, `upload`;
- `stream.rs`: ничего (наш `get_capture_info` идентичен их);
- `graph.rs::create`: у апстрима `&mut hipGraph_t`, у нас `*mut hipGraph_t` → **выбрать одну**; апстримовская сигнатура + наш вызов в `lib.rs` должны совпасть по типу (`cuGraphCreate` в CUDA-типах даёт `*mut`, так что, скорее всего, придётся оставить нашу — проверить по `cuda_types`);
- `driver.rs`: наш `errlog`-лог `cuGetProcAddress` — у апстрима нет, оставить (файл не конфликтует);
- `zluda/src/lib.rs`: наш `errlog()` (строка 22) — оставить, апстрим его не имеет и не конфликтует.

**Шаг 6. Прогнать наши тесты (обязательный минимум, по возрастанию цены).**
```
python smoke/correctness.py                 # базовая корректность + наш фикс 2D-сетки
python bench/matmul_bench.py                # matmul-регресс
python bench/bf16_gemm.py                   # bf16-путь
python bench/gemv_regress.py                # GEMV-регресс (наш трек B2)
python bench/gemv_accept.py --all           # приёмка GEMV: event 260-327 GB/s, gate 4/4
```
Ожидание: **первый прогон после мержа будет долгим** — JIT-кэш инвалидируется (см. T5, `afae232`); это не деградация. GEMV-приёмку сравнивать с зафиксированными 260–327 GB/s; просадка ниже ~260 GB/s — сигнал, что перехват `try_gemv_m1` отвалился (проверить `ZLUDA_GEMV_TRACE`).

**Шаг 7. Дополнительно (дёшево, высокая отдача):**
```
python bench/matmul_correctness.py         # новый апстримный: ожидаем 19/19
python bench/cublaslt_canonical.py         # проверить нашу гипотезу про "мусор"
python bench/regression_gate.py             # сравнение с gate_baseline.json
```

**Шаг 8. Завершить мерж и зафиксировать.**
```
git commit                                  # мерж-коммит в ветке merge/upstream-50203b0
git switch RDNA1_Doman && git merge --ff-only merge/upstream-50203b0
```
Целевая ветка (`RDNA1_Doman` или `main`) не меняется до Шага 8 — это и есть основной механизм безопасности.

### Откат

- **До Шага 8**: целевая ветка вообще не тронута. Достаточно `git switch RDNA1_Doman` (ветку `merge/upstream-50203b0` можно удалить: `git branch -D merge/upstream-50203b0`).
- **После Шага 8**: `git reset --hard pre-merge-<HEAD>` (тег/ветка из Шага 0). Поскольку мы не пушим, откат полный и без следов.
- **Точечно**: `git checkout pre-merge-<HEAD> -- zluda_blas/src/lib.rs zluda_blas/src/impl.rs` — вернуть только BLAS-файлы, оставив остальной мерж.
- Риск «потерять WIP» снимается тем, что WIP закоммичен **до** создания ветки (Шаг 1), т.е. он в `backup/pre-merge-<HEAD>`.

---

## 5. Риски

### R1. (критично) «Тихий» дубль `sgemv_v2` в `zluda_blas/src/impl.rs`
Git пишет `Auto-merging zluda_blas/src/impl.rs` **без конфликта**, а в результате — два `pub(crate) fn sgemv_v2`. Сборка падает с `E0428`, причём сообщение укажет на файл, в котором «конфликта не было». Проверено фактически на дереве `139ddae9`: `fn sgemv_v2` встречается дважды.
**Митигация:** §4 шаг 3.4; после мержа `grep -c "fn sgemv_v2" zluda_blas/src/impl.rs` должен дать `1`.

### R2. (критично) Дубли в макросе `zluda_blas/src/lib.rs`
`cublasSgemv_v2` ×2 (73, 75) и `rocblas_get_stream` ×2 (169, 183) → дубли полей в генерируемой структуре, `E0124`. Тоже без конфликта.
**Митигация:** §4 шаг 3.2; проверка `Select-String -Pattern "^\s+cublasSgemv_v2,|^\s+rocblas_get_stream,"` → по 1 совпадению.

### R3. (критично) Апстрим `mod stubs;` без файла → `origin/main` не собирается
`zluda_blas/src/lib.rs` получает `mod stubs;`, а `zluda_blas/src/stubs.rs` не существует (файл создан в `zluda_blaslt/`, где `mod stubs;` так и не появился → 63 стаба — мёртвый код). `E0583`.
**Следствие:** «принять theirs и собрать» не получится; сборка на Шаге 4 **обязательна** — иначе поломка уедет в `main`.
**Митигация:** §4 шаг 3.3 — удалить `mod stubs;`. **Стабы cuBLASLt не тащить**: сигнатуры `fn () -> i32` (ноль аргументов) — это UB при реальном вызове; имена вида `cublasLt_for_cublas_BSS`, `cublasLtSSSMatmulAlgoInit` не являются настоящими символами CUDA (похоже на неверный разбор symbol-dump'а).

### R4. (высоко) Наш GEMV-перехват в `zluda_blas/src/lib.rs` и `impl.rs`
Это ровно те два файла, где конфликт. Наш перехват живёт в трёх функциях `impl.rs` (`gemm_ex`, `gemm_batched_ex`, `gemm_strided_batched_ex`) — апстрим их **не трогает** (его правки в `impl.rs` — `strsm/dtrsm`-map_err в других функциях + большой блок в конце файла), поэтому перехват уцелеет. Но `try_gemv_m1` зависит от четырёх символов в lib.rs-списках: `rocblas_get_stream`, `rocblas_get_pointer_mode`, `rocblas_sgemv` (для фолбэка) и `mod gemv;`. **Потеря `rocblas_get_pointer_mode` при разрешении конфликта = `E0433`**; потеря `mod gemv;` = `gemv::*` не резолвится.
**Митигация:** чек-лист §4 шаг 3.2; после мержа `grep -c rocblas_get_pointer_mode zluda_blas/src/lib.rs` == 1, `grep -c "^mod gemv;"` == 1.

### R5. (высоко) API/ABI, на которые опирается наше GEMV-ядро — **не поменялись**
Проверено: `ext/rocblas-sys` и `ext/hip_runtime-sys` в диффе **отсутствуют** — внешний ABI rocBLAS/HIP не тронут. `zluda_blas/src/gemv.rs` и `zluda_blas/hsaco/{gemv_m1.hip, gemv_m1_gfx1010.hsaco}` апстрим **не менял** (`git log HEAD..origin/main -- zluda_blas/hsaco zluda_blas/src/gemv.rs` пусто). Значит, наш hsaco остаётся валидным, а `gemv::dtype_from_rocblas`/`launch` — совместимыми.
**Единственный нюанс:** vtable rocBLAS генерируется макросом из списка, апстрим добавляет `rocblas_sgemv`, `rocblas_sgemv_64`, `rocblas_strsm`, `rocblas_dtrsm`, `rocblas_get_stream`. Это **Rust-структура**, а не бинарный ABI, поэтому «сдвига полей» для нашего кода нет — но `rocblas_get_stream` теперь объявлен обеими сторонами (R2), а порядок полей меняется → пересобрать всё, что линкуется с `zluda_blas`.
**`rocblas_get_pointer_mode`:** апстрим его **не** добавлял (только `get_stream`). Его поведение в рантайме — из `ext/rocblas-sys`, не тронуто. Наш код корректно откатывается в rocBLAS, если режим не host.

### R6. (высоко) Незакоммиченный WIP блокирует мерж и дублирует работу апстрима
`zluda/src/impl/{graph.rs,stream.rs}` и `zluda/src/lib.rs` грязные, и апстрим трогает **все три**. `git merge` откажется. Хуже: наш WIP и коммит `4a879d8` независимо реализуют **одни и те же** `begin_capture`, `get_capture_info`, `instantiate` — после коммита WIP это даст текстовые конфликты в трёх файлах **плюс** дубли `fn create`/`fn instantiate` (`E0428`) и дубли записей `cuGraphCreate`/`cuGraphInstantiate`/`cuStreamBeginCapture`/`cuStreamGetCaptureInfo` в `cuda_function_declarations!` (`E0124`).
Дополнительно: сигнатуры `create` расходятся (`&mut hipGraph_t` у апстрима против `*mut hipGraph_t` у нас) — это не «принять одну сторону», а выбор с проверкой по `cuda_types`.
**Митигация:** §4 шаги 1 и 5; наш WIP считать «черновиком», а базой — апстримовский вариант, поверх вернуть только `exec_get_flags`, `instantiate_v2`, `upload`, `errlog`-лог.

### R7. (средне) `zluda_blas` → `zluda_solver`: новая жёсткая зависимость
`impl.rs` вызывает `cusolver64_11::cusolverDn*` в 18 местах → без крейта `zluda_solver` файл не компилируется. Значит, «взять только фикс `strsm_v2`» отдельно от `zluda_solver` **не выйдет** — это один пакет. Крейт `edition = "2024"`, `build.rs` с `embed-resource`, `zluda_windows` — всё это должно собраться в нашем окружении. В рантайме без `hipsolver.dll` пути `getrfBatched`/`getrsBatched` вернут `NOT_SUPPORTED` — то есть **`torch.linalg.batched_solve` у нас может остаться сломанным**, если hipsolver не найдётся, тогда как на машине апстрима (`G:\zluda\hip`) он есть. Проверить наличие `hipsolver.dll` в нашем ROCm 10 user space.

### R8. (средне) `zluda_solver` как cdylib `cusolver64_11.dll` — новый артефакт сборки
Появится `target/release/cusolver64_11.dll`. Наш `build-fast.cmd` его не копирует (файл мы не меняли). Пока шим не включён — безвредно; при включении нужен явный шаг установки в `torch/lib` с бэкапом вендорной DLL.

### R9. (средне) cuBLASLt: наши предпосылки могут быть неверны, а `GetVersion` так и не закрыт
Апстрим каноническим тестом **не воспроизвёл** «f16 SUCCESS + мусор» (6/6 rc=0, relerr 1.0e-4…2.3e-3 на обоих DLL) и объясняет ранние `INVALID_VALUE(7)` неполным вызовом. Наш вывод «`cublasLtMatmul` молча считает мусор» может быть артефактом нашего ad-hoc теста. `cublasLtGetVersion` апстрим **не реализовал** (в 63 стабах его нет; резолв идёт из вендорной `cublasLt64_*.dll`), поэтому abort при отсутствии вендорной DLL остаётся.
**Митигация:** до любых правок cuBLASLt прогнать `bench/cublaslt_canonical.py` своим сценарием; трек G перепланировать по факту.

### R10. (низко) `bench/` — конфликтов нет, но скрипты апстрима не запустятся у нас
Апстрим **не менял** ни один наш скрипт (`gemv_accept/gemv_regress/bf16_gemm/bf16_verify/gemv_apis/qwen_shapes/gemv_sweep/gemv_fp16acc` — история пуста), а `bench/roofline.py` мы не трогали, так что и он подтянется чисто. Риск другой: в апстримных скриптах **зашиты пути `G:\zluda\...`** (минимум `bench/blas_params_probe.py`, `bench/solver_direct_test.py`, `bench/solver_torch_test.py`) — на `D:\Ai_Progs\Zluda` они не заработают без правки. Плюс 21 новый top-level элемент в `bench/` (у нас 50 → у них 71) и ~35 JSON-артефактов в `bench/results/` — это мусор в диффе, но не конфликт.

### R11. (низко) `docs/` и `smoke/`
Пересечений нет: апстрим добавил 15 доков и правил только `docs/LLAMACPP_VULKAN_VS_ZLUDA.md` + `docs/RDNA1_BUILD_AND_USAGE.md` — наших 5 доков (`CUDA_STACK_COMPAT`, `PLAN_TRACKS_G_C`, `PLAN_TRACKS_E_F`, `PLAN_GEMV_INTEGRATION`, `GEMV_ACCEPTANCE`) он не касался. `smoke/` не тронут вообще → наш фикс 2D-сетки в `smoke/correctness.py` в безопасности.

### R12. (низко) `local-patches/zluda-rdna1-gfx1010.patch`
Апстрим перегенерирует этот файл **в каждом** из 48 коммитов (суммарно +42k строк). Мы его не меняли → подтянется как theirs без конфликта. Но помнить: это сгенерированный артефакт, а не источник истины; если мы когда-нибудь будем его перегенерировать — получим семантический конфликт на весь файл.

### R13. (низко) `zluda_ops` — Python-слой, которого мы не используем
Апстрим сильно развил `zluda_ops` (20 файлов), включая `auto.py`, который навешивает патчи при импорте, `model_patches.py`, `cudnn_fallback.py`, `exit.py` (`hard_exit`/atexit). Сейчас наш Rust-трек `zluda_ops` не импортирует, поэтому влияния нет. Но если какой-то наш скрипт его импортирует — поведение изменится неявно (в т.ч. `ZLUDA_HARD_EXIT` и принудительный `TerminateProcess` на выходе).

### R14. (низко) `eigvalsh` остаётся сломанным
Даже после всех фиксов `torch.linalg.eigvalsh` = FAIL (вендорный `cusolverDnSsyevj` → INTERNAL_ERROR под ZLUDA). Не считать мерж закрытием темы `torch.linalg`.

---

## 6. Приложение: чем подтверждено

```
git rev-list --count HEAD..origin/main                 -> 48
git rev-list --count origin/main..HEAD                 -> 61
git merge-base HEAD origin/main                        -> 1211bc2c4e93b46f7842929f2b9eba1519592777
git diff --shortstat HEAD...origin/main                -> 198 files, +55579 / -9397
git diff --name-only 1211bc2..HEAD | measure           -> 79 файлов (наши)
git diff --name-only 1211bc2..origin/main | measure    -> 198 файлов (апстрим)
пересечение (both)                                     -> 2: zluda_blas/src/{impl.rs,lib.rs}
git merge-tree --write-tree --name-only HEAD origin/main
                                                       -> CONFLICT: zluda_blas/src/lib.rs (единственный)
git cat-file -p 139ddae9:zluda_blas/src/impl.rs | grep "fn sgemv_v2"  -> 2 вхождения
git cat-file -p 139ddae9:zluda_blas/src/lib.rs  | grep -c cublasSgemv_v2   -> 2 (73, 75)
git cat-file -p 139ddae9:zluda_blas/src/lib.rs  | grep -c rocblas_get_stream -> 2 (169, 183)
git cat-file -p 139ddae9:zluda_blas/src/lib.rs  -> "mod stubs;" есть
git ls-tree -r 139ddae9 -- zluda_blas/src      -> stubs.rs ОТСУТСТВУЕТ  (E0583)
git log HEAD..origin/main -- zluda/src/impl/module.rs ptx/lib llvm_zluda \
    ptx/src/pass/llvm/emit.rs zluda_blas/hsaco zluda_blas/src/gemv.rs  -> пусто
git diff HEAD...origin/main -- ext/            -> пусто (ABI rocBLAS/HIP не тронут)
```

Замечание о методике: `git merge-tree --write-tree` — read-only по отношению к рабочему дереву и индексу, но создаёт объекты в `.git/objects` (дерево `139ddae9`). Ни `HEAD`, ни `main`, ни рабочее дерево не изменялись; никаких merge/commit/checkout/reset/stash не выполнялось.
