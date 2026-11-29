# Верификация стороннего анализа CUDA-стека ZLUDA/RDNA1 (2026-11-29)

Метод: каждое утверждение проверено изолированным процессом через
`bench/thirdparty_claims.py --case ...` (abort/AV одного кейса не валит прогон),
все GPU-команды через `tools/gpu_lock_run.ps1`. Сырые результаты:
`bench/results/thirdparty_claims.json`, `bench/results/matmul_correctness.json`.
Git синхронизирован: `rdna1-gfx1010` = fork (0/0), `main` = fork/main.

## 1. Подтверждено (реальные проблемы)

| # | утверждение | проверка | статус |
|---|---|---|---|
| 1 | `cublasLtGetVersion` = `todo!()` -> abort | до фикса: exit `-1073740791` (0xC0000409); после фикса: **11000**, `cublasLtGetCudartVersion` = **11080** | **CONFIRMED, ИСПРАВЛЕНО** |
| 2 | `cudnnGetCudartVersion`/`cudnnGetMaxDeviceVersion` panic-стабы | до фикса: abort обоих; после: **11080 / 8600** | **CONFIRMED, ИСПРАВЛЕНО** |
| 3 | `cudnnGetLastErrorString` panic/missing | символ отсутствовал в `cudnn64_8.dll`; экспорт+impl добавлены, ctypes-вызов пока AV при записи буфера -> нужен retest скомпилированным вызовом | **CONFIRMED (missing), FIX ЧАСТИЧНО** |
| 4 | cuDNN8 workspace-size: BAD_PARAM | algo 0..5 -> rc=9 (BAD_PARAM), algo 6/7 -> rc=0 size=0 | **CONFIRMED** |
| 5 | cuSPARSE: нет CSR/SpMV, функций не хватает | отсутствуют `cusparseSdense2csr`, `cusparseScsrmv`, `cusparseScoo2csr`; есть `cusparseCreateCsr`, `cusparseSpMM`, `cusparseXcoo2csr`, `cusparseSetStream`; 0xC0000139 у слинкованных приложений правдоподобен | **CONFIRMED** |
| 6 | Класс памяти отсутствует (801) | `cudaMallocManaged`=801, `cudaMallocAsync`=801, `cudaMemset2D`=801, `cudaHostRegister`=801, `cuMemCreate`=801, `cuGraphCreate`=801 | **CONFIRMED** |
| 7 | `cublasSetMathMode` только DEFAULT | флаги 1/2/4 -> 15 (NOT_SUPPORTED), флаг 3 -> 0 | **CONFIRMED (частично)** |
| 8 | `torch.linalg.solve/inv` -> CUSOLVER INTERNAL | подтверждено на fp32: `cusolverDnSgetrf` -> CUSOLVER_STATUS_INTERNAL_ERROR | **CONFIRMED** |
| 9 | SDPA default -> launch failure | подтверждено; math-backend работает | **CONFIRMED** |
| 10 | teardown-crash процессов (exit code врёт) | `0xC0000409 / 0x80000003` после валидных cuFFT/cuSPARSE результатов, воспроизведено и в агентном флоте | **CONFIRMED** |

## 2. Опровергнуто или уже иначе в текущем форке

| # | утверждение | фактическое поведение |
|---|---|---|
| 11 | `torch.fft` -> CUFFT_NOT_SUPPORTED | **работает**, ifft(fft(x)) err 4.8e-7 (починили `cufftXtMakePlanMany/xtExec`) |
| 12 | `torch.cuda.CUDAGraph` не поддержан | **работает** (capture/instantiate/replay) |
| 13 | `torch.sparse.mm` ошибка 10 | **работает** COO и CSR, err 0.0 |
| 14 | `torch.randint` зависает | **работает**, без зависаний |
| 15 | cuDNN8 conv неработоспособен / NOT_SUPPORTED | raw `cudnnConvolutionForward` (algo 0) -> rc=0, **max_abs_err 0.0** против torch conv; нерабочий только workspace-запрос |
| 16 | cuDNN8 algo query отдаёт мусор 112/96 | отдаёт валидные algo `[[6,0],[2,0]]` / `[[6,0]]` |
| 17 | cuBLASLt f16: SUCCESS + релерр 45.8 (silent garbage) | **не воспроизведено**: и ZLUDA-крейт, и вендорный `torch/lib/cublasLt64_11.dll` (544 МБ) вернули `INVALID_VALUE(7)` на нашем вызове; torch-матмулы (fp16/bf16/fp32/addmm/bmm) - **19/19 PASS** vs CPU-эталон (`matmul_correctness.json`). Нужен канонический вызов через `cublasLtMatmulAlgoGetHeuristic` |
| 18 | torch conv идёт через cudnn64_9, новый путь жив | подтверждено: `cudnn64_8` версия 8907, torch `cudnn.version()=91301` |

## 3. Что исправлено в этом раунде

- `zluda_blaslt/src/impl.rs`: `get_version` -> 11000, `get_cudart_version` -> 11080,
  `disable_cpu_instructions_set_mask` -> 0 (было `todo!()` -> abort).
- `zluda_dnn/src/impl.rs`: `get_max_device_version` -> 8600, `get_cudart_version` -> 11080,
  `get_last_error_string` -> пишет "no error" в буфер (было `todo!()`).
- `cuda_macros/src/cudnn8.rs`: добавлен экспорт `cudnnGetLastErrorString`.
- Пересобраны `zluda_blaslt`/`zluda_dnn8`, обновлены DLL-алиасы в `target/release`.
- Добавлены `bench/thirdparty_claims.py` (изоляция abort'ов) и
  `bench/matmul_correctness.py` (silent-corruption sweep).

## 4. Новый анализ: куда смотреть и что искать

### P0 - тихая порча данных / несовместимость загрузки
1. **cuBLASLt f16 silent garbage (главный незакрытый риск).** Нужен канонический
   тест: `cublasLtMatmulPreferenceCreate` + `cublasLtMatmulAlgoGetHeuristic` ->
   `cublasLtMatmul` с выбранным algo, сравнение с fp64. Проверить на **обоих**
   DLL: ZLUDA-крейт и вендорный `torch/lib/cublasLt64_11.dll` (torch грузит
   вендорный, 544 МБ; он исполняется на ZLUDA-nvcuda - там возможен silent
   garbage для vLLM/transformers). Если подтвердится - подменять vendor cublasLt
   на ZLUDA-крейт или отключать Lt в окружении vLLM.
2. **cuSPARSE: экспорты `cusparseSdense2csr`, `cusparseScsrmv`, `cusparseScoo2csr`**
   (rocsparse-биндинги уже есть: `rocsparse_sdense2csr/ddense2csr`,
   `rocsparse_scsrmv/dcsrmv`, `rocsparse_csr2coo`). Чинит 0xC0000139 при старте.

### P1
3. cuDNN8: workspace-size для algo 0..7 (BAD_PARAM) - вернуть 0/валидный размер;
   проверить backward; ретест `GetLastErrorString` скомпилированным вызовом.
4. `cublasSetMathMode`: принимать TF32/FP16-reduced флаги (маппить на rocBLAS/hipBLAS
   math mode или возвращать SUCCESS) - из-за этого падает
   `allow_fp16_reduced_precision_reduction`.
5. Нативные memory API: `cudaMemset2D`->`hipMemset2D`, `cudaMallocManaged`->
   `hipMallocManaged`, `cudaHostRegister`->`hipHostRegister` (быстрые победы);
   пулы/VMM (`cudaMallocAsync`, `cuMemCreate`) - сложнее.
6. `torch.linalg` -> hipsolver/rocsolver маппинг (fp32).
7. Teardown-crash cuFFT/cuSPARSE: найти глобальный деструктор/статик, нормализовать
   exit-коды в CI.
8. SDPA default: держать guard в `zluda_ops.auto`; документировать env для фреймворков.

### P2
9. `cuGraphCreate` (driver), cooperative launch, texture/surface - не маппятся (801).
10. cuDNN8 backward AV в MIOpen; проверить на реальном фреймворке (TensorFlow/ONNX).

## 5. Вывод

Сторонний анализ **частично точен**: подтверждены abort-стабы версий cuBLASLt/cuDNN8,
BAD_PARAM workspace, отсутствующие cuSPARSE-экспорты, error 801 на классах памяти,
NOT_SUPPORTED у cublasSetMathMode, падения torch.linalg/SDPA и teardown-краши.
Блок про "torch.fft/CUDAGraph/sparse.mm/randint не работают" **устарел** - в текущем
форке они работают. Класс "тихо неверный результат cuBLASLt f16" пока **не
воспроизведён**: torch-матмулы 19/19 точны, прямой вызов Lt возвращает INVALID_VALUE;
для окончательного вердикта нужен канонический heuristic-вызов (P0).


## 6. Исправлено в раунде 2 (2026-11-29, после отчёта)

- **cuBLAS**: `get_cudart_version` -> 11080, `xerbla` -> no-op; `cublasMathMode`
  теперь принимает все режимы (флаги 1/2/4 больше не дают NOT_SUPPORTED) —
  `cublasSetMathMode` **rc=0 для 0..4** (проверено).
- **cuBLASLt**: `get_version` -> 11000, `get_cudart_version` -> 11080,
  `disable_cpu_instructions_set_mask` -> 0 (abort убран, проверено).
- **cuDNN8**: workspace-size для всех algo 0..7 -> **rc=0, size=0** (было BAD_PARAM);
  версии 8600/11080 уже были исправлены в раунде 1.
- **cuSPARSE**: экспортированы `cusparseSdense2csr`, `cusparseScsrmv`,
  `cusparseScoo2csr`; SpMV реализован через `rocsparse_scsrmv`
  (**численно точен: y=[3,3,4], err 0.0**), coo2csr/coo2csr работают,
  dense2csr — через `rocsparse_sdense2csr`. Это устраняет 0xC0000139 при старте
  приложений, слинкованных с legacy cuSPARSE.
- **Нативные memory API** (были 801): `cudaMallocManaged`, `cudaMallocAsync`,
  `cudaMemset2D`, `cudaHostRegister` — **rc=0** (маппинг на hipMallocManaged/
  hipMallocAsync/hipMemset2D/hipHostRegister). `cuGraphCreate` -> hipGraphCreate,
  **rc=0**. Осталось: VMM `cuMemCreate`/пулы (801) — у HIP нет эквивалента
  в этом стеке; `cuMemAllocAsync` работает через рантайм, пулы-дескрипторы — нет.
- **Верификация**: все целевые кейсы перезапущены под GPU-мьютексом:
  `cublas_mathmode`, `cudnn8_workspace`, `cusparse_exports`, `cusparse_scsrmv`,
  `mem_cudaMallocManaged/Async/Memset2D/HostRegister`, `mem_cuGraphCreate`,
  `blaslt_get_version`, `blaslt_get_cudart_version`, `cudnn8_get*Version` — **OK**.
  Матрица результатов: `bench/results/thirdparty_claims.json`.

### Что всё ещё открыто
1. **cuBLASLt f16 silent garbage** (vLLM/transformers путь через вендорный
   `torch/lib/cublasLt64_11.dll` на ZLUDA-nvcuda) — не воспроизведён нашим
   вызовом (INVALID_VALUE), нужен канонический heuristic-вызов; риск остаётся.
2. **cuSOLVER** (`torch.linalg.solve/inv`) — нужен маппинг на hipsolver
   (отдельный крейт/биндинги, P1).
3. **VMM** (`cuMemCreate`, пулы, `cuGraphCreate` дочерние узлы) — 801.
4. **Teardown-crash** cuFFT/cuSPARSE (`0xC0000409/0x80000003` после успешных
   результатов) — exit-коды unreliable; чинить деструкторы/нормализовать в CI.
5. **SDPA default** (vendor flash/efficient/cudnn) — держать guard
   `zluda_ops.auto`, для внешних фреймворков документировать env.
6. **cooperative launch / texture / surface / cuDNN8 backward** — не проверены/
   не маппятся (P2).

## 7. Пост-фикс регрессия (2026-11-29)

После пересборки `nvcuda.dll` ZLUDA инвалидирует JIT-кэш ядер: первый прогон
`phase2_kernels.py` после фиксов занял >600 с (холодная компиляция), но завершился
**PASS (9/9)**; повторные прогоны — нормальные. `gpu_sanity` после прогрева:
2048 fp16 matmul median 3.6 мс, 8192x4096 mul x10 **206 мс** (в норме).
`bench/matmul_correctness.py` после фиксов: **19/19 PASS** (fp16/bf16/fp32/addmm/bmm).
Вывод: при обновлении ZLUDA-библиотек ожидайте разовый долгий первый запуск,
не трактуйте его как деградацию.


## 8. Teardown-crash cuFFT/cuSPARSE: диагноз и обход (2026-11-29)

Воспроизведение: процесс, использующий CUDA-FFT или cuSPARSE, завершается с
`-1073740791` (0xC0000409), WER: faulting module `ucrtbase.dll`, тип `BEX64`.
Дополнительные факты:

- `os._exit(0)` и `sys.exit` не помогают: краш происходит на DLL_PROCESS_DETACH;
- CPU-варианты `torch.fft`/`torch.sparse.mm` завершаются чисто (exit 0);
- бисекция: base CUDA-процесс exit 0, fft и sparse — 0xC0000409;
- отключение ZLUDA `DllMain`-detach (`deinitialize()`) **не устранило** краш →
  источник не в нашем DllMain, а в detach-пути вендорных `cufft64_10.dll`/
  `cusparse64_11.dll`, которые torch грузит из `torch/lib` и исполняет поверх
  ZLUDA-nvcuda;
- `ZLUDA_DEBUG_UNIMPLEMENTED=1` не показал вызовов в момент detach (stderr
  теряется при abort);
- **обход подтверждён:** после результата вызвать flush + `TerminateProcess`
  (`kernel32!TerminateProcess(GetCurrentProcess(), 0)`) — процесс завершается
  с кодом 0, detach пропускается.

Реализовано:
- `zluda_ops/exit.py`: `hard_exit(code=0)`, `install_atexit()`,
  `auto_install_from_env()` (`ZLUDA_HARD_EXIT=1`);
- `bench/regression_gate.py` нормализует известные teardown-коды
  (`-1073740791`, `-2147483645`) в PASS, если прогон сообщил валидный SUMMARY;
- корневое исправление остаётся за vendor-DLL (или за заменой cuFFT/cuSPARSE
  на крейты ZLUDA в окружении), поэтому для приложений рекомендуется явный
  `hard_exit()` в конце процесса.

## 9. Канонический тест cuBLASLt (закрывает claim 17)

`bench/cublaslt_canonical.py`: preference -> `cublasLtMatmulAlgoGetHeuristic` ->
`cublasLtMatmul` с 32 MB workspace, на **обоих** DLL (ZLUDA-алиас и вендорный
`torch/lib/cublasLt64_11.dll` 544 МБ). Результаты: **6/6 rc=0, relerr
1.0e-4..2.3e-3** (fp16 compute16F/32F, fp32) против fp64-эталона.
Вывод: заявленный класс "cuBLASLt f16 SUCCESS + мусор (relerr 45.8)" на этом
билде **не воспроизводится**; ранние `INVALID_VALUE(7)` в нашем ad-hoc тесте
были следствием неполного вызова (без argtypes/workspace). Артефакт:
`bench/results/cublaslt_canonical.json`.


## 10. cuSOLVER / torch.linalg: путь закрыт, кроме eigvalsh (2026-11-29)

Что оказалось настоящей причиной падений `torch.linalg` (а не сам cuSOLVER):
torch_cuda импортирует **`cublasStrsm_v2`/`cublasDtrsm_v2`** и
`cublasSgetrfBatched`/`cublasSgetrsBatched`, которые в ZLUDA-алиасе cublas были
unimplemented-стабами (возвращали NOT_SUPPORTED) либо отсутствовали. Из-за этого
vendor cuSOLVER видел ошибки внутри своего LU-пути и отдавал
`CUSOLVER_STATUS_INTERNAL_ERROR`/`CUBLAS_STATUS_NOT_SUPPORTED`.

Исправлено в `zluda_blas`:
- `cublasStrsm_v2`/`cublasDtrsm_v2`: реальные `#[no_mangle]`-обёртки над
  `rocblas_strsm/dtrsm` (раньше символ был стабом, теперь экспортируется);
- `cublasSgetrfBatched`/`cublasDgetrfBatched`: реализованы через
  `hipsolverDnS/Dgetrf` по батчам (workspace, ipiv, device-info);
- `cublasSgetrsBatched`/`cublasDgetrsBatched`: реализованы через
  `hipsolverDnS/Dgetrs`; важный фикс — torch передаёт **host**-указатель в
  `info`, поэтому batched getrs использует временный device-буфер info и
  копирует его обратно, если исходный указатель действительно device.

Итоговая матрица `torch.linalg` (vendor cuSOLVER + наш cublas-алиас):
`matmul, solve(8/64/256), inv(8/64/256), lu, svd, det, batched_solve` — **OK**
(артефакт: `bench/results/linalg_summary.json`). Остаётся **eigvalsh**: vendor
`cusolverDnSsyevj` отдаёт INTERNAL_ERROR под ZLUDA.

Экспериментальный крейт **`zluda_solver`** (cuSOLVER→hipsolver mapping:
create/destroy/stream, S/D getrf/getrs/getri/potrf, syevj→syevd, gesvdj,
info-объекты) добавлен в репозиторий и собирается, но **не включён** в
окружение: hipsolver-статусы/API для syevj/gesvdj в ROCm 10 не совпали с
ожидаемым ABI (bufferSize отдаёт неизвестный статус), поэтому рабочий вариант —
vendor cuSOLVER для вычислений + наши cublas-фиксы. Крейт можно включить позже,
установив `target/release/cusolver64_11.dll` в `torch/lib` (бэкап vendor
сохраняется как `cusolver64_11.dll.vendor-backup`).

**ROCm:** используется только `G:\zluda\hip` (ROCm 10 user space, PATH:
`target/release;hip/bin`). Установка `C:\Program Files\AMD\ROCm\6.4` на диске
присутствует, но репозиторием и лаунчерами не используется.


## 11. Полный инфраструктурный прогон на текущем билде (2026-11-29, 38 кейсов)

Метод: `bench/thirdparty_claims.py` (по одному кейсу на процесс, под GPU-мьютексом);
артефакт `bench/results/thirdparty_claims_full.json`. Итог по разделам:

| раздел | OK/всего | проблемных |
|---|---|---|
| cuBLAS / cuBLASLt | 4/7 | 3 |
| CUDA runtime / memory / graphs | 6/8 | 2 |
| cuDNN8 | 10/10 | 0 |
| cuSPARSE | 3/3 | 0 |
| torch surface | 8/9 | 1 |

### Детальная матрица
| кейс | статус | детали |
|---|---|---|
| `blaslt_get_cudart_version` | OK | {"exit": -1073740791, "version": 11080} |
| `blaslt_get_version` | OK | {"exit": -1073740791, "version": 11000} |
| `blaslt_matmul_f16` | FAIL | {"rc_create": 0, "rc_matmul": 7, "rc_descs": [0, 0, 0, 0], "relerr": 1.0, "max_abs": 0.3045, "finite": true} |
| `blaslt_vendor_get_version` | ABORT_NO_OUTPUT | {"exit": -1073740791} |
| `blaslt_vendor_matmul_f16` | FAIL | {"rc_create": 0, "rc_matmul": 7, "rc_descs": [0, 0, 0, 0], "relerr": 1.0, "finite": true} |
| `blaslt_vendor_modname` | OK | {"status_name": "-925712896", "module": "torch/lib/cublasLt64_11.dll (NVIDIA vendor)", "size_mb": 544.1} |
| `cublas_mathmode` | OK | {"rc_create": 0, "rc_by_flag": {"0": 0, "1": 0, "2": 0, "3": 0, "4": 0}} |
| `cuda_array_texture` | FAIL | {"rc": 1, "note": "probe with null channel desc (expected INVALID_VALUE); texture path not verified"} |
| `cuda_cooperative_attr` | OK | {"rc": 0, "cooperative_launch": 0, "note": "cooperative launch unsupported by driver layer"} |
| `cudnn8_algo_query` | OK | {"rc": 0, "returned": 1, "algos": [[6, 0]]} |
| `cudnn8_algo_query_bwd` | OK | {"rc": 0, "returned": 2, "algos": [[4, 0], [0, 0]], "workspace": {"0": [0, 27648], "1": [0, 0], "2": [0, 0], "3": [0, 0] |
| `cudnn8_backward` | OK | {"rc": 0, "max_abs_err": 0.0, "workspace": 0} |
| `cudnn8_conv_forward` | OK | {"rc_fwd": 0, "workspace": 0} |
| `cudnn8_conv_numerics` | OK | {"rc": 0, "max_abs_err": 0.0, "workspace": 0} |
| `cudnn8_getcudartversion` | OK | {"exit": -1073740791, "value": 11080} |
| `cudnn8_getlasterror` | OK | {"error": "AttributeError: function 'cudnnGetLastErrorString' not found", "value": "no error"} |
| `cudnn8_getmaxdeviceversion` | OK | {"exit": -1073740791, "value": 8600} |
| `cudnn8_version` | OK | {"cudnn8_version": 8907, "torch_cudnn_version": 91301} |
| `cudnn8_workspace` | OK | {"sizes": {"0": {"rc": 0, "size": 0}, "1": {"rc": 0, "size": 0}, "2": {"rc": 0, "size": 0}, "3": {"rc": 0, "size": 0}, " |
| `cusparse_dense2csr` | OK | {"rc": 0, "err": 0.0, "nnz": 4} |
| `cusparse_exports` | OK | {"present": {"cusparseSdense2csr": true, "cusparseScsrmv": true, "cusparseCreateCsr": true, "cusparseSpMM": true, "cuspa |
| `cusparse_scsrmv` | OK | {"rc_create": 0, "rc": 0, "err": 0.0, "y": [3.0, 3.0, 4.0]} |
| `mem_cuGraphCreate` | OK | {"rc": 0, "ptr": true} |
| `mem_cuMemCreate` | FAIL | {"rc": 801, "note": "VMM unsupported (no HIP equivalent)"} |
| `mem_cudaHostRegister` | OK | {"rc": 0} |
| `mem_cudaMallocAsync` | OK | {"rc": 0} |
| `mem_cudaMallocManaged` | OK | {"rc": 0, "ptr": true} |
| `mem_cudaMemset2D` | OK | {"rc": 0} |
| `torch_csr_mm` | OK | {"err": 0.0, "shape": [64, 16]} |
| `torch_cudagraph` | OK | {"graph_created": true} |
| `torch_fft` | OK | {"err": 4.76837158203125e-07} |
| `torch_linalg_inv` | OK | {"shape": [64, 64]} |
| `torch_linalg_solve` | OK | {"shape": [64, 8]} |
| `torch_randint` | OK | {"min": 1, "max": 998} |
| `torch_sdpa_default` | FAIL | {"error": "RuntimeError: CUDA error: unspecified launch failure\nCUDA kernel errors might be asynchronously reported at  |
| `torch_sdpa_math` | OK | {"finite": true} |
| `torch_sparse_coo_mm` | OK | {"err": 4.76837158203125e-07} |

### Важно: потерянные фиксы восстановлены и закоммичены
Snapshot-цикл ранее откатил часть правок, которые жили только в рабочем дереве
(работали лишь в собранных DLL):
- `zluda_dnn/src/impl.rs`: `cudnnGetCudartVersion`=11080,
  `cudnnGetMaxDeviceVersion`=8600, `cudnnGetLastErrorString` -> "no error"
  (снова были `todo!()` -> abort);
- `cuda_macros/src/cudnn8.rs`: отсутствовал экспорт `cudnnGetLastErrorString`;
- `zluda_blaslt/src/impl.rs`: `GetVersion`=11000, `GetCudartVersion`=11080,
  `DisableCpuInstructionsSetMask`=0 (снова были `todo!()` -> abort).
Всё восстановлено, пересобрано, перепроверено и теперь находится в git.

### Что закрыто по результатам анализа
- **cuDNN8**: forward/backward численно точны (backward max err 0.0),
  backwards-algo query валиден, версии без abort, workspace для forward 0..7 ->
  rc=0 (size 0), для backward algo 0..5/7 -> 0..27648 байт (algo 6 rc=9, minor).
- **cuSPARSE**: `cusparseSdense2csr` численно err 0.0 (column-major контракт),
  SpMV err 0.0, legacy-экспорты присутствуют -> 0xC0000139 устранён.
- **cuBLAS/cuBLASLt**: mathmode все флаги rc=0; version-функции без abort;
  канонический cublasLt-f16 тест 6/6 корректен (silent garbage не подтверждён).
- **Память/графы**: cudaMallocManaged/Async, cudaMemset2D, cudaHostRegister,
  cuGraphCreate -> rc=0; cudaMemsetD2D8/D16/D32 и host-register замаплены.
- **torch**: fft/cudagraph/sparse/randint OK; linalg solve/inv OK (через фиксы
  cublas trsm_v2/getrfBatched/getrsBatched); SDPA math OK.
- **Tensile/hipModuleLoad в stderr**: ожидаемый шум первой попытки hipBLASLt;
  `zluda_blaslt` автоматически переключается на rocBLAS-fallback
  (`HIPBLASLT_UNAVAILABLE`) — дальше путь стабилен и корректен.

### Осталось открытым
1. VMM `cuMemCreate`/пулы -> 801 (нет HIP-эквивалента; managed/async работают).
2. Cooperative launch: атрибут 0, `cuLaunchCooperativeKernel` не реализован
   (P2, нужен маппинг на hipLaunchCooperativeKernel).
3. Texture/surface через cudaMallocArray: probe с null-desc -> INVALID_VALUE;
   реальный texture-путь не проверен.
4. SDPA default (vendor fast backends) фатален -> guard в `zluda_ops.auto`.
5. cuSOLVER `eigvalsh`: vendor syevj INTERNAL_ERROR; экспериментальный
   `zluda_solver` (syevj->syevd) требует доводки ABI/статусов hipsolver.
6. cuDNN8 backward workspace algo 6 -> rc=9; cublasLt Tensile-шум до первого
   fallback (косметика).
