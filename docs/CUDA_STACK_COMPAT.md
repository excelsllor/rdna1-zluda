# CUDA-стек на ZLUDA: карта совместимости (эмпирическая инвентаризация)

Дата: 2026-11-29. Железо: **AMD Radeon RX 5700 XT (gfx1010, RDNA1), NVIDIA GPU отсутствует**.
ОС: Windows, ZLUDA из `D:\Ai_Progs\Zluda` (собранные шимы в `target\release`), рантайм
`D:\Ai_Progs\rocm-sdk` (ROCm 10.1 / HIP 7.16), торч `D:\Ai_Progs\Zluda\venv` (torch 2.7.1+cu118).

Задача была измерительной: ничего в исходниках ZLUDA и в `rocm-sdk` не менялось, проект не
пересобирался. Все тесты лежат в `D:\Ai_Progs\Zluda\.rocmlibs\cudastack\` (каталог в .gitignore),
логи прогонов — в `...\cudastack\logs\`.

## Как воспроизвести

```powershell
$env:ZLUDA_HIP_PATH = 'D:\Ai_Progs\rocm-sdk'
cd D:\Ai_Progs\Zluda
.\run-zluda.cmd .rocmlibs\cudastack\t_runtime.exe info
.\run-zluda.cmd .rocmlibs\cudastack\t_blas.exe sgemm
.\run-zluda.cmd venv\Scripts\python.exe .rocmlibs\cudastack\t_torch.py conv
```

Сборка тестов — `cudastack\src\build.cmd <file.cu> [доп. библиотеки]`: nvcc из CUDA 13.2,
PTX-only (`-gencode arch=compute_80,code=compute_80`). CUDA 11.8 nvcc на этой машине
непригоден: единственный установленный MSVC (VS18 / 14.51) им отвергается, а с
`-allow-unsupported-compiler` падает на заголовках STL. CUDA 13.2 даёт PTX 9.2, и ZLUDA его
исполняет (проверено и через runtime API, и через `cuModuleLoadData`).

### Легенда статусов

| Статус | Значение |
|---|---|
| **OK** | работает и считает верно (сверка с double-CPU-эталоном) |
| **PARTIAL** | часть режимов работает, часть — нет; либо работает с оговоркой |
| **FAIL** | возвращает ошибку, не считает |
| **WRONG RESULT** | ошибки нет, но результат неверный (худший класс) |
| **ABSENT** | символа/библиотеки нет вовсе (в т.ч. падение загрузки процесса) |
| **CRASH** | аварийное завершение процесса (panic/abort/AV) |

---

## 1. Сводная таблица

### Runtime API (nvcuda.dll, cudart-путь)

| API | Статус | Примечание |
|---|---|---|
| Инициализация, `cudaGetDeviceProperties`, `cudaMemGetInfo` | OK | устройство «AMD Radeon RX 5700 XT [ZLUDA]», cc **8.6** (spoof), 20 SM, 8 GB, LDS 64 KB; `managedMemory=0` |
| `cudaMalloc`/`cudaFree`/`cudaMemcpy`/`cudaMemset` (1D) | OK | ошибок нет, данные точные |
| `cudaMallocPitch` + `cudaMemcpy2D` | OK | pitch выравнивается до 256 B |
| `cudaMemset2D` | **FAIL** | `cudaErrorNotSupported` (801) |
| `cudaMemcpy2DToArray` / `cudaMemcpyToArray` | **FAIL** | 801; из-за этого texture-array путь недостижим |
| `cudaHostAlloc` + async copy | OK | но `cudaPointerGetAttributes` даёт `type=3` (Managed), а не Host |
| `cudaHostRegister`/`Unregister` | **FAIL** | 801 |
| Стримы, события, 4 потока × свои стримы | OK | результаты совпадают, ошибок нет |
| `cudaMallocAsync`, `cudaMemPool*`, `cudaMallocFromPoolAsync` | **FAIL** | 801 уже на `cudaDeviceGetDefaultMemPool` |
| `cudaMallocManaged` (unified memory) | **FAIL** | 801; `cudaDevAttrManagedMemory=0` |
| CUDA Graphs: capture → instantiate → launch ×3 | **OK** | выход идентичен обычному запуску (ожидалось 3.0, получено 3.0) |
| Texture object на linear memory + `tex1Dfetch` | OK | точное совпадение |
| Texture object на `cudaArray` (2D) | **FAIL** | не заполнить массив: `cudaMemcpy2DToArray`/`cudaMemcpyToArray` = 801 |
| Surface object (`cudaCreateSurfaceObject`/`surf2Dwrite`) | **FAIL** | 801 на создании surface |
| `cudaDeviceCanAccessPeer` / `cudaDeviceEnablePeerAccess` | OK/FAIL | `can=0` (корректно для 1 GPU), `enable(0,0)` = 801 |
| `cudaLaunchCooperativeKernel` | **FAIL** | `coopLaunch attr=0`; запуск = 801 (не `CooperativeLaunchTooLarge`) |
| 2D/3D сетки и блоки, общая память, `__syncthreads` | OK | индексация и reduction совпали |
| Dynamic shared memory 32/48/64 KB (`cudaFuncSetAttribute`) | OK | сверх 48 KB работает (LDS gfx1010 = 64 KB) |
| Warp intrinsics: `__shfl_down/up/xor_sync`, `__ballot_sync`, `__any/__all_sync`, `__match_any_sync` | OK | полное совпадение с CPU-эмуляцией |
| `atomicAdd` int/float/**double**/ull, `atomicCAS`, `atomicAnd/Or/Xor/Exch/Max/Min` | OK | double-атомики работают на gfx1010 |
| `__ldg` | OK | — |

### Driver API (cu*)

| API | Статус | Примечание |
|---|---|---|
| `cuInit`, `cuDeviceGet*`, `cuDeviceTotalMem`, `cuDriverGetVersion` | OK | version = **13000** (CUDA 13.0) |
| Первичный контекст, `cuModuleLoadData(PTX 9.2)` + `cuModuleGetFunction` + `cuLaunchKernel` | OK | vadd считается точно; JIT PTX работает |
| `cuModuleLoadDataEx` с JIT-опциями | OK | лог JIT пуст |
| `cuMemAlloc`/`cuMemcpy*`/`cuMemFree` | OK | — |
| `cuMemAllocManaged` | **FAIL** | 801 |
| VMM: `cuMemGetAllocationGranularity`, `cuMemCreate`, `cuMemAddressReserve`, `cuMemMap` | **FAIL** | 801 на гранулярности |
| `cuMemAllocAsync`, `cuMemPoolCreate` | **FAIL** | 801 |
| `cuGraphCreate` и весь driver-graph API | **FAIL** | 801 (в экспортах это общий стаб `device_get_something`) |
| `cuStreamCreate`, `cuEventRecord`, `cuEventElapsedTime` | OK | elapsed = 0.0428 ms |
| `cuGetErrorName`/`cuGetErrorString` | **PARTIAL** | для всех кодов вернули «UNKNOWN» — имена ошибок не отдаются |

### cuBLAS

| API | Статус | Примечание |
|---|---|---|
| `cublasCreate/Destroy` | OK | — |
| `cublasSgemm` (N/N, T/N, N/T, T/T, alpha/beta, 1×1) | OK | max relerr 2.7e-6 |
| `cublasHgemm` (16F compute) | OK | relerr 5.2e-3 — это накопление в fp16, не баг |
| `cublasGemmEx` f16×f16→f32 (`COMPUTE_32F`) | OK | relerr 2.3e-5 |
| `cublasGemmEx` bf16×bf16→f32 | OK | relerr 3.8e-6 |
| `cublasSgemmStridedBatched` | OK | relerr 3.1e-7 |
| `cublasDgemm` | **FAIL** | `CUBLAS_STATUS_NOT_SUPPORTED` (15), символ — общий стаб |
| `cublasSgemmBatched` (массив указателей) | **FAIL** | 15 |
| `cublasSgemv`, `cublasSger` | **FAIL** | 15 |
| `cublasSetMathMode(DEFAULT)` | OK | — |
| `cublasSetMathMode(TF32_TENSOR_OP_MATH)` | **WRONG RESULT (тихий)** | возвращает SUCCESS, но `cublasGetMathMode` всё равно отдаёт DEFAULT — режим не сохраняется |
| `cublasSetMathMode(TENSOR_OP_MATH / PEDANTIC / DISALLOW_REDUCED_PRECISION)` | **FAIL** | 15 (это и есть известное падение torch при `allow_fp16_reduced_precision_reduction`) |
| `cublasGetMathMode` | PARTIAL | всегда 0 (DEFAULT), состояние не отражает set |
| `cublasGetVersion` | **FAIL** | 15 |
| `cublasSetStream` / `cublasGetStream` | PARTIAL | set → OK, **get → 15** (асимметрия) |
| `cublasSetPointerMode(DEVICE)` + device-скаляры в sgemm | PARTIAL | фактически работает (relerr 0), но `cublasGetPointerMode` возвращает HOST — врёт |
| `cublasSet/GetVector` | OK | — |
| `cublasSetWorkspace` | OK | — |

### cuBLASLt

| API | Статус | Примечание |
|---|---|---|
| `cublasLtCreate/Destroy`, desc/layout/preference create+set | OK | — |
| `cublasLtMatmulAlgoGetHeuristic` | OK (формально) | возвращает 1 результат и для f32, и для f16 |
| `cublasLtMatmul` f32 | **FAIL** | `CUBLAS_STATUS_NOT_SUPPORTED` (15) |
| `cublasLtMatmul` f16 (compute 32F) | **WRONG RESULT** | вернул SUCCESS, relerr **45.8**; в stderr: `rocblaslt error: Cannot read "TensileLibrary_lazy_gfx1010.dat"`, `hipModuleLoad failed: Kernels.so-000-gfx1010.hsaco` |
| `cublasLtGetVersion` | **CRASH** | `todo!()` в `zluda_blaslt/src/impl.rs:207` → Rust panic → abort (0xC0000409) |

### cuDNN (cudnn64_8.dll и cudnn64_9.dll — поведение одинаковое)

| API | Статус | Примечание |
|---|---|---|
| `cudnnGetVersion` | OK | 8907 (dnn8) / 91301 (dnn9) |
| `cudnnGetCudartVersion` | **CRASH** | `unimplemented!()` в `zluda_dnn/src/impl.rs:378` → panic → abort |
| `cudnnGetMaxDeviceVersion` | **CRASH** | `unimplemented!()` в `impl.rs:375` → panic → abort (символ экспортирован как «реальный», не стаб) |
| `cudnnCreate/Destroy`, tensor/filter/conv descriptors, `SetConvolution2d/Nd`, `SetGroupCount` | OK | дескрипторы создаются |
| `cudnnSetConvolutionMathType(TENSOR_OP_MATH)` | OK | принимает, эффект не наблюдался (падение дальше) |
| `cudnnGetConvolutionForwardAlgorithm_v7` | **WRONG RESULT** | возвращает 2–6 записей мусора: `algo=112/96/-1442381824`, `status=32761`, `memory` = похоже на указатели, `mathType=718` |
| `cudnnGetConvolutionForwardWorkspaceSize` | **CRASH** | для валидных algo 0..7 — `BAD_PARAM`; для algo 0 — **access violation 0xC0000005** внутри MIOpen (`miopenGetConvolutionDescriptor` из `zluda_dnn::get_workspace_size`) |
| `cudnnConvolutionForward` | **FAIL** | `NOT_SUPPORTED` (9); MIOpen при этом пишет, что солверу `GemmFwdRest` нужно 3600 B workspace, а передан 0 |
| `cudnnConvolutionBackwardData/Filter` | **CRASH** | `...Algorithm_v7` вернул 0 результатов, далее AV в workspace-size |
| NHWC, grouped conv, math-mode варианты | **CRASH** | все упираются в тот же AV в workspace-size |
| `cudnnCreatePoolingDescriptor` | **FAIL** | 9 |
| `cudnnCreateActivationDescriptor` | **FAIL** | 9 |
| `cudnnDeriveBNTensorDescriptor` | **FAIL** | 9 |
| `cudnnCreateRNNDescriptor` | **FAIL** | 9 |
| `cudnnGetErrorString` | OK | отдаёт строки |

### cuFFT

| API | Статус | Примечание |
|---|---|---|
| `cufftCreate/Destroy/GetVersion` | OK | version=12100 |
| 1D C2C fp32 (1024), in-place и out-of-place | OK | relerr 9e-6 |
| 1D R2C n=1000 (не степень двойки) | OK | relerr 7e-6 |
| 2D C2C 64×64 | OK | relerr 5.8e-6 |
| 3D C2C 16³ | OK | relerr 8.3e-6 |
| 1D Z2Z fp64 | OK | relerr 8.6e-12 |
| planMany rank=1, batch=4 | OK | relerr 1.4e-6 |
| planMany rank=2 (в т.ч. batch=2, NULL-embeds), `cufftMakePlanMany`+`SetWorkArea`, `cufftSetStream` | OK | все изолированные варианты проходят |
| C2R с планом, созданным как `CUFFT_R2C` | **FAIL** | `CUFFT_INVALID_PLAN`; с отдельным планом `CUFFT_C2R` — работает |
| `cufftGetSize*`, `cufftMakePlan1d` (work area) | OK | size=0 |

### cuSPARSE

| API | Статус | Примечание |
|---|---|---|
| `cusparseCreate/Destroy`, `GetErrorName/String` | OK | — |
| `cusparseCreateCsr` | **FAIL** | `NOT_SUPPORTED` (10) |
| `cusparseCreateMatDescr` (legacy API) | **FAIL** | 10 |
| `cusparseSnnz` | **FAIL** | 10 |
| `cusparseGetVersion` | **FAIL** | 10 |
| `cusparseCreateConstCoo` + `cusparseCreateDnMat` + `cusparseSpMM` (COO×dense) | **OK** | relerr 0 (точное совпадение) |
| `cusparseSpMM_bufferSize` | OK | size=0 |
| `cusparseSpMV`, `cusparseSpMV_bufferSize`, `cusparseCreateDnVec` | **FAIL** | экспортированы, но 10 |
| `cusparseSdense2csr`, `cusparseScsrmv` | **ABSENT** | символов нет в DLL вовсе → при статическом импорте процесс не стартует: `0xC0000139` (STATUS_ENTRYPOINT_NOT_FOUND) |

### Отсутствующие библиотеки

| Библиотека | Шим | Как падает |
|---|---|---|
| cuRAND | **нет** | в `target\release` нет `curand*.dll`; NVIDIA-шная `curand64_10.dll` грузится, `curandCreateGenerator` → статус **103**, генератор = NULL |
| cuSOLVER | **нет** | шима нет; NVIDIA-шная `cusolver64_11.dll` грузится, `cusolverDnCreate` → 0 (handle создаётся), реальные операции упираются в отсутствующие cuBLAS-функции |
| NPP | **нет** | шима нет; `nppc64_11.dll` грузится (present-but-unshimmed) |
| NCCL | **нет** | `LoadLibrary("nccl.dll")` = ошибка 126 |
| TensorRT | **нет** | `LoadLibrary("nvinfer.dll")` = ошибка 126 |
| cuDNN-frontend | **нет** (header-only) | `cudnn_frontend.dll` отсутствует; backend-API в `cudnn64_*.dll` — стабы |
| nvrtc | **нет** в `target\release` | JIT идёт через ptxas-путь Triton (`TRITON_PTXAS_PATH`) |

### Torch-интеграция

| Тест | Статус | Примечание |
|---|---|---|
| `info` | OK | device name/cc/mem, cudnn version 91301, allocator работает |
| conv2d fwd fp32 | OK | relerr 9.4e-5 |
| conv2d grouped | OK | relerr 4.3e-6 |
| conv2d backward (data+filter) | OK | max abs 1e-6 |
| max_pool2d / adaptive_avg_pool2d | OK | точное совпадение (ATen fallback) |
| conv_transpose2d | OK | relerr 1.1e-5 |
| `torch.fft.fft2` | **FAIL** | `RuntimeError: cuFFT error: CUFFT_NOT_SUPPORTED`; изолированные кандидаты (planMany rank=2, batch, NULL-embeds, MakePlanMany, SetStream, SetWorkArea) по отдельности проходят — точный вызов не локализован |
| `torch.sparse.mm` (COO) | **FAIL** | `cusparseSetStream` → `CUSPARSE_STATUS_NOT_SUPPORTED` |
| `torch.sparse.mm` (CSR) | **FAIL** | `cusparseCreateCsr` → `CUSPARSE_STATUS_NOT_SUPPORTED` |
| `Tensor.to_dense()` (sparse) | OK | ATen, без cuSPARSE |
| `torch.linalg.solve` | **FAIL** | `cusolverDnSgetrs` → `CUSOLVER_STATUS_INTERNAL_ERROR` |
| `torch.linalg.inv` | **FAIL** | `cublasSgetrsBatched` → `CUBLAS_STATUS_NOT_SUPPORTED` |
| `torch.linalg.svd` | OK | singular values сходятся (6.5e-5); возможно, не через cuSOLVER — путь не проверен |
| `torch.linalg.cholesky` | OK | 4.8e-7 |
| `torch.nn.functional.scaled_dot_product_attention` | **FAIL/CRASH** | flash-путь: `unspecified launch failure`; при переключении на math/mem_efficient — panic в `zluda_dnn` (`impl.rs:381`, `cudnnGetLastErrorString` todo!()) → abort |
| autocast fp16 matmul | OK | относительная ошибка по норме Фробениуса 3.6e-4 (см. 2.9) |
| autocast bf16 matmul | OK | dtype bf16, ошибок нет |
| `torch.rand`/`randn` | OK | mean/std в норме; cuRAND не используется |
| `torch.randint` | **FAIL (hang)** | процесс не завершился за 180 с |
| `torch.cuda.CUDAGraph` | **FAIL** | `operation not supported` (801), хотя raw runtime graphs работают |
| pinned memory / `torch.cuda.Stream` / события | OK | round-trip maxabs 0, два стрима relerr 0 |
| `torch.cuda.empty_cache` / 256 MB alloc / `synchronize` | OK | — |

---

## 2. Детально по областям

### 2.1 Runtime / Driver-runtime API

**Как тестировали.** Один бинарник `t_runtime.exe` с выбором теста через argv (один процесс
на тест, чтобы жёсткое падение не убивало остальные). Каждый тест сам сверяет результат с
double-CPU-эталоном и печатает `[RESULT] <name> OK|FAIL|WRONG`. Файл: `src\t_runtime.cu`,
логи: `logs\run_t_runtime_*.txt`, сводка: `logs\batch_runtime1.txt`, `batch_runtime2.txt`, `batch_runtime3.txt`.

**Что работает.**
* Инициализация и свойства устройства: `device_count=1`, `name=AMD Radeon RX 5700 XT [ZLUDA]`,
  `cc=8.6` (ZLUDA поднимает reported CC), 20 SM, 8 GB, `shared/block=65536`,
  `shared/SM=131072`, `cooperativeLaunch=0`, `managedMemory=0`.
* Память: `cudaMalloc`/`cudaFree`/`cudaMemcpy`/`cudaMemset`, `cudaMallocPitch`+`cudaMemcpy2D`
  (pitch 256 B), pinned-память через `cudaHostAlloc` и async-копии.
* Стримы/события/многопоточность: 4 потока, у каждого свой стрим и свой буфер — все 4 сошлись.
* Графы: `cudaStreamBeginCapture` → `cudaStreamEndCapture` → `cudaGraphInstantiate` →
  3× `cudaGraphLaunch` дали ожидаемые 3.0 во всех элементах.
* Индексация 2D/3D сеток и блоков, shared-memory reduction, dynamic shared memory 32/48/64 KB.
* Warp intrinsics и атомики — полное совпадение с CPU (включая `atomicAdd(double)` и
  `atomicAnd/Or/Xor/Exch/Max/Min`).
* Linear-texture (`cudaResourceTypeLinear` + `tex1Dfetch`) — точное совпадение.

**Что не работает и как именно.**

1. `cudaMemset2D(dst, pitch, 0, width, height)` → `cudaErrorNotSupported` (801). При этом
   `cudaMemcpy2D` на тот же буфер работает. Repro: `t_runtime.exe mem`.
2. `cudaMemcpy2DToArray` и `cudaMemcpyToArray` → 801. Из-за этого нельзя ни заполнить
   `cudaArray`, ни проверить texture-object на массиве. Repro: `t_runtime.exe texture`.
3. `cudaCreateSurfaceObject` → 801 (`t_runtime.exe surface`).
4. `cudaHostRegister` → 801 (`pinned`).
5. `cudaDeviceGetDefaultMemPool` → 801, дальше `cudaMallocAsync`/`cudaMallocFromPoolAsync`
   недостижимы (`mallocasync`).
6. `cudaMallocManaged` → 801; атрибут `cudaDevAttrManagedMemory=0` (`managed`).
7. `cudaDeviceEnablePeerAccess(0,0)` → 801; `cudaDeviceCanAccessPeer` корректно даёт 0.
8. `cudaLaunchCooperativeKernel` при `coopLaunch=0` → 801, а не ожидаемый
   `cudaErrorCooperativeLaunchTooLarge` (`coop`).

**Гипотеза по texture/surface.** В `nvcuda.dll` реализованы только linear-resource texture
objects; array-ресурсы и surface-объекты упираются в отсутствие `cudaMemcpy*ToArray` и
`cuMemcpy2D`-в-array. Это важно для графики/интеропа, но не для inference.

### 2.2 Driver API (cu*)

**Как.** `t_driver.exe`, линкуется с `cuda.lib` (CUDA 13.2), грузит `kern.ptx` (PTX 9.2,
сгенерирован nvcc 13.2 для `sm_80`) и исполняет `vadd` через `cuModuleLoadData`/`cuLaunchKernel`.
Логи: `logs\batch_driver.txt`, `batch_driver2.txt`.

**Результат.**
* `cuInit`, `cuDeviceGet*`, `cuDeviceGetName`, `cuDeviceTotalMem`, `cuDriverGetVersion=13000` — OK.
* PTX-JIT: `cuModuleLoadData`, `cuModuleLoadDataEx`, `cuModuleGetFunction`, `cuLaunchKernel`,
  `cuCtxSynchronize` — OK, vadd совпал (0 расхождений). То есть драйверный PTX-путь живой.
* `cuMemAllocManaged` → 801; `cuMemGetAllocationGranularity`/`cuMemCreate` (VMM) → 801;
  `cuMemAllocAsync`/`cuMemPoolCreate` → 801.
* `cuGraphCreate` → 801: driver-graph API не реализован (в экспортах `cuGraphCreate` и почти все
  `cuGraph*` — общий стаб `device_get_something`; реальны только `cuGraphDestroy`/`cuGraphExecDestroy`).
* `cuStreamCreate`/`cuEventCreate`/`cuEventRecord`/`cuEventElapsedTime` — OK (0.0428 ms).
* `cuGetErrorName` для любого кода вернул «UNKNOWN» — имена ошибок через драйверный API не отдаются.

**Важно:** первичный контекст нужно явно делать текущим (`cuCtxSetCurrent`). Если этого не
сделать, `cuModuleLoadData` даёт `CUDA_ERROR_INVALID_CONTEXT` (201) — это поведение настоящего
драйвера, не баг ZLUDA; воспроизведено и исправлено в тесте.

### 2.3 cuBLAS

**Как.** `t_blas.exe` (11 отдельных тестов), сверка с double-CPU-эталоном, column-major.
Файл `src\t_blas.cu`, логи `logs\batch_blas1.txt`, `batch_blas2.txt`.

**Работает и считает верно.**
* `cublasSgemm`: 6 кейсов (все комбинации transA/transB, alpha/beta, 1×1), max relerr 2.7e-6.
* `cublasHgemm`: relerr 5.2e-3. Это ожидаемое накопление в fp16 (16F compute), а не ошибка:
  тот же расчёт через `cublasGemmEx(..., CUBLAS_COMPUTE_32F)` даёт 2.3e-5.
* `cublasGemmEx` f16→f32 (2.3e-5) и bf16→f32 (3.8e-6) — оба корректны.
* `cublasSgemmStridedBatched` (batch=4) — 3.1e-7.
* `cublasSet/GetVector`, `cublasSetWorkspace`, `cublasSetPointerMode(DEVICE)`.

**Негативы.**
* `cublasDgemm`, `cublasSgemmBatched` (массив указателей), `cublasSgemv`, `cublasSger`,
  `cublasGetVersion` → `CUBLAS_STATUS_NOT_SUPPORTED` (15). В DLL это один общий стаб на 511
  экспортов (см. «Методика классификации шимов»); реальных реализаций всего 15 + 4 «всегда
  успешных».
* `cublasSetMathMode`: `DEFAULT` — OK; `TF32_TENSOR_OP_MATH` — SUCCESS, но состояние не
  сохраняется (`GetMathMode` = 0); `TENSOR_OP_MATH`, `PEDANTIC_MATH`,
  `MATH_DISALLOW_REDUCED_PRECISION_REDUCTION` — 15. Это ровно та причина, по которой torch
  падает на `allow_fp16_reduced_precision_reduction=True`.
* `cublasGetStream` → 15, хотя `cublasSetStream` → SUCCESS. Приложение, которое сохраняет и
  восстанавливает стрим, получит ошибку.
* `cublasSetPointerMode(DEVICE)` принимается **и device-скаляры реально работают** (sgemm с
  alpha/beta в device-памяти дал relerr 0), но `cublasGetPointerMode` возвращает HOST. Это
  тихая несогласованность состояния: код, который читает режим, примет неверное решение.

### 2.4 cuBLASLt

Файл `src\t_blaslt.cu`, логи `logs\batch_blaslt.txt`, `batch_blaslt2.txt`.

* f32-путь: `cublasLtCreate`, `MatmulDescCreate`, `MatrixLayoutCreate`, `Preference*`,
  `MatmulAlgoGetHeuristic` (возвращает 1 результат) — OK; `cublasLtMatmul` →
  `CUBLAS_STATUS_NOT_SUPPORTED` (15).
* f16-путь: heuristic возвращает 1, `cublasLtMatmul` возвращает **SUCCESS**, но результат
  неверный: relerr **45.8**. В stderr одновременно:
  ```
  rocblaslt error: Cannot read "TensileLibrary_lazy_gfx1010.dat" (or .zlib variant)
  rocblaslt error: Could not load "TensileLibrary_lazy_gfx1010.dat"
  hipModuleLoad failed: Kernels.so-000-gfx1010.hsaco
  ```
  То есть hipBLASLt не имеет ядер под gfx1010, но шим не транслирует это в ошибку — отдаёт
  SUCCESS и мусор в выходном буфере. Это самый опасный класс дефекта: приложение не узнает,
  что считать нечем.
* `cublasLtGetVersion` → `todo!()` в `zluda_blaslt\src\impl.rs:207` → Rust panic →
  `panic in a function that cannot unwind` → abort (0xC0000409). Любой код, который печатает
  версию cuBLASLt при старте (vLLM, transformers), упадёт.

### 2.5 cuDNN

**Как.** Заголовков cuDNN на машине нет вообще (ни в CUDA 11.8, ни в 13.2), поэтому нужное
подмножество ABI объявлено вручную в `src\t_dnn.cu`, а функции берутся через
`GetProcAddress` из `cudnn64_8.dll` (и отдельно из `cudnn64_9.dll` через `ZTEST_CUDNN_DLL`).
Логи: `logs\batch_dnn1.txt`, `batch_dnn2.txt`, `batch_dnn3.txt`, `batch_dnn4.txt`, `batch_dnn9.txt`.

**Что работает.** `cudnnGetVersion` (8907 / 91301), `cudnnGetErrorString`, создание/установка
tensor/filter/conv-дескрипторов, `cudnnSetConvolutionGroupCount`,
`cudnnSetConvolutionMathType` (принимает без ошибки).

**Что сломано.**
1. `cudnnGetConvolutionForwardAlgorithm_v7` отдаёт мусор: 2–6 записей, где `algo` = 112, 96,
   −1442381824, `status` = 32761, `memory` похоже на указатель, `mathType` = 718. Ни один
   `algo` не является валидным enum cuDNN (0..7). Repro: `t_dnn.exe conv_fwd_nchw`.
2. `cudnnGetConvolutionForwardWorkspaceSize`:
   * с мусорным `algo=112` → `NOT_SUPPORTED`;
   * с валидными `algo=0..7` → `BAD_PARAM`;
   * с `algo=0` — **access violation 0xC0000005**: стек
     `miopen::ConvolutionDescriptor::GetSpatialDimension` ← `miopenGetConvolutionDescriptor` ←
     `zluda_dnn::impl::Context::drop_checked` ← `zluda_dnn::impl::get_workspace_size` ←
     `cudnnGetConvolutionForwardWorkspaceSize`. MIOpen при этом печатает
     `Dereferencing nullptr`.
3. `cudnnConvolutionForward` → `NOT_SUPPORTED` (9). MIOpen в логе пишет, что солверу
   `GemmFwdRest` нужно 3600 B workspace, а передан NULL/0 — то есть forward доходит до
   исполнения, но без workspace не может, а получить его через штатный API невозможно.
4. Backward data/filter: `...Algorithm_v7` вернул 0 результатов, затем тот же AV в
   workspace-size. `cudnnConvolutionBackwardData/Filter` не удаётся довести до вызова.
5. NHWC, grouped, math-mode варианты — все падают в том же месте (AV), т.е. это не
   layout-specific, а общий дефект workspace-size/дескриптора.
6. `cudnnCreatePoolingDescriptor`, `cudnnCreateActivationDescriptor`,
   `cudnnDeriveBNTensorDescriptor`, `cudnnCreateRNNDescriptor` → `NOT_SUPPORTED` (9) — чистый,
   аккуратный отказ. Это подтверждает, что в cuDNN-шиме реализованы **только свёртки**, и то
   неработоспособно через стандартный API.
7. `cudnnGetCudartVersion` (`impl.rs:378`) и `cudnnGetMaxDeviceVersion` (`impl.rs:375`) —
   `unimplemented!()` в экспортируемых «реальных» функциях: не ошибка, а **panic → abort
   процесса**. Repro: `t_dnn.exe maxdeviceversion`. Третий такой же — `cudnnGetLastErrorString`
   (`impl.rs:381`, `todo!()`); его вызов тоже валит процесс, и именно на него наткнулся
   SDPA-путь torch (`t_torch2.py sdpa_backends`, `run_python_sdpa_backends.txt`).

**Гипотеза по конволюциям (для координатора, не правил).**
`zluda_dnn/src/impl.rs`, `get_workspace_size` — при вызове MIOpen передаётся дескриптор
свёртки, который не был инициализирован (MIOpen отвечает `Dereferencing nullptr`), а
`cudnnGetConvolutionForwardAlgorithm_v7` кладёт в `algo` внутренние идентификаторы
MIOpen/солверов вместо `cudnnConvolutionFwdAlgo_t`. Как следствие, `WorkspaceSize` не может
смапить algo и падает, а `Forward` остаётся без workspace. Проверить: место, где
`cudnnSetConvolution2dDescriptor` заполняет `miopenConvolutionDescriptor_t`, и таблицу
конвертации algo в `get_workspace_size`/`convolution_forward`.

**Ключевой парадокс.** Прямой вызов legacy-API cuDNN падает, но `torch.nn.functional.conv2d`
под ZLUDA считается **правильно** (relerr 9.4e-5, backward 1e-6). Значит torch на этом
стенде не идёт через сломанный legacy-conv-путь (иной API/иной fallback). Практический
вывод: «torch conv работает» нельзя переносить на произвольное приложение, которое зовёт
cuDNN напрямую.

### 2.6 cuFFT

Файл `src\t_fft.cu`, сверка с наивным double-DFT на CPU; логи `logs\batch_fft.txt`…`batch_fft3.txt`.

Работает и считается верно:
* 1D C2C fp32 N=1024, in-place и out-of-place — relerr 9e-6;
* 1D R2C N=1000 (не степень двойки) — 7.2e-6; C2R с отдельным планом `CUFFT_C2R` — round-trip 1.5e-7;
* 2D C2C 64×64 — 5.8e-6; 3D C2C 16³ — 8.3e-6;
* 1D Z2Z fp64 — 8.6e-12;
* `cufftPlanMany` rank=1 batch=4 — 1.4e-6;
* `cufftGetVersion` = 12100, `cufftGetSize*`/`cufftMakePlan1d` — OK (work area 0).

Негативы:
* `cufftExecC2R` с планом, созданным как `CUFFT_R2C`, → `CUFFT_INVALID_PLAN` (с отдельным
  C2R-планом всё верно). Это частичная поддержка обратного направления.
* **`torch.fft.fft2` падает с `CUFFT_NOT_SUPPORTED`**, хотя все изолированные кандидаты
  проходят: `cufftPlanMany` rank=2 (с embeds, с NULL-embeds, batch=1 и batch=2, «torch-форма»
  с `idist=H*W`), `cufftCreate`+`cufftSetAutoAllocation(0)`+`cufftMakePlanMany`+
  `cufftSetWorkArea`, `cufftSetStream` (user stream и NULL), `cufftPlan1d/2d/3d` и их exec.
  Значит torch зовёт что-то ещё (вариант `cufftXt*`, другой набор stride/embed или
  `cufftGetSizeMany64`); для точной локализации нужен трейс вызовов cuFFT из torch
  (например, `ZLUDA_LOG`/hook на экспорты `cufft64_11.dll`). Repro: `t_fft.exe fft_makeplanmany`,
  `fft_torch_shape`, `fft_setstream` — все три проходят, а `t_torch.py fft` падает.

### 2.7 cuSPARSE

Файл `src\t_sparse.cu`, логи `logs\batch_sparse.txt`, `batch_sparse_probe.txt`.

* Единственный рабочий путь — **COO × dense SpMM**: `cusparseCreateConstCoo` +
  `cusparseCreateDnMat` + `cusparseSpMM_bufferSize` (0) + `cusparseSpMM`. Результат точный
  (relerr 0). Repro: `t_sparse.exe coo_spmm`.
* `cusparseCreateCsr`, `cusparseCreateMatDescr`, `cusparseSnnz`, `cusparseGetVersion` → 10
  (`NOT_SUPPORTED`). `cusparseSpMV`, `cusparseSpMV_bufferSize`, `cusparseCreateDnVec`
  экспортированы, но возвращают 10. `cusparseSetStream` (его torch зовёт первым в COO-пути)
  тоже стаб → 10, поэтому `torch.sparse.mm` для COO падает ещё до SpMM.
* `cusparseSdense2csr` и `cusparseScsrmv` **не экспортируются вовсе**. Практическое следствие:
  приложение, слинкованное с `cusparse.lib` 11.8 и использующее dense→CSR, **не запустится**:
  загрузчик падает с `0xC0000139` (STATUS_ENTRYPOINT_NOT_FOUND) ещё до `main`. Это
  воспроизведено на первой версии теста (см. `logs\batch_sparse.txt`, ранний прогон).

### 2.8 Отсутствующие библиотеки

Файл `src\t_absent.cu`, логи `logs\batch_absent.txt`.

* **cuRAND** — шима нет (`target\release\curand*.dll` отсутствует). Если принудительно
  загрузить NVIDIA-ную `curand64_10.dll` из CUDA 11.8, она загружается, но
  `curandCreateGenerator` возвращает **103**, генератор = NULL. `torch.rand`/`randn` при этом
  работают: torch использует собственный Philox в ATen, cuRAND не нужен.
* **cuSOLVER** — шима нет. NVIDIA-ная `cusolver64_11.dll` загружается, `cusolverDnCreate`
  возвращает 0 (handle создаётся), но реальные операции опираются на отсутствующие функции
  cuBLAS (dgemm и т.п.) — см. torch.linalg в 2.9.
* **NPP** — шима нет; `nppc64_11.dll` грузится (present-but-unshimmed), функции упадут при
  вызове (не тестировались поштучно — область целиком отсутствует).
* **NCCL** — `LoadLibrary("nccl.dll")` = 126 (не найден).
* **TensorRT** — `LoadLibrary("nvinfer.dll")` = 126.
* **cuDNN-frontend** — DLL не существует (header-only); backend-API (`cudnnBackend*`) в
  `cudnn64_*.dll` — стабы.

### 2.9 Torch-интеграция

Файл `t_torch.py`, по одной секции на процесс (падение одной не убивает остальные).
Логи: `logs\batch_torch_*.txt`, `logs\run_python_*.txt`.

* `info`: torch 2.7.1+cu118, device «AMD Radeon RX 5700 XT [ZLUDA]», cc 8.6, cudnn version
  91301, `cudnn.enabled=True`, allocator и `synchronize` работают.
* `conv`: conv2d fwd 9.4e-5, grouped 4.3e-6, backward 1e-6, max_pool2d/adaptive_avg_pool2d
  точно, conv_transpose2d 1.1e-5 — всё OK. Отдельный пробник «cuDNN вкл/выкл» не завершился
  (TIMEOUT, `run_python_conv_path.txt`), поэтому вопрос «идёт ли torch через cuDNN» оставлен
  открытым; важно, что прямой legacy-API cuDNN при этом падает (2.5).
* `fft`: **FAIL** — `RuntimeError: cuFFT error: CUFFT_NOT_SUPPORTED` на `torch.fft.fft2`
  (детали и что уже исключено — в 2.6).
* `sparse`: COO — **FAIL** на `cusparseSetStream` (10), CSR — **FAIL** на `cusparseCreateCsr`
  (10); `to_dense` — OK (чистый ATen).
* `linalg`: `solve` — **FAIL** (`cusolverDnSgetrs` → `CUSOLVER_STATUS_INTERNAL_ERROR`),
  `inv` — **FAIL** (`cublasSgetrsBatched` → 15), `svd` — OK (6.5e-5), `cholesky` — OK (4.8e-7).
  То есть cuSOLVER грузится и даже создаёт handle, но фактические solve/inv упираются в
  отсутствующие/неподдержанные cuBLAS-функции.
* `sdpa`: **FAIL/CRASH**. При включённом flash-пути — `CUDA error: unspecified launch failure`.
  При переключении на math/mem_efficient torch уходит в `_scaled_dot_product_cudnn_attention` →
  `_cudnn_attention_forward` и падает с Rust panic в `zluda_dnn` (`impl.rs:381`,
  `cudnnGetLastErrorString` = `todo!()`) → abort процесса. Стек:
  `run_python_sdpa_backends.txt`. Это значит, что SDPA-путь torch использует cuDNN attention,
  а он в шиме не реализован и «падает громко».
* `autocast`: fp16 matmul — **OK**: относительная ошибка по норме Фробениуса 3.6e-4
  (`maxabs=0.013` при норме эталона 518.8). Первичная оценка «0.258» была артефактом метрики
  «по элементу» на почти нулевых выходах — в документе оставлена корректная метрика.
  bf16 autocast — OK.
* `graphs`: `torch.cuda.CUDAGraph` — **FAIL**: `RuntimeError: CUDA error: operation not supported`
  (801), хотя «сырой» runtime-API графов (`cudaStreamBeginCapture`/`cudaGraphInstantiate`/
  `cudaGraphLaunch`, см. 2.1) работает. Значит torch зовёт что-то из графового API, чего в шиме
  нет (вероятно `cudaGraphInstantiateWithFlags`/`cudaGraphUpload`/`cudaStreamGetCaptureInfo`).
* `pinned_streams`: pinned round-trip (maxabs 0), 2 стрима (relerr 0), события — OK.
* `rand`: `torch.rand` (mean 0.4935) и `torch.randn` (mean 0.0082, std 0.9569) — OK;
  **`torch.randint` зависает** (процесс не завершился за 180 с; см. `run_python_rand.txt`).
* `mem`: аллокация 256 MB, `memory_allocated`, `synchronize` — OK.

---

## 3. Топ-10 пробелов по влиянию

1. **cuBLASLt f16 отдаёт SUCCESS с мусором.** Это путь vLLM/transformers/TGI. Ошибки нет,
   значит приложение не сможет ни заметить, ни откатиться. Плюс `cublasLtGetVersion` —
   `todo!()`/abort, а его зовут при инициализации.
2. **cuDNN convolution через штатный API неработоспособен и падает AV.** Прямые приложения
   (C++ inference, TensorRT-подобные пайплайны, свои C++ обвязки) получат access violation в
   `cudnnGetConvolutionForwardWorkspaceSize`, а не ошибку. При этом `cudnnGetConvolutionForwardAlgorithm_v7`
   отдаёт мусорные algo — это ломает и любой fallback-код.
3. **cuSPARSE: нет CSR и SpMV, `cusparseSdense2csr`/`cusparseScsrmv` не экспортируются.**
   Процесс, слинкованный с cuSPARSE 11.8, не стартует (`0xC0000139`); GNN/sparse-attention
   невозможны, кроме COO×dense SpMM.
4. **Torch-поверхность рассыпается сразу в нескольких местах:** `torch.fft` →
   `CUFFT_NOT_SUPPORTED`, `torch.cuda.CUDAGraph` → `operation not supported`,
   `torch.sparse.mm` → `cusparseSetStream`/`cusparseCreateCsr`, `torch.randint` → зависание,
   SDPA → launch failure/panic в cuDNN-attention. Матмул, свёртки, attention-через-matmul,
   аллокатор и стримы при этом работают — то есть «оторваны» именно библиотечные ветки.
5. **`cublasSetMathMode` поддерживает только DEFAULT; TENSOR_OP_MATH/PEDANTIC/
   DISALLOW_REDUCED_PRECISION → NOT_SUPPORTED, а TF32 молча не сохраняется.** Из-за этого
   torch падает на `allow_fp16_reduced_precision_reduction=True`; любой код, который
   настраивает math mode, обязан иметь fallback.
6. **JIT-краши в «реальных» экспортах: `cudnnGetCudartVersion`, `cudnnGetMaxDeviceVersion`,
   `cublasLtGetVersion`** — не ошибка, а Rust panic → abort процесса. Достаточно одной
   диагностической печати версии при старте.
7. **`cudaMallocManaged`/`cudaMallocAsync`/memory pools/VMM отсутствуют (801).** Любой код,
   использующий unified memory или асинхронный аллокатор (современные inference-серверы,
   PyTorch-плагины), должен иметь пул на `cudaMalloc`.
8. **Texture/surface на массивах недоступны** (`cudaMemcpy*ToArray` и
   `cudaCreateSurfaceObject` = 801). Графика, видео-интероп, части научных библиотек.
   Linear-texture работает.
9. **cuBLAS: dgemm/gemv/ger/batched-по-указателям отсутствуют.** Научный код на fp64 и
   классический BLAS-код (LAPACK-подобный) не пойдут; fp32- и fp16/bf16-GEMM — идут.
10. **Отсутствие cuRAND/cuSOLVER/NPP/NCCL/TensorRT** (cuRAND вообще не инициализируется,
    cuSOLVER грузится, но опирается на отсутствующий dgemm). Для дистрибуции это значит:
    NVML/NVAPI-часть тоже ограничена (NVAPI: `Initialization("Library check not implemented
    for nvapi")` в `cuda_check`), а многокарточные и TensorRT-сценарии — вне игры.

---

## 4. Проверки, которые надо добавить в регрессионный набор

1. `cublasSetMathMode` для всех `cublasMath_t` + `cublasGetMathMode` после каждого set (ловить «приняли, но не сохранили»).
2. `cublasLtMatmul` f16 и f32 с проверкой **числа**, а не только статуса (сейчас f16 даёт SUCCESS+мусор).
3. `cublasLtGetVersion` и `cudnnGetCudartVersion`/`cudnnGetMaxDeviceVersion` — вызов в отдельном процессе с ожиданием «не abort».
4. `cudnnGetConvolutionForwardAlgorithm_v7` — проверять, что каждый `algo` ∈ 0..7 и `status` — валидный enum.
5. Полный cuDNN conv-цикл (heuristic → workspace → forward) на 4 формах + NHWC + grouped, с численной сверкой.
6. `cudnnConvolutionBackwardData/Filter` — численная сверка с CPU (сейчас даже не доходит до вызова).
7. `cufftPlanMany` rank=2/3 со strides и `idist` (именно этот путь зовёт `torch.fft`).
8. `cufftExecC2R` с планом `CUFFT_R2C` — сейчас `INVALID_PLAN`.
9. `cudaMemcpyToArray`/`cudaMemcpy2DToArray` + texture/surface на массиве.
10. `cudaMemset2D` (сейчас 801) и `cudaHostRegister`.
11. `cudaMallocManaged`, `cudaMallocAsync`, `cudaMemPoolCreate`, `cuMemCreate` (VMM).
12. `cudaLaunchCooperativeKernel` (сейчас 801 вместо ожидаемого класса ошибки).
13. `cusparseCreateCsr` + `cusparseSpMV` и наличие экспортов `cusparseSdense2csr`/`cusparseScsrmv` (ловить `0xC0000139` на старте).
14. `cuGraphCreate`+`cuGraphAddKernelNode` (driver graphs) — сейчас 801.
15. Мультипоточность: 4 потока × свои стримы + события (сейчас проходит; держать как защиту от регрессий).
16. Warp intrinsics `__match_any_sync`/`__ballot_sync` и `atomicAdd(double)` — сейчас проходят, дёшево держать.
17. `cuModuleLoadData` с PTX разных версий (9.x и ниже) — JIT-путь драйвера.
18. `torch.fft.fft2`, `torch.sparse.mm` (COO и CSR), `torch.linalg.solve/svd/cholesky`, `torch.cuda.CUDAGraph`, `torch.rand` — smoke-набор «фреймворк жив».

---

## Приложение. Методика классификации шимов

Вместо того чтобы угадывать по исходникам, экспорты каждого шима были сняты `link /dump /exports`
и сгруппированы по RVA (`src\dump_exports.cmd`, `src\group_exports.ps1`,
`logs\exports_*.txt`, `logs\exports_grouped.txt`). Логика простая: у заглушек всех
нереализованных функций **один и тот же RVA** (адрес общего `return NOT_SUPPORTED`), у реальных
реализаций — уникальные. Так получены точные списки:

* cuBLAS: реальных 15 + 4 always-succeed; остальные **511** — один стаб.
* cuBLASLt: реальных 13, стаб — 27.
* cuFFT: реальных ~30, стаб — 28 (`cufftXt*`).
* cuSPARSE: реальных 10 (Create/Destroy, ConstCoo/DnMat, SpMM×3, GetMat*), стаб — 432.
* cuDNN8: реальных 40 (create/destroy версий/get-функции, tensor/filter/conv descriptors,
  conv fwd/bwd, dropout-descriptor), стаб — 225. Из «реальных» три — `unimplemented!()`/
  `todo!()` (см. 2.5).
* nvcuda: `cuGraph*` и большая часть экзотики — общий стаб `device_get_something`;
  runtime-API (`cuda*`) реализован отдельно и в основном живой.

## Приложение. Файлы тестов

| Файл | Что покрывает |
|---|---|
| `src\common.h` | общий harness: `[RESULT]`, сверка с double, ошибки |
| `src\t_runtime.cu` | runtime API (17 тестов) |
| `src\t_driver.cu` | driver API + PTX JIT (`kern.ptx`) |
| `src\t_blas.cu` | cuBLAS (12 тестов) |
| `src\t_blaslt.cu` | cuBLASLt f32/f16/version |
| `src\t_dnn.cu` | cuDNN 8/9 через GetProcAddress (ABI объявлен вручную) |
| `src\t_fft.cu` | cuFFT (8 тестов + rank-2 planMany) |
| `src\t_sparse.cu` | cuSPARSE + symbol probe |
| `src\t_absent.cu` | cuRAND/cuSOLVER/NPP/NCCL/TRT/cudnn-frontend |
| `t_torch.py` | torch-секции |
| `src\build.cmd` | сборка PTX-only (CUDA 13.2 nvcc) |
| `src\run_tests.ps1` | прогон одного теста на процесс, логи в файлы (без пайпов) |

