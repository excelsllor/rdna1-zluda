# План интеграции собственного HIP-ядра GEMV (M == 1) в `zluda_blas`

Статус: **research + каркас**. Исходники репозитория не менялись; всё, что ниже, — либо
описание существующего кода (с номерами строк), либо готовые вставки для координатора.
Ядро и артефакт `.hsaco` **проверены на живой GPU** (RX 5700 XT, gfx1010): собраны,
загружены через `hipModuleLoadData`, запущены и сверены с эталоном. Замеры — §11.

Целевая выгода: fp16/bf16 GEMV при `M == 1` (N=K=4096) сейчас идёт через
`rocblas_gemm_ex` и даёт ≈25 ГБ/с; наше ядро на том же железе даёт **336–382 ГБ/с**
(75–85 % от 448 ГБ/с). fp32 через `rocblas_sgemv` — 236 ГБ/с, наше ядро — 372 ГБ/с.

---

## 0. Что делать (порядок работ)

| Шаг | Действие | Файлы | Риск |
|---|---|---|---|
| 1 | Собрать `gemv_m1_gfx1010.hsaco`, положить в `zluda_blas/hsaco/` | новый каталог + `tools/build-gemv-hsaco.cmd` | нет (артефакт уже собран, см. §12) |
| 2 | Добавить `zluda_blas/src/gemv.rs` (загрузка модуля + запуск) | новый файл | низкий |
| 3 | `mod gemv;` + 2 записи в vtable (`rocblas_get_stream`, `rocblas_get_pointer_mode`) в `lib.rs` | `lib.rs:35`, `lib.rs:140-161` | низкий |
| 4 | `try_gemv_m1()` + вызов из `gemm_ex` (`impl.rs:279-326`) | `impl.rs` | средний (основной путь) |
| 5 | (опционально) перехват `sgemv_v2` (fp32) и `gemm_v2` (fp32, m==1) | `impl.rs:175-251` | низкий |
| 6 | `build-fast.cmd`, **скопировать версионированные DLL**, прогнать чек-лист §9 | — | — |

Шаги 1–4 дают всю заявленную выгоду (fp16/bf16). Шаг 5 — +25–58 % на fp32-матвеке,
делать только после того, как шаг 4 принят.

**Дифф-футпринт:** 1 новый файл `zluda_blas/src/gemv.rs` (~200 строк), каталог
`zluda_blas/hsaco/` (`.hip` + `.hsaco`), 1 новый скрипт `tools/build-gemv-hsaco.cmd`,
правки в `lib.rs` (+3 строки) и `impl.rs` (+~110 строк, одна ветка в `gemm_ex`).
`Cargo.toml` менять **не нужно**: `hip_runtime-sys` и `rocblas-sys` уже в зависимостях
`zluda_blas` (`zluda_blas/Cargo.toml:11-12`), новых экспортов DLL нет.

---

## 1. Факты о кодовой базе (на что опираемся)

### 1.1 `zluda_blas/src/impl.rs`

| Что | Строки | Детали |
|---|---|---|
| `rocblas()` | 10–15 | `static LOCK: OnceLock<Result<RocblasVtable, rocblas_error>>` — **эталон синглтона в этом крейте** |
| `Handle` | 17–23 | `#[repr(C)] { blas_lt: usize, blas_lt_library: Library, rocm_handle: rocblas_handle }` — **stream и pointer mode внутри не хранятся** |
| `create_v2` | 69–92 | создаёт вложенный blasLt-хэндл и `rocblas_create_handle` |
| `sgemv_v2` | 220–251 | сейчас безусловный форвард в `rocblas_sgemv` |
| `set_pointer_mode_v2` | 253–258 | форвард в `rocblas_set_pointer_mode` (значение живёт в rocBLAS-хэндле) |
| `set_stream_v2` | 260–262 | форвард в `rocblas_set_stream` (idem) |
| `gemm_ex` | 279–326 | `unsafe fn`, возвращает `rocblas_status`; `C` передаётся и как C, и как D; `algo` берётся из аргумента, `solution_index=0`, `flags=0` |
| `hgemm` | 328–360 | fp16-обёртка `rocblas_hgemm` |
| `gemm_batched_ex` / `gemm_strided_batched_ex` | 362–469 | batch-пути |

Ключевое: `impl::gemm_ex` уже получает **сконвертированные** типы (`rocblas_operation`,
`rocblas_datatype`), т.е. сравнивать надо с `rocblas_*`, а не с `cudaDataType`.

### 1.2 `zluda_blas/src/lib.rs`

* `implemented! <= [...]` (строки 49–66): `cublasGemmEx`, `cublasGemmStridedBatchedEx`,
  `cublasSgemm_v2`, `cublasSgemv_v2`, `cublasHgemm` **уже экспортируются** — новых
  экспортов добавлять не нужно.
* Макрос `cuda_macros::cublas_normalize_fn!` отрезает префикс `cublas` и переводит
  `GemmEx` → `gemm_ex`, `Sgemv_v2` → `sgemv_v2` (camel → snake). Поэтому перехват
  делается в `impl::gemm_ex` / `impl::sgemv_v2`, а не в отдельной обёртке.
* vtable (140–161): **`rocblas_get_stream` и `rocblas_get_pointer_mode` отсутствуют**.
  В `ext/rocblas-sys` они есть (`lib.rs:517`, `lib.rs:535`), и `rocblas.dll` их
  экспортирует (проверено `llvm-objdump -p`: RVA `0x830ea0` и `0x8301a0`). => добавляем
  две строки в список vtable.
* `rocblas_get_math_mode` в vtable **есть** — пригодится, если захотим уважать
  `CUBLAS_PEDANTIC_MATH` (§10).

### 1.3 Конверсии типов

* `cublasOperation_t → rocblas_operation`: `zluda_common/src/lib.rs:508-523`
  (`OP_N → rocblas_operation_none`, `OP_T → …_transpose`, `OP_C → …_conjugate_transpose`).
* `cudaDataType → rocblas_datatype`: `zluda_common/src/lib.rs:541-565`
  (`CUDA_R_16F → f16_r(150)`, `CUDA_R_16BF → bf16_r(168)`, `CUDA_R_32F → f32_r(151)`; комплексные и i8 тоже есть).
* `cublasComputeType_t → rocblas_datatype`: `zluda_common/src/lib.rs:580-591` —
  **принимаются только `COMPUTE_16F/32F/64F`**, остальные (`32F_FAST_16F` и т.п.)
  дают `CUBLAS_STATUS_NOT_SUPPORTED` ещё до нашего кода. Для нас это значит:
  в `gemm_ex` `compute_type` может быть только `f16_r | f32_r | f64_r`.
* `cublasGemmAlgo_t` всегда мапится в `rocblas_gemm_algo_standard`
  (`zluda_common/src/lib.rs:593-599`) — различать «явный algo» невозможно и не нужно.

### 1.4 HIP в этом проекте

* `ext/hip_runtime-sys` — сырые биндинги, `link(name = "amdhip64_7", kind = "raw-dylib")`.
* `ext/hip_runtime-sys/build.rs` добавляет `cargo:rustc-link-arg=/DELAYLOAD:amdhip64_7.dll`
  — **жёсткого импорта нет**, таблица импорта `cublas.dll`/`nvcuda.dll` чистая
  (проверено `llvm-objdump -p`: только system-DLL). Значит, вызовы HIP из `cublas.dll`
  разрешаются при первом обращении по **уже загруженному** в процесс `amdhip64_7.dll`:
  его импортирует `rocblas.dll` (`llvm-objdump -p rocblas.dll` → `DLL Name: amdhip64_7.dll`),
  а `rocblas.dll` загружается в `rocblas()` при `cublasCreate_v2`. К моменту первого
  `gemm_ex` HIP гарантированно в процессе.
* Нужные функции (все есть, проверил по файлу):

| Функция | Строка в `ext/hip_runtime-sys/src/lib.rs` | Сигнатура (сокращённо) |
|---|---|---|
| `hipModuleLoadData` | 9563 | `(module: *mut hipModule_t, image: *const c_void) -> hipError_t` |
| `hipModuleGetFunction` | 9486 | `(function: *mut hipFunction_t, module: hipModule_t, kname: *const c_char) -> hipError_t` |
| `hipModuleLaunchKernel` | 9724 | `(f, gx, gy, gz, bx, by, bz, shared: u32, stream: hipStream_t, kernelParams: *mut *mut c_void, extra: *mut *mut c_void) -> hipError_t` |
| `hipGetDevice` | 5097 | `(deviceId: *mut c_int) -> hipError_t` |
| `hipModuleUnload` | 9473 | `(module) -> hipError_t` |

  `hipError_t = Result<(), hipErrorCode_t>` (строка 14113) — работает `?`, `is_err()`,
  `{:?}`. `hipStream_t` — уже импортируется в `impl.rs:2`.

* Готовый пример загрузки hsaco **в проекте есть**: `ptx/src/test/spirv_run/mod.rs:1620-1661`
  (`hipModuleLoadData` → `hipModuleGetFunction` → `hipModuleLaunchKernel` c массивом
  `&inp_b, &out_b`), и `zluda/src/impl/module.rs:282` (загрузка скомпилированного ELF).
  Плюс `zluda/src/impl/function.rs:107,124` — как передаются аргументы ядра.
* Хардкода `include_bytes!` для готового бинаря в проекте пока нет; ближайший
  прецедент — `ptx/src/pass/mod.rs:37-42`:

  ```rust
  static ZLUDA_PTX_IMPL: &'static [u8] = include_bytes!("../../lib/zluda_ptx_impl.bc");
  ```

  и сам `.bc` **закоммичен** (`git ls-files ptx/lib` → `zluda_ptx_impl.bc`). Делаем так же.
* `zluda_precompile`/`kernel_metadata` — про PTX/ELF ZLUDA, к нашей задаче не относятся.

---

## 2. Точка перехвата

### 2.1 Решение: `impl::gemm_ex` (основное), `impl::sgemv_v2` (fp32), `impl::gemm_v2` (опционально)

* **`gemm_ex` — обязателен.** Именно туда приходит fp16/bf16-матвек (`M=1`), и именно
  там сейчас теряются 94 % пропускной способности (25 ГБ/с).
* **`sgemv_v2`** — отдельный уровень-2 путь для fp32 (`torch.mv`, `w @ vec`). Сейчас
  безусловный форвард в `rocblas_sgemv` = 236 ГБ/с. Наше ядро даёт 372 ГБ/с. Это
  **не** «M==1»: у `gemv` при `trans == T` размерность сокращения — `m`, а длина
  выхода — `n`. Условия другие, см. §2.4.
* **`gemm_v2` (cublasSgemm, fp32, `m == 1`)** — опционально: тот же расклад, что у
  `gemm_ex`, но `alpha/beta` уже `*const f32`. Дешёвая добавка (10 строк), даёт
  +50 % на fp32-линейном слое с `M=1`.
* **`hgemm` (cublasHgemm)** — опционально; `alpha/beta` там `__half`, поддержку
  скаляров в f16 придётся добавлять отдельно — **не в v1**.
* **Не трогаем:** `gemm_batched_ex`, `gemm_strided_batched_ex` (batch > 1),
  `cublasLtMatmul` (это `zluda_blaslt`, другая тема).

### 2.2 Почему не в `gemm_v2` как основном

`cublasSgemm` — fp32, а болит fp16/bf16 (`gemm_ex`). Плюс у `gemm_v2` нет выбора
`compute_type`, т.е. меньше контроля.

### 2.3 Условия срабатывания для `gemm_ex` (псевдокод)

```rust
// C(1 x n) = alpha * A(1 x k) * B(k x n) + beta * C(1 x n), всё column-major.
fn try_gemv_m1(handle, transa, transb, m, n, k, alpha, a, a_type, lda,
               b, b_type, ldb, beta, c, c_type, ldc, compute_type) -> Option<rocblas_status>
{
    if !gemv::enabled()                       { return None; }   // ZLUDA_GEMV_M1=0
    if m != 1 || n <= 0 || k <= 0             { return None; }   // не матвек / пустой
    if alpha.is_null() || b.is_null() || c.is_null() { return None; }
    if ldc < 1                                { return None; }

    // 1) dtype: только «простые» и только одинаковые A/B/C
    let dtype = gemv::dtype_from_rocblas(a_type)?;               // f16 | bf16 | f32
    if b_type != a_type || c_type != a_type   { return None; }

    // 2) аккумулятор строго fp32 (для COMPUTE_16F alpha имеет тип __half — не в v1)
    if compute_type != rocblas_datatype_f32_r { return None; }

    // 3) раскладка A (вектор x): только непрерывный x[0..k)
    let a_ok = (transa == rocblas_operation_none      && lda == k)
            || (transa == rocblas_operation_transpose && lda >= k);
    if !a_ok                                   { return None; }

    // 4) раскладка B: k x n column-major; строка j = b[j*ldb .. j*ldb+k) — непрерывна.
    //    transb == T даёт ДРУГОЙ паттерн (шаг ldb вдоль j) => fallback.
    if transb != rocblas_operation_none        { return None; }

    // 5) выравнивание под 16-байтовые вектора
    let vw = dtype.vector_width();               // f16/bf16: 8, f32: 4
    if k % vw != 0 || ldb % vw != 0            { return None; }
    if (a as usize) % 16 != 0 || (b as usize) % 16 != 0 { return None; }

    // 6) pointer mode: в v1 только HOST (у нас alpha/beta читаются как f32 на CPU)
    if rocblas_get_pointer_mode(handle, &mut mode) != host { return None; }

    // 7) stream — тот же, что у rocBLAS
    let stream = rocblas_get_stream(handle)?;

    // 8) запуск
    let alpha = *(alpha as *const f32);
    let beta  = if beta.is_null() { 0.0 } else { *(beta as *const f32) };
    gemv::launch(stream, dtype, b, a, c, n, k, ldb, ldc, alpha, beta)?;  // Err => fallback
    Some(Ok(()))
}
```

Таблица решений:

| Вход | Что делаем |
|---|---|
| `m == 1`, A/B/C = f16 или bf16 или f32, `transa ∈ {N(lda==k), T}`, `transb == N`, `compute=f32`, host alpha/beta, `k%8==0`, `ldb%8==0`, 16B-выравнивание | **наше ядро** |
| `m >= 2` (в т.ч. «skinny» 2..32) | rocBLAS (кандидат на отдельное ядро позже) |
| `transb == T` | rocBLAS |
| `lda != k` при `transa == N` (x со страйдом) | rocBLAS |
| `ldb%8 != 0` / невыровненные указатели | rocBLAS |
| `compute_type == 16F` (alpha = `__half`) | rocBLAS |
| pointer mode = DEVICE | rocBLAS |
| `k % 8 != 0` (например K=1000) | rocBLAS |
| ошибка загрузки модуля / запуска | rocBLAS + один лог в stderr |

### 2.4 Условия для `sgemv_v2` (fp32, уровень 2)

`cublasSgemv(trans, m, n, alpha, A, lda, x, incx, beta, y, incy)`:

* `trans == CUBLAS_OP_T` (→ `rocblas_operation_transpose`): `y(n) = alpha·Aᵀx + beta·y`,
  `A` — `m×n` column-major, элемент `(i,j)` = `a[i + j·lda]`. Колонка `j` — это строка
  весов, непрерывная, длина `m`. Ровно наш kernel: `w = a`, `k = m`, `ldw = lda`,
  `n_out = n`.
* `trans == CUBLAS_OP_N` при `m == 1` — это скалярное произведение со страйдом `lda`
  (один выходной элемент), выгоды нет → **fallback**.
* Дополнительно требуем: `incx == 1 && incy == 1`, `lda % 4 == 0`, `(a as usize) % 16 == 0`,
  pointer mode HOST, `m > 0 && n > 0`.
* `alpha/beta` — `*const f32`, читаем напрямую.

### 2.5 batch

`gemm_batched_ex` / `gemm_strided_batched_ex` при `batch_count == 1` формально
эквивалентны обычному gemm, но в v1 их **не трогаем** (нулевой риск, выгода только
у приложений, которые зовут batched-вариант с batch=1).

---

## 3. Как загрузить и запустить своё ядро из Rust

### 3.1 Жизненный цикл

```
include_bytes!("../hsaco/gemv_m1_gfx1010.hsaco")   // &'static [u8]
    → OnceLock<Option<GemvModule>>                   // один раз на процесс
        → hipModuleLoadData(&mut module, image)      // парсит ELF, привязывает к текущему device
        → hipModuleGetFunction(&mut f, module, c"gemv_m1_f16")   // x3 (f16/bf16/f32)
    → на каждый вызов: hipModuleLaunchKernel(f, grid=n, block=256, stream, args)
```

* Модуль **не выгружаем** (`hipModuleUnload` не зовём): функций на процесс три, они
  живут до выхода. Это же снимает риск «выгрузили модуль, а `hipFunction_t` ещё в работе».
* `hipModuleLoadData` требует, чтобы в текущем потоке был инициализирован HIP-контекст.
  К моменту `gemm_ex` приложение уже работает с GPU (иначе не дошло бы до cuBLAS), но
  на «свежем» рабочем потоке безопаснее сначала дёрнуть `hipGetDevice(&mut dev)` —
  он поднимает runtime на этом потоке. Это одна дешёвая call'а, делаем её внутри
  `GemvModule::load()`; на каждый вызов — не делаем.
* Ошибка загрузки (= не тот gfx, битый hsaco, нет контекста) **кэшируется как `None`**:
  дальше все вызовы идут в rocBLAS без повторных попыток.

### 3.2 Stream

В `Handle` (§1.1) stream не хранится — он живёт в rocBLAS-хэндле, куда его положил
`cublasSetStream_v2` (→ `rocblas_set_stream`). Значит, единственный корректный способ
получить «тот самый» stream — `rocblas_get_stream(handle.rocm_handle, &mut stream)`.
Возвращаемый `hipStream_t` (в т.ч. `NULL` = default stream) годится для
`hipModuleLaunchKernel` как есть.

**Альтернатива, которую использовать не надо:** добавить поле в `Handle`. Он
`#[repr(C)]` и совместим по первому полю с `zluda_blaslt::BlasHandle`
(`zluda_blaslt/src/impl.rs:134-138`). Формально добавление поля в конец не ломает
чтение первого поля, но это ABI-правка ради данных, которые и так доступны за одну
call'у. Не трогаем.

### 3.3 Аргументы ядра

`hipModuleLaunchKernel` ждёт `kernelParams: *mut *mut c_void`, где **каждый элемент —
адрес значения аргумента**, а не само значение (см. `ptx/src/test/spirv_run/mod.rs:1641-1657`:
`let mut args = [&inp_b, &out_b];`). Порядок и типы должны **точно** совпадать с
сигнатурой C++-ядра:

```c
gemv_m1_f16(const _Float16* w, const _Float16* x, _Float16* y,
            int k, int ldw, int inc_y, float alpha, float beta, int has_beta)
```

Ошибка в количестве/типе аргументов не диагностируется драйвером — ядро просто
прочитает мусор (в моём первом прогоне лишний `int n` сдвинул все аргументы и дал
«0 ГБ/с ошибки» и `relerr=1.0` вместо падения). Поэтому: одна сигнатура, один
`launch()`, и smoke-тест на маленьких числах (§9).

### 3.4 Ошибки

* `hipModuleLoadData`/`hipModuleGetFunction` вернули ошибку → `None` (навсегда) +
  один `eprintln!`. Приложение не замечает.
* `hipModuleLaunchKernel` вернул ошибку → один лог, `Err(())` → немедленный fallback
  в rocBLAS на этом же вызове. Это безопасно: неудачный запуск ничего не записал
  (кроме патологического случая частичного выполнения, см. §10 — риск с `beta != 0`).
* Ошибки rocBLAS-геттеров (`rocblas_get_stream`/`get_pointer_mode`) → `None`, fallback.
* **Не** возвращаем `CUBLAS_STATUS_INTERNAL_ERROR` наружу: пользователь не должен
  видеть ошибку из-за нашего оптимизационного пути.

---

## 4. Кэширование

Один `OnceLock<Option<GemvModule>>` на процесс — тот же паттерн, что `rocblas()` в
`impl.rs:10-15` и `Mutex<HashMap<...>>` в `zluda_blaslt/src/impl.rs:24-37`.

Почему этого достаточно:

* `gemv_m1_gfx1010.hsaco` — 9.8 КБ, три функции, загрузка ~1–3 мс один раз;
* на каждый вызов не тратится ни `hipMalloc`, ни синхронизация;
* per-call overhead — только `rocblas_get_stream` + `rocblas_get_pointer_mode`
  (две виртуальные call'ы в rocblas.dll) + `hipModuleLaunchKernel`.

Ограничение: модуль привязан к устройству, которое было текущим при первой загрузке.
На мульти-GPU приложение со сменой устройства `hipModuleLaunchKernel` вернёт ошибку →
fallback (залогируем один раз). Если это станет проблемой — `OnceLock<Mutex<HashMap<i32, Option<GemvModule>>>>`
по `hipGetDevice()`, но это уже не v1.

---

## 5. alpha/beta и pointer mode

`cublasSetPointerMode_v2` (реализован, `impl.rs:253-258`) форвардит в
`rocblas_set_pointer_mode`, т.е. режим хранится в rocBLAS-хэндле и читается обратно
через `rocblas_get_pointer_mode`. Никакого собственного состояния заводить не нужно.

Тип `alpha`/`beta` в `cublasGemmEx` определяется `computeType` (для `COMPUTE_32F` —
`float`), а не типом A/B. Мы допускаем только `COMPUTE_32F`, поэтому читаем как `f32`.

Решения:

| pointer mode | v1 |
|---|---|
| `CUBLAS_POINTER_MODE_HOST` (по умолчанию у всех фреймворков) | читаем `*(alpha as *const f32)` на CPU, передаём в ядро параметром |
| `CUBLAS_POINTER_MODE_DEVICE` | **fallback в rocBLAS** |

`beta == 0` обрабатывается в ядре флагом `has_beta`: при `beta == 0` мы **не читаем**
`y` (иначе можно поймать NaN/мусор из неинициализированной памяти — классический баг).
Хост выставляет `has_beta = (beta != 0.0) as i32`.

Если позже понадобится DEVICE-режим: добавить в ядро ветку «читать `alpha`/`beta` из
указателей» (два `int`-флага или отдельные точки входа `gemv_m1_f16_dev`) и передавать
указатели вместо значений. Ядро к этому готово (все параметры — обычные аргументы).

---

## 6. Код каркаса

### 6.1 Новый файл `zluda_blas/src/gemv.rs`

```rust
//! Fast path for CUDA GEMV with M == 1 (and level-2 gemv): our own HIP kernel
//! instead of rocBLAS' generic path.
//!
//! The kernel artifact is built out-of-band (see tools/build-gemv-hsaco.cmd) and
//! embedded into cublas.dll, exactly like ptx/lib/zluda_ptx_impl.bc is embedded
//! in the ptx crate (ptx/src/pass/mod.rs:37).
//!
//! All "does this call qualify" checks live in impl.rs; this module only owns the
//! module/function cache and the launch.

use hip_runtime_sys::{
    hipFunction_t, hipModuleGetFunction, hipModuleLoadData, hipModuleLaunchKernel, hipModule_t,
    hipStream_t,
};
use rocblas_sys::rocblas_datatype;
use std::ffi::{c_void, CStr};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

/// `zluda_blas/hsaco/gemv_m1_gfx1010.hsaco` (gfx1010 = RDNA1, RX 5700/5700 XT).
const HSACO: &[u8] = include_bytes!("../hsaco/gemv_m1_gfx1010.hsaco");

const KERNEL_F16: &CStr = c"gemv_m1_f16";
const KERNEL_BF16: &CStr = c"gemv_m1_bf16";
const KERNEL_F32: &CStr = c"gemv_m1_f32";

/// Ровно столько потоков в workgroup зашито в ядро (`#define BLOCK 256`).
const BLOCK: u32 = 256;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Dtype {
    F16,
    Bf16,
    F32,
}

impl Dtype {
    /// Сколько элементов помещается в 16-байтовый вектор (требование ядра).
    pub(crate) fn vector_width(self) -> i32 {
        match self {
            Dtype::F32 => 4,
            Dtype::F16 | Dtype::Bf16 => 8,
        }
    }

    fn kernel_name(self) -> &'static CStr {
        match self {
            Dtype::F16 => KERNEL_F16,
            Dtype::Bf16 => KERNEL_BF16,
            Dtype::F32 => KERNEL_F32,
        }
    }
}

/// `rocblas_datatype` -> наш dtype. `None` = не наш случай (fallback в rocBLAS).
pub(crate) fn dtype_from_rocblas(dtype: rocblas_datatype) -> Option<Dtype> {
    match dtype {
        rocblas_datatype::rocblas_datatype_f16_r => Some(Dtype::F16),
        rocblas_datatype::rocblas_datatype_bf16_r => Some(Dtype::Bf16),
        rocblas_datatype::rocblas_datatype_f32_r => Some(Dtype::F32),
        _ => None,
    }
}

/// `ZLUDA_GEMV_M1=0` (или `false`) — полностью выключить fast path без пересборки.
pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("ZLUDA_GEMV_M1") {
        Ok(v) => v != "0" && !v.eq_ignore_ascii_case("false"),
        Err(_) => true,
    })
}

/// `ZLUDA_GEMV_TRACE=1` — печатать по строке на каждый перехваченный вызов.
pub(crate) fn trace() -> bool {
    static TRACE: OnceLock<bool> = OnceLock::new();
    *TRACE.get_or_init(|| std::env::var("ZLUDA_GEMV_TRACE").is_ok())
}

struct GemvModule {
    // Держим модуль живым: hipModuleUnload освободил бы и функции.
    _module: hipModule_t,
    f16: hipFunction_t,
    bf16: hipFunction_t,
    f32: hipFunction_t,
}

// Отдельных `unsafe impl Send/Sync` не нужно: hipModule_t/hipFunction_t уже
// Send+Sync (ext/hip_runtime-sys/src/lib.rs:14121-14124), поэтому `OnceLock`
// с этим типом компилируется как есть.

impl GemvModule {
    unsafe fn load() -> Option<GemvModule> {
        // Итерация по ядру без пересборки DLL: ZLUDA_GEMV_HSACO=<путь к .hsaco>.
        let image: &'static [u8] = match std::env::var("ZLUDA_GEMV_HSACO") {
            Ok(path) => match std::fs::read(&path) {
                Ok(bytes) => &*Box::leak(bytes.into_boxed_slice()),
                Err(err) => {
                    eprintln!("zluda: gemv: cannot read ZLUDA_GEMV_HSACO={path}: {err}");
                    return None;
                }
            },
            Err(_) => HSACO,
        };

        // Поднимаем HIP runtime на этом потоке (иначе hipModuleLoadData может
        // вернуть hipErrorNotInitialized на «свежем» рабочем потоке).
        let mut device: i32 = 0;
        if let Err(err) = hip_runtime_sys::hipGetDevice(&mut device) {
            eprintln!("zluda: gemv: hipGetDevice failed ({err:?}); fast path disabled");
            return None;
        }

        let mut module = hipModule_t(ptr::null_mut());
        if let Err(err) = hipModuleLoadData(&mut module, image.as_ptr().cast()) {
            // Не тот gfx, битый/устаревший hsaco, нет контекста.
            eprintln!(
                "zluda: gemv: hipModuleLoadData failed on device {device} ({err:?}, {} bytes); \
                 falling back to rocBLAS",
                image.len()
            );
            return None;
        }

        let mut f16 = hipFunction_t(ptr::null_mut());
        let mut bf16 = hipFunction_t(ptr::null_mut());
        let mut f32_ = hipFunction_t(ptr::null_mut());
        for (name, slot) in [
            (KERNEL_F16, &mut f16),
            (KERNEL_BF16, &mut bf16),
            (KERNEL_F32, &mut f32_),
        ] {
            if let Err(err) = hipModuleGetFunction(slot, module, name.as_ptr()) {
                eprintln!(
                    "zluda: gemv: kernel {} missing in hsaco ({err:?}); falling back to rocBLAS",
                    name.to_string_lossy()
                );
                return None;
            }
        }

        Some(GemvModule {
            _module: module,
            f16,
            bf16,
            f32: f32_,
        })
    }
}

fn gemv_module() -> Option<&'static GemvModule> {
    static LOCK: OnceLock<Option<GemvModule>> = OnceLock::new();
    // SAFETY: load() трогает только HIP runtime и вызывается один раз.
    LOCK.get_or_init(|| unsafe { GemvModule::load() }).as_ref()
}

/// Запуск ядра: `y[row * inc_y] = alpha * sum_i w[row * ldw + i] * x[i] + beta * y[...]`.
///
/// `Err(())` — ядро не запустилось (модуль не загрузился / ошибка запуска);
/// вызывающая сторона обязана сделать fallback в rocBLAS.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn launch(
    stream: hipStream_t,
    dtype: Dtype,
    w: *const c_void,
    x: *const c_void,
    y: *mut c_void,
    n: i32,
    k: i32,
    ldw: i32,
    inc_y: i32,
    alpha: f32,
    beta: f32,
) -> Result<(), ()> {
    let Some(module) = gemv_module() else {
        return Err(());
    };
    let function = match dtype {
        Dtype::F16 => module.f16,
        Dtype::Bf16 => module.bf16,
        Dtype::F32 => module.f32,
    };

    // hipModuleLaunchKernel принимает МАССИВ УКАЗАТЕЛЕЙ на значения аргументов,
    // а не сами значения. Порядок обязан совпадать с сигнатурой ядра (§6.4).
    let mut p_w = w as *mut c_void;
    let mut p_x = x as *mut c_void;
    let mut p_y = y;
    let mut p_k = k;
    let mut p_ldw = ldw;
    let mut p_inc_y = inc_y;
    let mut p_alpha = alpha;
    let mut p_beta = beta;
    let mut p_has_beta: i32 = if beta != 0.0 { 1 } else { 0 };

    let mut args: [*mut c_void; 9] = [
        (&mut p_w as *mut *mut c_void).cast(),
        (&mut p_x as *mut *mut c_void).cast(),
        (&mut p_y as *mut *mut c_void).cast(),
        (&mut p_k as *mut *mut c_void).cast(),
        (&mut p_ldw as *mut *mut c_void).cast(),
        (&mut p_inc_y as *mut *mut c_void).cast(),
        (&mut p_alpha as *mut *mut c_void).cast(),
        (&mut p_beta as *mut *mut c_void).cast(),
        (&mut p_has_beta as *mut *mut c_void).cast(),
    ];

    let status = hipModuleLaunchKernel(
        function,
        n as u32,
        1,
        1,
        BLOCK,
        1,
        1,
        0,
        stream,
        args.as_mut_ptr(),
        ptr::null_mut(),
    );

    if status.is_err() {
        static WARNED: AtomicBool = AtomicBool::new(false);
        if !WARNED.swap(true, Ordering::Relaxed) {
            eprintln!("zluda: gemv: hipModuleLaunchKernel failed ({status:?}); using rocBLAS");
        }
        return Err(());
    }
    Ok(())
}
```

### 6.2 Правки `zluda_blas/src/lib.rs`

1. Добавить модуль (рядом с `mod r#impl;`, строка 3):

```rust
mod gemv;
mod r#impl;
```

2. В `cuda_macros::rocblas_function_declarations!(...)` (строки 140–161) добавить две
   функции (они уже есть в `rocblas-sys` и экспортируются `rocblas.dll`):

```rust
            rocblas_get_math_mode,
+           rocblas_get_pointer_mode,
+           rocblas_get_stream,
            rocblas_get_vector,
```

### 6.3 Правки `zluda_blas/src/impl.rs`

1. Импорт в шапке (после строки 1):

```rust
use crate::gemv;
use std::ffi::c_void;
```

2. Новая функция (вставить перед `gemm_ex`, например после `hgemm`):

```rust
/// Пробует увести GEMV с M == 1 в собственное ядро.
///
/// `None` — случай не наш (или ядро не запустилось), вызывающая сторона обязана
/// пойти в rocBLAS. `Some(status)` — результат уже получен (сейчас всегда `Ok(())`).
#[allow(clippy::too_many_arguments)]
unsafe fn try_gemv_m1(
    handle: &Handle,
    transa: rocblas_operation,
    transb: rocblas_operation,
    m: ::core::ffi::c_int,
    n: ::core::ffi::c_int,
    k: ::core::ffi::c_int,
    alpha: *const ::core::ffi::c_void,
    a: *const ::core::ffi::c_void,
    a_type: rocblas_datatype,
    lda: ::core::ffi::c_int,
    b: *const ::core::ffi::c_void,
    b_type: rocblas_datatype,
    ldb: ::core::ffi::c_int,
    beta: *const ::core::ffi::c_void,
    c: *mut ::core::ffi::c_void,
    c_type: rocblas_datatype,
    ldc: ::core::ffi::c_int,
    compute_type: rocblas_datatype,
) -> Option<rocblas_status> {
    if !gemv::enabled() || m != 1 || n <= 0 || k <= 0 || ldc < 1 {
        return None;
    }
    if alpha.is_null() || b.is_null() || c.is_null() {
        return None;
    }
    let dtype = gemv::dtype_from_rocblas(a_type)?;
    if b_type != a_type || c_type != a_type {
        return None;
    }
    // COMPUTE_16F/64F отсекаем: у них другой тип alpha/beta.
    if compute_type != rocblas_datatype::rocblas_datatype_f32_r {
        return None;
    }
    // A = вектор длины k: transa=N требует lda == k, transa=T — непрерывный столбец.
    let a_contiguous = (transa == rocblas_operation::rocblas_operation_none && lda == k)
        || (transa == rocblas_operation::rocblas_operation_transpose && lda >= k);
    if !a_contiguous || transb != rocblas_operation::rocblas_operation_none {
        return None;
    }
    let vector_width = dtype.vector_width();
    if k % vector_width != 0 || ldb % vector_width != 0 {
        return None;
    }
    if (a as usize) % 16 != 0 || (b as usize) % 16 != 0 {
        return None;
    }

    let rocblas = rocblas().ok()?;

    // pointer mode живёт в rocBLAS-хэндле (его выставляет cublasSetPointerMode_v2).
    let mut pointer_mode = rocblas_pointer_mode_host;
    if rocblas
        .rocblas_get_pointer_mode(handle.rocm_handle, &mut pointer_mode)
        .is_err()
        || pointer_mode != rocblas_pointer_mode_host
    {
        return None;
    }

    // Тот же stream, что использовал бы rocBLAS.
    let mut stream = hipStream_t(ptr::null_mut());
    if rocblas
        .rocblas_get_stream(handle.rocm_handle, &mut stream)
        .is_err()
    {
        return None;
    }

    // Для COMPUTE_32F alpha/beta — это float (не зависит от типа A/B).
    let alpha = *(alpha as *const f32);
    let beta = if beta.is_null() { 0.0 } else { *(beta as *const f32) };

    if gemv::trace() {
        eprintln!("zluda: gemv m1 -> hip kernel: n={n} k={k} lda={lda} ldb={ldb} ldc={ldc} {dtype:?}");
    }

    if gemv::launch(stream, dtype, b, a, c, n, k, ldb, ldc, alpha, beta).is_err() {
        return None;
    }
    Some(Ok(()))
}
```

3. В `gemm_ex` (строки 279–326) — перехват перед форвардом:

```rust
) -> rocblas_status {
    if let Some(status) = try_gemv_m1(
        handle, transa, transb, m, n, k, alpha, a, a_type, lda, b, b_type, ldb, beta, c, c_type,
        ldc, compute_type,
    ) {
        return status;
    }
    rocblas()?.rocblas_gemm_ex(
        /* ... как сейчас ... */
    )
}
```

4. (Шаг 5, опционально) `sgemv_v2` — аналогичный хелпер:

```rust
#[allow(clippy::too_many_arguments)]
unsafe fn try_gemv_sgemv(
    handle: &Handle,
    trans: rocblas_operation,
    m: ::core::ffi::c_int,
    n: ::core::ffi::c_int,
    alpha: *const f32,
    a: *const f32,
    lda: ::core::ffi::c_int,
    x: *const f32,
    incx: ::core::ffi::c_int,
    beta: *const f32,
    y: *mut f32,
    incy: ::core::ffi::c_int,
) -> Option<()> {
    if !gemv::enabled()
        || trans != rocblas_operation::rocblas_operation_transpose   // y(n) = A^T x
        || m <= 0
        || n <= 0
        || incx != 1
        || incy != 1
        || lda % 4 != 0
        || (a as usize) % 16 != 0
        || (!x.is_null() && (x as usize) % 16 != 0)
        || alpha.is_null()
        || y.is_null()
    {
        return None;
    }
    let rocblas = rocblas().ok()?;
    let mut pointer_mode = rocblas_pointer_mode_host;
    if rocblas
        .rocblas_get_pointer_mode(handle.rocm_handle, &mut pointer_mode)
        .is_err()
        || pointer_mode != rocblas_pointer_mode_host
    {
        return None;
    }
    let mut stream = hipStream_t(ptr::null_mut());
    if rocblas
        .rocblas_get_stream(handle.rocm_handle, &mut stream)
        .is_err()
    {
        return None;
    }
    let alpha = *alpha;
    let beta = if beta.is_null() { 0.0 } else { *beta };
    // A(m x n) column-major: колонка j — непрерывная строка весов длины m.
    gemv::launch(
        stream,
        gemv::Dtype::F32,
        a.cast(),
        x.cast(),
        y.cast(),
        n,
        m,
        lda,
        1,
        alpha,
        beta,
    )
    .ok()
}
```

и в `sgemv_v2` первым делом:

```rust
    if try_gemv_sgemv(handle, trans, m, n, alpha, a, lda, x, incx, beta, y, incy).is_some() {
        return Ok(());
    }
```

### 6.4 C++-ядро `zluda_blas/hsaco/gemv_m1.hip`

Полный текст, который я собрал и прогнал на GPU (см. §11):

```cpp
// M==1 GEMV kernels for ZLUDA's cuBLAS fast path (gfx1010 / wave32).
//
// y[j * inc_y] = alpha * sum_i w[j * ldw + i] * x[i] + beta * y[j * inc_y]
//
//   * w   - n rows, each `k` contiguous elements, row stride `ldw`
//   * x   - `k` contiguous elements
//   * y   - `n` elements, element stride `inc_y` (== ldc of the cublas call)
//   * 16B-aligned w/x, ldw % (16 / sizeof(T)) == 0, k % (16 / sizeof(T)) == 0
#include <hip/hip_runtime.h>

#define BLOCK 256

__device__ __forceinline__ float dot8_f16(uint4 a, uint4 b) { /* 8 halves, fp32 acc */ }
__device__ __forceinline__ float dot8_bf16(uint4 a, uint4 b) { /* 8 bf16, fp32 acc */ }
__device__ __forceinline__ float dot4_f32(uint4 a, uint4 b)  { /* 4 floats */ }

__device__ __forceinline__ float block_reduce(float acc) {
    __shared__ float smem[BLOCK];
    smem[threadIdx.x] = acc;
    __syncthreads();
    for (int s = BLOCK / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    return smem[0];
}

extern "C" __global__ void gemv_m1_f16(const _Float16* __restrict__ w,
                                       const _Float16* __restrict__ x,
                                       _Float16* __restrict__ y,
                                       int k, int ldw, int inc_y,
                                       float alpha, float beta, int has_beta);
// ... gemv_m1_bf16 (__bf16), gemv_m1_f32 (float) — тела идентичны, см. файл в репо
```

Полный текст ядра — в приложении §13 (он же лежит рядом с `.hsaco` и компилируется
командой из §7). Критичные места:

* загрузки строго по 16 байт (`uint4`), иначе fp16-ядро упирается в число инструкций:
  наивный вариант (2 байта на элемент) дал **129 ГБ/с** против **336 ГБ/с** у
  векторизованного;
* аккумулятор `float`, сведение через `__shared__` дерево;
* `beta == 0` — `y` не читаем вообще;
* `inc_y` (== `ldc`) — чтобы поддержать `ldc > 1` без второго ядра.

---

## 7. Сборка `.hsaco`

### 7.1 Что проверено

* SDK: `D:\Ai_Progs\rocm-sdk`, HIP 7.16, `AMD clang version 23.0.0git`.
* `--offload-arch=gfx1010` поддерживается (`amdgcn/bitcode/oclc_isa_version_1010.bc` на месте).
* Прямой вызов `clang --cuda-device-only` на Windows отдаёт **не** сырой code object,
  а fatbin-контейнер (магия `__CLANG_OFFLOAD_BUNDLE__`) — его нельзя грузить в
  `hipModuleLoadData`. Нужен второй шаг `clang-offload-bundler --unbundle`.
  Проверено: после unbundle получается ELF (`7f 45 4c 46`, `elf64-amdgpu`), который
  `hipModuleLoadData` принимает (§12).
* `-nogpulib` обязателен: без него clang ищет device-libs и падает
  («cannot find ROCm device library»), а `--rocm-path`/`--rocm-device-lib-path` в этом
  SDK проблему не снимают. Нашему ядру device-libs не нужны: конверсии f16/bf16 → f32 —
  аппаратные инструкции (`v_fma_mix_f32`), `ocml` не требуется.

### 7.2 Точные команды

```bat
:: 1) окружение MSVC (нужны стандартные заголовки для hip_runtime.h)
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"

set ROCM=D:\Ai_Progs\rocm-sdk
set SRC=D:\Ai_Progs\Zluda\zluda_blas\hsaco\gemv_m1.hip
set OUT=D:\Ai_Progs\Zluda\zluda_blas\hsaco\gemv_m1_gfx1010.hsaco

:: 2) device-only компиляция -> fatbin-контейнер
"%ROCM%\lib\llvm\bin\clang.exe" --offload-arch=gfx1010 --cuda-device-only -x hip ^
  "%SRC%" -O3 -nogpulib -o "%TEMP%\gemv_m1.fatbin"

:: 3) вытащить сам code object для gfx1010
"%ROCM%\lib\llvm\bin\clang-offload-bundler.exe" --unbundle --type=o ^
  --input="%TEMP%\gemv_m1.fatbin" ^
  --targets=hipv4-amdgcn-amd-amdhsa--gfx1010 ^
  --output="%OUT%"

:: 4) проверка артефакта (должны быть три символа + .kd-дескрипторы)
"%ROCM%\lib\llvm\bin\llvm-objdump.exe" -t "%OUT%"
```

Ожидаемый вывод шага 4 (реальный, с моего прогона):

```
0000000000002000 g F .text 0000000000000450 .protected gemv_m1_f16
0000000000002500 g F .text 00000000000004c0 .protected gemv_m1_bf16
0000000000002a00 g F .text 0000000000000418 .protected gemv_m1_f32
```

(`.kd`-записи `gemv_m1_f16.kd` и т.д. тоже присутствуют — это kernel descriptor,
нужный HIP 7.)

Для другой архитектуры — заменить `gfx1010` в обоих шагах (`--offload-arch` и
`--targets=...--gfx1030`) и имя выходного файла.

### 7.3 Скрипт `tools/build-gemv-hsaco.cmd`

```bat
@echo off
rem Rebuild zluda_blas/hsaco/gemv_m1_<arch>.hsaco (mirrors rebuild-shims.cmd).
rem Usage: tools\build-gemv-hsaco.cmd [gfx1010|gfx1030]   (default gfx1010)
setlocal
set "ARCH=%~1"
if "%ARCH%"=="" set "ARCH=gfx1010"

set "VS=C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools"
if not exist "%VS%\VC\Auxiliary\Build\vcvars64.bat" ( echo [gemv] vcvars64 not found & exit /b 1 )
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 ( echo [gemv] vcvars64 failed & exit /b 1 )

set "ROCM=D:\Ai_Progs\rocm-sdk"
set "CLANG=%ROCM%\lib\llvm\bin\clang.exe"
set "BUNDLER=%ROCM%\lib\llvm\bin\clang-offload-bundler.exe"
set "OBJDUMP=%ROCM%\lib\llvm\bin\llvm-objdump.exe"
set "ROOT=%~dp0.."
set "SRC=%ROOT%\zluda_blas\hsaco\gemv_m1.hip"
set "OUT=%ROOT%\zluda_blas\hsaco\gemv_m1_%ARCH%.hsaco"
set "FAT=%TEMP%\gemv_m1_%ARCH%.fatbin"

echo [gemv] arch=%ARCH%
"%CLANG%" --offload-arch=%ARCH% --cuda-device-only -x hip "%SRC%" -O3 -nogpulib -o "%FAT%"
if errorlevel 1 ( echo [gemv] compile failed & exit /b 1 )

"%BUNDLER%" --unbundle --type=o --input="%FAT%" --targets=hipv4-amdgcn-amd-amdhsa--%ARCH% --output="%OUT%"
if errorlevel 1 ( echo [gemv] unbundle failed & exit /b 1 )

del /q "%FAT%" 2>nul
"%OBJDUMP%" -t "%OUT%" | findstr /C:"gemv_m1_f16" /C:"gemv_m1_bf16" /C:"gemv_m1_f32" >nul
if errorlevel 1 ( echo [gemv] symbols missing in %OUT% & exit /b 1 )
echo [gemv] done: %OUT%
```

### 7.4 Куда положить и как подключить

```
D:\Ai_Progs\Zluda\zluda_blas\hsaco\gemv_m1.hip                 <- исходник (в git)
D:\Ai_Progs\Zluda\zluda_blas\hsaco\gemv_m1_gfx1010.hsaco       <- артефакт (в git)
```

`include_bytes!("../hsaco/gemv_m1_gfx1010.hsaco")` из `zluda_blas/src/gemv.rs`
(путь считается от файла исходника). Никакого `build.rs`/`cargo`-хука не нужно:
артефакт коммитится, как `ptx/lib/zluda_ptx_impl.bc` (который тоже лежит в git —
`git ls-files ptx/lib`).

Плюс: `*.hsaco` **не** в `.gitignore` (там только `ptx/lib/*.ll`, `target/`, `venv/` и пр.),
т.е. файл закоммитится как есть. Если хочется не коммитить бинарь — тогда `build.rs`
должен звать `tools\build-gemv-hsaco.cmd`, но это ломает сборку на машинах без HIP SDK;
для этого проекта коммит артефакта — правильный выбор.

### 7.5 Встраивание в `build-fast.cmd`

Ничего менять не нужно: `build-fast.cmd` уже собирает `-p zluda_blas`, а `.hsaco`
попадает в DLL на этапе компиляции (`include_bytes!`). Единственное правило:
**после правки `.hip` сначала прогнать `tools\build-gemv-hsaco.cmd`, потом
`build-fast.cmd`** (иначе `include_bytes!` возьмёт старый артефакт).
Cargo не отслеживает `.hsaco` как зависимость — при её изменении пересборка не
запустится сама. Если это мешает, добавить в `zluda_blas/build.rs`
`println!("cargo:rerun-if-changed=hsaco/gemv_m1_gfx1010.hsaco");`.

---

## 8. Сборка и деплой DLL (грабли, на которых уже потеряли час)

```bat
build-fast.cmd                                  :: соберёт target\release\cublas.dll

:: ВАЖНО: приложения грузят версионированные имена, build-fast их НЕ обновляет
copy /Y target\release\cublas.dll target\release\cublas64_11.dll
copy /Y target\release\cublas.dll target\release\cublas64_12.dll
copy /Y target\release\cublas.dll target\release\cublas64_13.dll
```

* Проверка, что грузится именно новая DLL: файл `target\release\cublas64_12.dll`
  должен иметь свежий `LastWriteTime` и тот же размер, что `cublas.dll`
  (`Get-Item target\release\cublas64_12.dll | Select-Object Length,LastWriteTime`).
* Если приложение держит DLL в своём каталоге (например
  `venv\Lib\site-packages\torch\lib\cublas64_1*.dll`), копировать надо и туда:
  Windows ищет зависимость рядом с exe/в каталоге загружающего модуля, а не в `target\release`.
* Запуск — существующими скриптами (`run-zluda.cmd`), они кладут `target\release` в `PATH`.

---

## 9. Чек-лист проверки

### 9.1 Сборка

1. `tools\build-gemv-hsaco.cmd` → в конце `[gemv] done: ...gemv_m1_gfx1010.hsaco`,
   `llvm-objdump -t` показывает три символа.
2. `build-fast.cmd -p zluda_blas` → компилируется без предупреждений о `improper_ctypes`
   (все аргументы `launch()` — FFI-совместимые).
3. `build-fast.cmd` целиком + копирование версионированных DLL (§8).

### 9.2 Что перехват реально сработал

```bat
set ZLUDA_GEMV_TRACE=1
set ZLUDA_AUTO_OPS=0
run-zluda.cmd venv\Scripts\python.exe -c "import torch, torch.nn.functional as F; x=torch.randn(1,4096,device='cuda',dtype=torch.float16); w=torch.randn(4096,4096,device='cuda',dtype=torch.float16); print(F.linear(x, w).sum().item())"
```

(Именно `F.linear` с непрерывным `w(N,K)`: это `A(1×k) · B(k×n)` с `transb == N` и
`ldb == k` — тот расклад, который поддерживает ядро. А вот `x @ w` с непрерывным
`w(K,N)` даст `transb == T` и уйдёт в rocBLAS — это ожидаемо и тоже полезно проверить.)

В stderr должна появиться строка `zluda: gemv m1 -> hip kernel: n=4096 k=4096 ...`
(один раз на вызов; в проде `ZLUDA_GEMV_TRACE` не выставлять — там `eprintln` на каждый вызов).

### 9.3 Корректность

* Маленькие формы: `M=1`, `N=K=64/128/257/1000` (в т.ч. **не** кратные 8 — там должен
  сработать fallback), сверка с CPU в float64, допуск: fp16 — `1e-2` относительной,
  bf16 — `5e-2`, fp32 — `1e-5`.
* Формы, которые **обязаны** уйти в rocBLAS (проверять, что результат совпадает с
  baseline и не падает): `m=2..32`, `transb=T`, `lda != k` (x со страйдом),
  `pointer mode = DEVICE`, `beta != 0`, `ldc > 1`.
* Проверка `beta`: `y = alpha*A@x + beta*y_old` при `beta=0.5`, `alpha=2.0`.

### 9.4 Производительность

```bat
set ZLUDA_AUTO_OPS=0
run-zluda.cmd venv\Scripts\python.exe bench\gemv.py --n 4096 --k 4096
```

Ожидаемо (M=1, N=K=4096): fp16/bf16 **≥ 300 ГБ/с** (baseline ≈25). fp32 через
`F.linear`/`Sgemm` дойдёт до ≥300 ГБ/с только если сделан шаг 5 (`gemm_v2`);
`torch.mv` (→`cublasSgemv`) — тоже ≥300 при сделанном шаге 5, иначе остаётся ≈236.
Если видно ~100–130 ГБ/с — ядро собралось без векторизации
(`global_load_dwordx4` в `llvm-objdump -d` должен присутствовать).
A/B без пересборки: `set ZLUDA_GEMV_M1=0` → те же цифры, что до интеграции.

### 9.5 Регрессии

* `bench\regression.py --gate` (порог: не хуже 90 % от базовых значений в
  `bench/results/*.json`).
* `smoke\gemm_test.py`, `smoke\linear_test.py`, `smoke\correctness.py`.
* Один прогон модели (ComfyUI/llama.cpp) — там M=1 встречается на каждом токене;
  смотреть, что не появилось `CUBLAS_STATUS_*` и не выросло время.

---

## 10. Риски и ограничения

| Риск | Симптом | Вероятность | Мера |
|---|---|---|---|
| **hsaco собран под другой gfx** (gfx1030/1100) | `hipModuleLoadData failed (hipErrorNoBinaryForGpu)` в stderr; всё работает на rocBLAS | высокая при переносе на другое железо | собирать `gemv_m1_<arch>.hsaco` на каждый целевой gfx; в v1 — только gfx1010, остальное автоматически fallback |
| **ABI/версия code object** (HIP обновился, `.kd` не читается) | та же ошибка загрузки | средняя при апгрейде SDK | пересобрать артефакт тем же SDK, что и `amdhip64_7.dll`; артефакт в git = воспроизводимо |
| **Несовпадение сигнатуры ядра и аргументов в Rust** | не падает, но результат неверный (`relerr≈1`) — драйвер не валидирует | средняя (уже поймал на прототипе) | одна сигнатура на обе стороны; smoke-тест §9.3 **до** замеров |
| **Невыровненные указатели / `ldb%8 != 0`** | `global_load_dwordx4` по невыровненному адресу → GPU-фаулт, падение процесса | средняя | жёсткие проверки `%16`/`%8` в `try_gemv_m1` (есть); не ослаблять |
| **Ошибка запуска при `beta != 0`** | гипотетически `y` частично перезаписан, потом rocBLAS применит beta ещё раз | низкая | fallback только при явной ошибке `hipModuleLaunchKernel` (до старта ядра); при сомнениях — перезапускать с `beta`-флагом 0 нельзя, поэтому лучше логировать и не считать это нормой |
| **Другой stream** (приложение использует cublasLt-стрим или графы) | гонка: результат читается до записи | низкая | берём stream из rocBLAS-хэндла (тот же, что использовал бы rocBLAS); CUDA-graph capture с `hipModuleLaunchKernel` не тестировался — если приложение пишет графы, нужен fallback по `cudaStreamIsCapturing`-эквиваленту |
| **pointer mode DEVICE** | тихо не тот результат | нулевая (fallback) | проверка режима (есть) |
| **Мульти-GPU** | ошибка запуска на втором устройстве → fallback навсегда | низкая | v1: документировано; при необходимости — кэш по `hipGetDevice` |
| **`CUBLAS_PEDANTIC_MATH`** | чуть другие числа, чем ждёт приложение | низкая | опционально: `rocblas_get_math_mode` (уже в vtable) и `return None` при `!= default`; v1 полагается на то, что pedantic-режим в ZLUDA и так почти не используется |
| **Влияние на существующие пути** | `gemm_ex` с `m>=2` идёт тем же кодом, что раньше (одна ветка `if`) | — | при `ZLUDA_GEMV_M1=0` поведение побитово прежнее |
| **batch > 1** | не затронуто: `gemm_batched_ex`/`strided_batched_ex` не меняем | — | — |
| **Размер DLL** | +9.8 КБ на архитектуру | — | незначимо |
| **`include_bytes!` и инкрементальная сборка** | правка `.hip` не пересобирает DLL | средняя | сначала `tools\build-gemv-hsaco.cmd`, либо `rerun-if-changed` в `build.rs` |
| **Delay-load `amdhip64_7.dll` без хука** | если HIP-рантайма нет в процессе, `cublas.dll` бросит SEH-исключение delay-load вместо мягкого fallback | очень низкая (rocblas.dll импортирует `amdhip64_7.dll`, значит он уже загружен) | наш код вызывается только после успешного `rocblas_create_handle`; при желании — грузить HIP через `zluda_windows::try_load_from_self_or_hip("amdhip64_7.dll")` + `libloading`, как это сделано в `zluda_blaslt/src/rocblas.rs:112-131` |
| **Диагностика в проде** | `eprintln!` на каждый вызов съедает время | — | печать только под `ZLUDA_GEMV_TRACE` (в коде так и сделано) |

Отдельно: **мы не трогаем компилятор ZLUDA (PTX → AMDGPU)**. Ядро — готовый нативный
code object, поэтому ни `zluda_cache`, ни `compiler_inputs`-ключ тут не участвуют,
и никакого нового кэша изобретать не нужно.

---

## 11. Приложение A: замеры на gfx1010 (мои прогоны)

Стенд: RX 5700 XT, gfx1010:xnack-, 8 ГБ, HIP 7.16, ROCm SDK 10.1, Windows.
Метод: отдельный Python/ctypes-процесс (не ZLUDA), `hipModuleLoadData` +
`hipModuleGetFunction` + `hipModuleLaunchKernel`, 20 запусков на одну
`hipStreamSynchronize`, лучшее из 5 серий, `time.perf_counter`. Эталон — numpy в float32
(для bf16 — из усечённых до bf16 входов).

| Вариант | Форма | Время | ГБ/с | % от 448 |
|---|---|---|---|---|
| наивное ядро (2-байтовые загрузки), f16 | 4096×4096 | 260 мкс | **129** | 29 % |
| векторизованное (16 Б), f16 | 4096×4096 | 99.8 мкс | **336** | 75 % |
| векторизованное, bf16 | 4096×4096 | 98.5 мкс | **340** | 76 % |
| векторизованное, f32 | 4096×4096 | 180 мкс | **372** | 83 % |
| векторизованное, f16 | 11008×4096 | 245 мкс | **368** | 82 % |
| векторизованное, f16 | 4096×11008 | 236 мкс | **382** | 85 % |
| `rocblas_gemm_ex` (текущий путь), fp16/bf16 M=1 | 4096×4096 | — | **≈25** | 5.6 % |
| `rocblas_sgemv` (текущий путь), fp32 | 4096×4096 | — | **≈236** | 53 % |

Точность (относительная ошибка к fp32-эталону, N=K=4096): f16 `3.3e-4`, bf16 `2.6e-3`
(это квантование выхода в bf16, а не ошибка суммирования), f32 `5.1e-7`.

ISA подтверждает векторизацию (`llvm-objdump -d`): 6 × `global_load_dwordx4`
(по 2 на ядро — веса и x), `v_fma_mix_f32` для f16/bf16.

Оговорки:

* это **не** цифры внутри ZLUDA: в приложении на каждый вызов добавляется
  `hipModuleLaunchKernel` (единицы мкс) и латентность самого вызова cuBLAS;
  в Python-харнессе накладные на один запуск с синхронизацией составляли ~40 мкс,
  поэтому таблица снята в «пакетном» режиме (20 запусков на синхронизацию);
* цифры `≈25`/`≈236` — из постановки задачи (замеры команды), не мои.

---

## 12. Приложение B: проверенный артефакт

Проверенный файл (лежит вне репозитория, чтобы не менять исходники; при интеграции
кладётся в `zluda_blas/hsaco/gemv_m1_gfx1010.hsaco`):

```
проверено: C:\Users\doman\AppData\Local\Temp\zluda_gemv_probe\gemv_m1_final.hsaco
цель:      D:\Ai_Progs\Zluda\zluda_blas\hsaco\gemv_m1_gfx1010.hsaco
размер:    9848 байт
формат:    ELF64 (7f 45 4c 46), elf64-amdgpu, с `.kd`-дескрипторами ядер
           (bundle-тег `hipv4-amdgcn-amd-amdhsa--gfx1010`)
символы:   gemv_m1_f16 (0x450 байт), gemv_m1_bf16 (0x4c0), gemv_m1_f32 (0x418)
           + .kd-дескрипторы gemv_m1_*.kd
проверено: hipModuleLoadData -> ok; hipModuleGetFunction -> ok (все три);
           запуск на 4096x4096/11008x4096 -> совпадает с эталоном (см. §11)
пересоздать: §7.2 (исходник — §13, он же должен лежать в zluda_blas/hsaco/gemv_m1.hip)
```

---

## 13. Приложение C: полный исходник ядра

Лежит рядом с артефактом: `zluda_blas/hsaco/gemv_m1.hip` (текст — тот, что собран
командой §7.2; ключевые фрагменты в §6.4). При переносе в репозиторий **не менять**
`BLOCK`, порядок аргументов и имена `extern "C"`-функций: они захардкожены в
`gemv.rs` (`BLOCK`, `KERNEL_*`).

```cpp
#include <hip/hip_runtime.h>
#define BLOCK 256

__device__ __forceinline__ float dot8_f16(uint4 a, uint4 b) {
    const _Float16* ah = reinterpret_cast<const _Float16*>(&a);
    const _Float16* bh = reinterpret_cast<const _Float16*>(&b);
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc += (float)ah[j] * (float)bh[j];
    return acc;
}

__device__ __forceinline__ float dot8_bf16(uint4 a, uint4 b) {
    const __bf16* ah = reinterpret_cast<const __bf16*>(&a);
    const __bf16* bh = reinterpret_cast<const __bf16*>(&b);
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc += (float)ah[j] * (float)bh[j];
    return acc;
}

__device__ __forceinline__ float dot4_f32(uint4 a, uint4 b) {
    const float* af = reinterpret_cast<const float*>(&a);
    const float* bf = reinterpret_cast<const float*>(&b);
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) acc += af[j] * bf[j];
    return acc;
}

__device__ __forceinline__ float block_reduce(float acc) {
    __shared__ float smem[BLOCK];
    smem[threadIdx.x] = acc;
    __syncthreads();
    for (int s = BLOCK / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    return smem[0];
}

template <typename T>
__device__ __forceinline__ void write_out(T* y, int row, int inc_y, float acc,
                                          float alpha, float beta, int has_beta) {
    float out = alpha * acc;
    if (has_beta && beta != 0.f) out += beta * (float)y[(long)row * (long)inc_y];
    y[(long)row * (long)inc_y] = (T)out;
}

extern "C" __global__ void gemv_m1_f16(const _Float16* __restrict__ w,
                                       const _Float16* __restrict__ x,
                                       _Float16* __restrict__ y,
                                       int k, int ldw, int inc_y,
                                       float alpha, float beta, int has_beta) {
    const int row = blockIdx.x;
    const uint4* wrow = reinterpret_cast<const uint4*>(w + (long)row * (long)ldw);
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    const int kvec = k >> 3;
    float acc = 0.f;
    for (int i = threadIdx.x; i < kvec; i += BLOCK) acc += dot8_f16(wrow[i], xv[i]);
    for (int i = (kvec << 3) + threadIdx.x; i < k; i += BLOCK)
        acc += (float)w[(long)row * (long)ldw + i] * (float)x[i];
    acc = block_reduce(acc);
    if (threadIdx.x == 0) write_out<_Float16>(y, row, inc_y, acc, alpha, beta, has_beta);
}

extern "C" __global__ void gemv_m1_bf16(const __bf16* __restrict__ w,
                                        const __bf16* __restrict__ x,
                                        __bf16* __restrict__ y,
                                        int k, int ldw, int inc_y,
                                        float alpha, float beta, int has_beta) {
    const int row = blockIdx.x;
    const uint4* wrow = reinterpret_cast<const uint4*>(w + (long)row * (long)ldw);
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    const int kvec = k >> 3;
    float acc = 0.f;
    for (int i = threadIdx.x; i < kvec; i += BLOCK) acc += dot8_bf16(wrow[i], xv[i]);
    for (int i = (kvec << 3) + threadIdx.x; i < k; i += BLOCK)
        acc += (float)w[(long)row * (long)ldw + i] * (float)x[i];
    acc = block_reduce(acc);
    if (threadIdx.x == 0) write_out<__bf16>(y, row, inc_y, acc, alpha, beta, has_beta);
}

extern "C" __global__ void gemv_m1_f32(const float* __restrict__ w,
                                       const float* __restrict__ x,
                                       float* __restrict__ y,
                                       int k, int ldw, int inc_y,
                                       float alpha, float beta, int has_beta) {
    const int row = blockIdx.x;
    const uint4* wrow = reinterpret_cast<const uint4*>(w + (long)row * (long)ldw);
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    const int kvec = k >> 2;
    float acc = 0.f;
    for (int i = threadIdx.x; i < kvec; i += BLOCK) acc += dot4_f32(wrow[i], xv[i]);
    for (int i = (kvec << 2) + threadIdx.x; i < k; i += BLOCK)
        acc += w[(long)row * (long)ldw + i] * x[i];
    acc = block_reduce(acc);
    if (threadIdx.x == 0) write_out<float>(y, row, inc_y, acc, alpha, beta, has_beta);
}
```

### Что улучшать дальше (не в v1)

* `ROWS_PER_BLOCK = 2..4`: при `k <= 4096` ядро частично упирается в запуск
  workgroup'ов (на gfx1010 блок из 8 wave32 стоит ~30 нс диспетчеризации, что при
  16384 блоках даёт ~0.5 мс независимо от объёма). Для `n` порядка десятков тысяч
  строк стоит обрабатывать несколько строк на блок.
* Для `m = 2..32` — отдельное ядро с плиткой и `tl.dot`-подобным переиспользованием
  `x`; текущий код такие случаи сознательно отдаёт rocBLAS.
* `v_dot2_f32_f16` (`__builtin_amdgcn_fdot2`) вместо `v_fma_mix_f32` — экономия
  инструкций на f16; на наших формах ядро уже memory-bound, выигрыш мал.
