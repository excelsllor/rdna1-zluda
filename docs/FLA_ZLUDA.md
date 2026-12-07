# FLA (flash-linear-attention) под ZLUDA: GLA / GDN / RWKV6 / RWKV7 / DeltaNet

**Дата:** 2026-12-07. Пакеты: `fla-core 0.6.0`, `flash-linear-attention 0.6.0`,
`triton-windows 3.3.1.post21`, torch 2.7.1+cu118, ROCm 10.1 (`G:\zluda\hip`),
ZLUDA fork `rdna1-gfx1010` на gfx1010 (RX 5700 XT, RDNA1, без tensor cores).

## Исходная проблема

Кернелы FLA не грузились:

```
RuntimeError: Triton Error [CUDA]: error   # triton/compiler/compiler.py в load_binary
```

Ломалось всё, что компилирует чанковые (chunk) кернелы: GLA, gated delta rule
(GDN), delta rule, RWKV6, а слои Mamba2/Mamba3 падали целиком. `fused_recurrent`
варианты при этом работали.

## Причины (три независимые)

1. **tf32 MMA в PTX.** FLA считает, что tensor cores доступны:
   `fla/utils/hardware.py:111` → `IS_TF32_SUPPORTED = IS_NVIDIA and cc[0] >= 8`.
   ZLUDA рапортует `sm_86`, поэтому FLA выбирает
   `SOLVE_TRIL_DOT_PRECISION = tl.constexpr('tf32')`
   (`fla/ops/gated_delta_rule/chunk_fwd.py:18-23` и аналоги в `gdn2/kda/
   precond_kda chunk_intra`) и Triton генерит `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32`.
   PTX-парсер ZLUDA знает только m16n8k16 f16/bf16 и m16n8k32 s8
   (`ptx_parser/src/lib.rs:4213-4237`), tf32 не разбирает; release-путь
   `parse_module_unchecked` глотает ошибки → в модуле нет функций →
   `cuModuleGetFunction` возвращает ошибку 500 → «Triton Error [CUDA]: error».
   На RDNA1 tensor cores нет, ускорять tf32 нечем — правильное поведение это IEEE fp32.

2. **Устаревший кэш Triton.** Кернелы, скомпилированные до фикса (с tf32),
   переиспользовались из общего кэша (`TRITON_CACHE_DIR=D:\comfyui\.inductor_cache\triton`),
   поэтому даже после переключения на IEEE падение сохранялось.

3. **Float-литерал `20.` в PTX.** Triton печатает целочисленные float-константы
   без дробной части: `setp.gt.f32 %p, %r2, 20.;`. Лексер PTX-парсера
   (`ptx_parser/src/lib.rs:2014`) требовал цифры после точки, поэтому
   `gdn_gate_chunk_cumsum_scalar_kernel` (16 758 B) давал 2 `UnrecognizedStatement`.

## Что сделано

### `zluda_ops/fla_compat.py` (новый)

- `install()/maybe_install()/uninstall()/installed()`.
- Ставит `TRITON_F32_DEFAULT=ieee` (глобальный дефолт точности `tl.dot`,
  читается в `triton/language/core.py:1809`).
- Принудительно `fla.utils.IS_TF32_SUPPORTED = False` и переписывает
  `tl.constexpr('tf32')` и `tl.constexpr('tf32x3')` в уже импортированных
  модулях FLA на `'ieee'` (найдено 6 мест в fla 0.6.0).
- Чистит устаревшие tf32-кернелы из кэша Triton (`_purge_tf32_kernels()`:
  ищет `mma.sync.aligned.m16n8k8` + `tf32` в `*.ptx` и удаляет каталоги
  кернелов; учитывает `TRITON_CACHE_DIR`; отключается `ZLUDA_FLA_PURGE_CACHE=0`).
- `ZLUDA_FLA_DISABLE=1` — полный обход; по умолчанию слой ставится
  автоматически из `zluda_ops/auto.py` (`ZLUDA_AUTO_FLA=0` чтобы выключить).

### `run-zluda.cmd`

`TRITON_F32_DEFAULT` теперь по умолчанию `ieee` (если не задан снаружи) —
иначе любой Triton-код с fp32 `tl.dot` рискует собрать tf32 mma.

### `ptx_parser/src/lib.rs`

Регулярка float-литералов:

```rust
([0-9]+\.[0-9]*|\.[0-9]+)([eE][-+]?[0-9]+)?
```

плюс тесты на `20.`, `20.e3`, `.5`. Примечание: `cargo test -p ptx_parser`
в целом не компилируется (пре-существующие E0369 в старых assert_eq на
`ImmediateValue`), проверять парсер надо через `ptx_parser/examples/check_ptx.rs`
(`cargo build --release -p ptx_parser --example check_ptx`).

## Проверка

### `bench/fla_fixtest.py` — корректность (флагманский тест)

| кейс | результат |
|---|---|
| `chunk_gla` fwd+bwd (2,64,4,32, fp16) | OK, 0.579 ms, графы и греды конечны |
| `chunk_gla` vs `fused_recurrent_gla` | max 1.2207e-04, mean 5.14e-06, nan 0/16384 |
| `chunk_gated_delta_rule` fwd+bwd | OK, 0.822 ms |
| GDN chunk vs ручная fp32-рекуррентность | max 4.9940e-03, mean 1.66e-04, nan 0/16384 |
| `chunk_rwkv7` fwd+bwd | OK, 0.619 ms, графы и греды конечны |
| `chunk_rwkv7` vs `fused_recurrent_rwkv7` (scale=1.0) | max 9.7656e-04, mean 4.78e-05 |
| слой `GatedLinearAttention` (2,64,64) | OK, mean_abs 0.14704 |
| слой `GatedDeltaNet` (2,64,64) | OK, mean_abs 0.11471 |
| слой `RWKV7Attention` (2,64,64) | OK, mean_abs 0.00269 |
| слой `Mamba2` (2,64,64) | OK, mean_abs 0.46410 (naive fallback) |
| слой `Mamba3` | SKIP — внешняя зависимость `mamba_ssm` |

### `bench/fla_probe.py` — матрица ядер и слоёв

16/17 OK, пропущен только `layer.Mamba3` (внешняя зависимость):

- raw ops: `chunk_gla`, `fused_recurrent_gla`, `chunk_gated_delta_rule`,
  `fused_recurrent_gated_delta_rule`, `chunk_delta_rule`,
  `fused_recurrent_delta_rule`, `chunk_rwkv6`, `fused_recurrent_rwkv6`,
  `chunk_rwkv7`, `fused_recurrent_rwkv7`;
- слои: `GatedLinearAttention`, `GatedDeltaNet`, `DeltaNet`, `RWKV6Attention`,
  `RWKV7Attention`, `Mamba2`.
- Тайминги: `chunk_gla` 0.606 ms, `chunk_delta_rule` 0.653 ms (B=2, T=64, H=4, K=32, fp16).
- `bench/fla_autoinstall_check.py` — проверка «как у обычного пользователя»:
  `ZLUDA_AUTO_OPS=1` + **свежий** `TRITON_CACHE_DIR`, без явного импорта
  `fla_compat`; `IS_TF32_SUPPORTED=False`, `chunk_gated_delta_rule` OK,
  `AUTOINSTALL OK` (то есть слой действительно подхватывается автоматически).

### Тесты в процессе написания

- Не-normalized ключи с нормой √K делают delta-rule обновление
  `(I - beta k kᵀ)` неконтрактивным — fp16 переполняется в **обеих** реализациях
  FLA. Это баг тестового харнесса, а не кернелов; в тестах q/k нормализуются
  по K, beta ≤ 0.5. По той же причине `fused_recurrent_gated_delta_rule`
  не годится как эталон для чанкового GDN — сравнение идёт с ручной
  fp32-рекуррентностью.
- `chunk_gla` в fla 0.6.0 требует `g` формы `[B,T,H,K]` (как q/k), а GDN —
  `[B,T,H]` (на голову).

## Mamba2 / Mamba3: это не FLA-кернелы

FLA 0.6.0 — только врапперы над внешним `mamba_ssm`:

- `fla/layers/mamba2.py:26-27` импортирует `mamba_ssm.ops.triton.selective_state_update`,
  `mamba_ssm.ops.triton.ssd_combined`; без них работает **naive** реализация
  (предупреждение в логе), conv — Triton-бэкенд (`causal_conv1d` отсутствует).
  Поэтому слой Mamba2 проходит, но медленно.
- `fla/layers/mamba3.py:31-43` требует `mamba_ssm.ops.triton.mamba3.mamba3_siso_combined`,
  `mamba_ssm.ops.tilelang.mamba3.mamba3_mimo` (TileLang), `mamba_ssm.ops.cute.mamba3.mamba3_step_fn`.
  Без пакета `mamba_ssm` с поддержкой Mamba-3 слой не запускается —
  `RuntimeError: Mamba-3 SISO kernels are unavailable. Install mamba_ssm with Mamba-3 support.`
- В `fla/ops/` каталогов mamba нет вообще. То есть «Mamba2/3 не грузятся» —
  это отсутствие внешнего пакета, а не проблема ZLUDA; установка `mamba_ssm`
  с CUDA-кернелами под ZLUDA отдельная большая задача (CUTLASS/CuTe).

## RWKV-7: работает

RWKV-7 (Goose, DPLR delta rule) в fla 0.6.0 — собственные Triton-кернелы
(`fla/ops/rwkv7/`), `chunk_rwkv7` делегирует в `chunk_dplr_delta_rule`.
На ZLUDA после общего фикса грузятся и выполняются:

- `chunk_rwkv7` fwd+bwd OK; сверка с `fused_recurrent_rwkv7` при одинаковом
  `scale` — max 9.77e-04 / mean 4.78e-05 (fp16);
- слой `RWKV7Attention` OK (2,64,64);
- `bench/fla_probe.py`: `rwkv7.chunk_rwkv7`, `rwkv7.fused_recurrent_rwkv7`,
  `layer.RWKV7` — все OK.

Особенности API (не баги ZLUDA, но легко наступить):

- у `chunk_rwkv7` default `scale=1.0`, у `fused_recurrent_rwkv7` —
  `scale=1/sqrt(K)`; для сверки задавать `scale` явно, иначе расхождение
  ~1.5 только из-за масштаба;
- standalone-слой требует `layer_idx=0` (создаёт `v_first`) и
  `num_hidden_layers` (иначе `TypeError` в `_initialize_weights`,
  `rwkv7.py:166`); глубокие слои ожидают `v_first` от модели;
- FLA обнуляет `o_proj` при инициализации (`rwkv7.py:211`), поэтому
  необученный слой возвращает ровно нули — в тестах `o_proj` перемешивается;
- на triton-windows 3.3.1 `TRITON_ABOVE_3_4_0=False`, поэтому слой
  (`chunk_size=64`) откатывается на 16 с предупреждением
  `Set chunk_size to 16, to avoid triton compiler erorr`
  (`fla/ops/generalized_delta_rule/dplr/chunk.py:174-184`) — корректно,
  просто медленнее.

## Ограничения (документированы)

- `fla/ops/cp/chunk_merge.py:15` жёстко задаёт
  `CP_DOT_PRECISION = tl.constexpr('ieee' if IS_NPU else 'tf32x3')` —
  context-parallel путь; модуль импортируется поздно, compat-слой его не
  переписывает. На gfx1010 не поддерживается; обычные (не-CP) пути не затронуты.
- tf32 MMA в PTX-парсере по-прежнему нет: это осознанно отложено, на RDNA1
  аппаратного ускорения tf32 всё равно нет (при желании можно добавить
  программную эмуляцию m16n8k8 — геометрия фрагментов та же, что у f16).
- `torch.compile` поверх FLA-слоёв не проверялся.

## Запуск

```powershell
# 1) Самый простой путь: включить авто-патчи zluda_ops (тогда fla_compat
#    подхватится сам — без этого шага rewrite'атся только дефолтные
#    точности tl.dot через TRITON_F32_DEFAULT, а явные 'tf32'-constexpr в GDN
#    останутся и kernels не загрузятся).
$env:ZLUDA_AUTO_OPS = '1'
.\run-zluda.cmd venv\Scripts\python.exe your_script.py

# 2) В своём скрипте: явно импортировать слой один раз до импорта fla-операций.
#    import zluda_ops.auto   # ставит все авто-патчи, включая fla_compat

# Проверки/диагностика:
.\run-zluda.cmd venv\Scripts\python.exe bench\fla_probe.py
.\run-zluda.cmd venv\Scripts\python.exe bench\fla_fixtest.py
```

`fla_compat` ставится и без `run-zluda.cmd` (переменные окружения выставляет
сам), но `run-zluda.cmd` нужен для ZLUDA-драйвера/PTXAS и дефолта
`TRITON_F32_DEFAULT=ieee`.

Переменные: `ZLUDA_AUTO_OPS=1` (включить авто-патчи вообще),
`ZLUDA_AUTO_FLA=0`, `ZLUDA_FLA_DISABLE=1`, `ZLUDA_FLA_PURGE_CACHE=0`.

## Файлы

- `zluda_ops/fla_compat.py` — совместимость (новый).
- `zluda_ops/auto.py` — авто-установка/снятие.
- `run-zluda.cmd` — дефолт `TRITON_F32_DEFAULT=ieee`.
- `ptx_parser/src/lib.rs` — float-литералы; `ptx_parser/examples/check_ptx.rs` — диагностика.
- `bench/fla_probe.py`, `bench/fla_fixtest.py`, `bench/fla_gdn_diag.py`,
  `bench/fla_rwkv7_diag.py`, `bench/fla_autoinstall_check.py`,
  `bench/fla_tf32_ieee.py`, `bench/fla_ptx_scan.py`, `bench/fla_repro.py`,
  `bench/fla_load_steps.py` — тесты и диагностика.
