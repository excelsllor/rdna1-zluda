# Q4_K_T: CUDA-порт, совместимый с HIP-сборкой (патч)

Патч добавляет CUDA-ветки в Q4_K_T-ядра `ggml-cuda` так, что **одно и то же дерево
собирается и hipcc, и nvcc**. HIP-путь остаётся байт-в-байт прежним (все ветки
разведены по `__HIP_PLATFORM_AMD__`, который hipcc определяет всегда, а nvcc — никогда).

Файлы:

| файл | что это |
|---|---|
| `llama-cpp-q4kt-cuda.patch` | сам патч (3 файла, 4 хунка по смыслу) |
| `base-hip-mmvq-q4kt.cu.snapshot` | HIP-версия, от которой патч сгенерирован (для регенерации) |
| `mmvq-q4kt.sm86.ptx` | PTX, вынутый из собранного `mmvq-q4kt.cu.obj` (`cuobjdump -ptx`), — доказательство по ISA |
| `ptxas-usage.txt` | `ptxas -v` по этому PTX: регистры/спиллы каждого инстанса |

## Как применять

Из корня дерева (`D:\Ai_Progs\llama.cpp`):

```cmd
cd /d D:\Ai_Progs\llama.cpp
git apply D:\Ai_Progs\Zluda\bench\cuda_port_fix\llama-cpp-q4kt-cuda.patch
```

Откат — тем же патчем назад:

```cmd
git apply -R D:\Ai_Progs\Zluda\bench\cuda_port_fix\llama-cpp-q4kt-cuda.patch
```

Проверено: `git apply --check` проходит на текущем дереве (где `mmvq-q4kt.cu` и
`mmvq-q4kt.cuh` — untracked, `core.autocrlf=true`). Если дерево когда-нибудь
перечекаутится и git начнёт ругаться на `mmvq-q4kt.cuh` (в рабочей копии CRLF, в
патче LF), добавить `--ignore-whitespace`; на `.cu`/`ggml-cuda.cu` это не влияет.

Перед CUDA-сборкой должно оставаться **снятое `-use_fast_math`** в
`ggml/src/ggml-cuda/CMakeLists.txt` (уже в дереве, бэкап —
`CMakeLists.txt.prefast`). С fast-math CUDA-путь теряет `v_fma_mix_f32`
(измерено: 0 против 22456) — не возвращать.

Сборки:

```cmd
cmd /c '"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul && ninja -C D:\Ai_Progs\llama.cpp\build-scratch ggml-hip'
cmd /c '"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul && ninja -C D:\Ai_Progs\llama.cpp\build-cuda ggml-cuda'
```

## Что внутри

`ggml/src/ggml-cuda/mmvq-q4kt.cu`

* `Q4KT_STATIC` — `static` в дереве, пусто в standalone-харнессе
  (`Q4KT_STANDALONE`, `bench/q4kt_cuda/build.ps1`).
* `Q4KT_MINW(t,w)` — второй аргумент `__launch_bounds__`: на gfx1010 это «волны на
  SIMD» (16), на NVIDIA — «блоки на SM», и при 128 потоках предел 12 блоков
  (1536 потоков). Для CUDA подсказка зажимается: `w<=4 ? w : (t>=8 ? 4 : 8)`.
  Для HIP макрос раскрывается в `(w)` — ноль изменений.
* `Q4KT_SHFL_XOR(v,l)` — HIP: `__shfl_xor(v,l)` (32-битная маска, как было);
  CUDA: `__shfl_xor_sync(0xffffffffu,v,l)` (в CUDA 13 не-sync форма deprecated).
* `q4kt_unbias` / `q4kt_h2` / `q4kt_dot_h2` — HIP-ветка остаётся на VOP3P asm
  (`v_pk_add_f16`, `v_and_or_b32`, `v_fma_mix_f32`); CUDA-ветка пишет ту же математику
  интринсиками: `__hadd2` (→ `add.f16x2`), `and`/`or`, и `__low2float/__high2float`
  + `__fmaf_rn` (→ `cvt.f32.f16` + `fma.rn.f32`). Под ZLUDA бэкенд LLVM AMDGPU
  склеивает пару `(fpext, fma)` обратно в `v_fma_mix_f32`, поэтому fp16-аккумулятор
  не нужен и не используется.
* `ggml_cuda_q4kt_use_gemv()` (host, под `#ifndef Q4KT_STANDALONE`) — на HIP `true`
  (GEMV как раньше), на CUDA `false` по умолчанию: PTX `dp4a` под ZLUDA эмулируется
  побайтово (16 целочисленных ALU-операций), а MMV его вообще не использует.
  `GGML_Q4KT_GEMV=1` возвращает старое поведение.
* `Q4KT_LAUNCH_MULTI` — инстансы запускаются с `Q4KT_MINW(T_, W_)`.

`ggml/src/ggml-cuda/mmvq-q4kt.cuh` — объявление `ggml_cuda_q4kt_use_gemv()`.

`ggml/src/ggml-cuda/ggml-cuda.cu` — диспетчер `M == 1`:
`if (ne11 == 1 && ggml_cuda_q4kt_use_gemv())` (для HIP всегда true).

## Проверено статически (2026-12-04, CUDA 13.2 / ROCm SDK в `D:\Ai_Progs\rocm-sdk`)

* `ninja -C build-scratch ggml-hip` → **exit 0** (только штатные предупреждения clang).
* `ninja -C build-cuda ggml-cuda` → **exit 0** (пересобрались `mmvq-q4kt.cu`,
  `ggml-cuda.cu`, линковка `bin\ggml-cuda.dll`).
* PTX из `mmvq-q4kt.cu.obj` (compute_86, ровно то, что читает ZLUDA):
  `cvt.f32.f16` = 43064, `fma.rn.f32` = 21520 (ровно 2:1 — каждая пара),
  `fma.rn.f16` = **0**, `fma.rn.f16x2` = **0**, `add.f16x2` = 1440 (`__hadd2`),
  константы на месте: `or ..., 0x64006400` и `add.f16x2 ..., -469703680 (0xE400E400)`.
* `ptxas -v` (13.2, sm_86), путь по умолчанию `GGML_Q4KT_MMV_R=1`:
  T=8 → 84 рег, **0 спиллов**; T=4 → 64 рег, 0; T=2 → 64 рег, 0;
  T=16 → 128 рег, 96 Б spill stores. `minnctapersm` в PTX: T=8→4, T=4→8, T=2→8, T=16→4
  (то есть зажим `Q4KT_MINW` реально применился).
  Опциональный `GGML_Q4KT_MMV_R=2` пока спиллует (T=4 R=2: 756 Б, T=16 R=2: 1368 Б) —
  подсказка зависит только от T, не от R; на дефолтном пути (R=1) спиллов нет.
* На карте ничего не запускалось (карта была занята загрузкой модели).

## Env

| переменная | смысл |
|---|---|
| `GGML_Q4KT_GEMV` | `1` — на CUDA тоже гнать `M==1` через q8_1/dp4a GEMV. Дефолт: HIP — да, CUDA — нет |
| `GGML_Q4KT_MMV_T` | force T = 2/4/8/16 (0 — выключить MMV), по умолчанию T=2 при ncols<=4, иначе T=8 |
| `GGML_Q4KT_MMV_R` | строк на lane, 1 (дефолт) или 2 |
| `GGML_Q4KT_MMV_MAX_M` | максимальный ncols, который ещё идёт в MMV (иначе dequant→f16) |
| `GGML_Q4KT_KSPLIT` | force split-K |
| `GGML_Q4KT_DEBUG` | `1` — печать выбранного ksplit, `>=2` — тайминги каждого op (синхронизирует) |
| `ZLUDA_CC` (`ZLUDA_SM`) | какую compute capability рапортует ZLUDA (дефолт 8.5). PTX собран под compute_86, так что для запуска нужен `ZLUDA_CC=8.6` |
| `GGML_CUDA_DISABLE_GRAPHS`, `GGML_CUDA_PDL`, `ZLUDA_HIP_PATH` | как в `build-cuda\bench_zluda.cmd` |
| `GGML_CUDA_MMDEBUG` | чужая (cublas) инструментация в `ggml-cuda.cu`, к этому патчу отношения не имеет |

## Что осталось проверить на карте

1. `pp512`/`tg128` под ZLUDA с этим патчем против HIP-базлайна (907 / 157) и против
   GEMV-варианта (`GGML_Q4KT_GEMV=1`).
2. Корректность: совпадение выхода с HIP-путём (те же веса, тот же prompt; MMV T=8 +
   split-K — самое вероятное место расхождения из-за порядка суммирования).
3. Что ZLUDA действительно выбирает `v_fma_mix_f32` из PTX `cvt+fma` (раньше мерили
   22456 через дамп ISA — повторить на новом билде).
4. Спиллы на живом компиляторе ZLUDA/LLVM: цифры выше — от ptxas, а на gfx1010
   регистровый аллокатор другой; проверить `kd_parse`/`llvm-objdump` по коду после JIT.
5. `GGML_Q4KT_MMV_R=2` (756/1368 Б спиллов) — либо оставить выключенным, либо
   сделать `Q4KT_MINW` зависящим и от R.
