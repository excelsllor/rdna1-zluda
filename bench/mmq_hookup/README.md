# Q4_K_T MMQ → диспетчер llama.cpp: патч, статика, план замера

Что здесь: **патч**, который подключает уже готовое и уже доказанное MMQ-ядро
(`bench/q4kt_mmq_impl/`) к `ggml_cuda_mul_mat`, **статическая проверка** этого
патча (включая компиляцию обоими компиляторами дерева — hipcc и nvcc) и **точный
план замера на карте**.

Чего здесь нет и не было: дерево llama.cpp **не собиралось** (`ninja` не
запускался ни для `ggml-hip`, ни для `ggml-cuda`), карта не занималась, GPU-лок не
брался, `ggml-cuda.cu` в дереве не менялся — по нему прогонялся только
`git apply --check` и копия в `scratch/` (см. §2). Единственное, что запускалось, —
`hipcc`/`nvcc` **на одном новом файле**, ровно той командной строкой, которую
`ninja -t commands` выдаёт для `mmvq-q4kt.cu`; объекты легли в
`bench/mmq_hookup/static/`, в дерево ничего не записано.

---

## 1. Патч: что он меняет

`llama-cpp-q4kt-mmq.patch` (46.4 КБ, **1 071 добавленная строка, 0 удалённых**):

| файл | ± | что |
|---|---|---|
| `ggml/src/ggml-cuda/mmq-q4kt-common.h` | **+640 / −0** | новое. Ядро-тело `mmq_block` — **тот же файл**, что доказан CPU-моделью (`bench/q4kt_mmq_impl/mmq_q4kt_common.h`), побайтово, кроме: двух `#include` (в дереве — `common.cuh`) и разводки четырёх VALU-примитивов по `__HIP_PLATFORM_AMD__` (AMD: VOP3P asm, CUDA: `__hadd2` / `and+or` / `cvt+fma`) |
| `ggml/src/ggml-cuda/mmq-q4kt.cu` | **+388 / −0** | новое. `__global__ mmq_q4kt_kernel` (4 конфигурации), `mmq_q4kt_reduce`, `q4kt_mmq_pick_ks/q4kt_mmq_launch` (политика split-K из `mmq_q4kt.cu`), обёртка `ggml_cuda_mul_mat_q4kt_mmq()` + `ggml_cuda_q4kt_mmq_enabled()/min_m()` |
| `ggml/src/ggml-cuda/mmq-q4kt.cuh` | **+22 / −0** | новое. Три объявления |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | **+21 / −0** | `#include "ggml-cuda/mmq-q4kt.cuh"` + ветка в `ggml_cuda_mul_mat`: `if (mmq_ok && ggml_cuda_mul_mat_q4kt_mmq(...)) return;` между GEMV-ветвью и MMV-ветвью |

Ни одного удаления и ни одной правки существующих строк — поэтому «выключено»
поведение не может измениться по определению (см. §4).

CMake **не правится**: `ggml/src/ggml-cuda/CMakeLists.txt:118` и
`ggml/src/ggml-hip/CMakeLists.txt:63` собирают `file(GLOB *.cu)` / `*.cuh`, так что
оба новых файла подхватываются сами — но **только после переконфигурирования**
(ровно та причина, по которой в `CMakeLists.txt` уже стоит комментарий
`# touch: forces the GGML_SOURCES_CUDA GLOB ...`). Отсюда `rebuild_cache` в §5.

Применение/откат (из корня дерева):

```
cd /d D:\Ai_Progs\llama.cpp
git apply     D:\Ai_Progs\Zluda\bench\mmq_hookup\llama-cpp-q4kt-mmq.patch
git apply -R  D:\Ai_Progs\Zluda\bench\mmq_hookup\llama-cpp-q4kt-mmq.patch
```

### Где именно вставлена ветка и почему именно там

```
if (src0->type == GGML_TYPE_Q4_K_T) {
    const bool mmv_ok = ...  && ggml_cuda_q4kt_mmv_t() != 0 && ne11 <= ggml_cuda_q4kt_mmv_max_m();
    if (ne11 == 1) { ggml_cuda_mul_mat_vec_q_q4kt(...);       return; }   // GEMV, не тронут
+   const bool mmq_ok = ggml_cuda_q4kt_mmq_enabled() != 0 && ne11 >= ggml_cuda_q4kt_mmq_min_m() && <shape>;
+   if (mmq_ok && ggml_cuda_mul_mat_q4kt_mmq(ctx, src0, src1, dst)) { return; }
    if (mmv_ok)    { ggml_cuda_mul_mat_vec_q_q4kt_multi(...); return; }   // MMV 2..16 токенов
    ... dequant -> f16 -> ggml_cuda_mul_mat(...)                          // старый префилл
}
```

Два отличия от эскиза из `RESULTS.md` §4.1 (`+ if (mmq_ok) ... ` **после** `mmv_ok`),
и оба вынужденные:

1. **После `mmv_ok` эта ветка недостижима на префилле.** `GGML_Q4KT_MMV_MAX_M` по
   умолчанию `1<<30`, а `GGML_Q4KT_MMV_T` — `-1` (авто), то есть `mmv_ok == true`
   для *любого* `ncols`, включая 512. Проверка, поставленная после неё, не
   выполнится ни разу, и A/B «`GGML_Q4KT_MMQ=0|1`» покажет ровно ноль разницы —
   это была бы не «MMQ медленный», а «MMQ не запускался».
2. **Совместимость с `bench/cuda_port_fix/llama-cpp-q4kt-cuda.patch`** (он правит
   строку `if (ne11 == 1)` в 3 строках выше). Проверено: в обе стороны
   `git apply --check` = 0, в том числе после применения CUDA-порта (§2).

Если ядро отказывается от формы (`return false`), поток уходит в `if (mmv_ok)`
строкой ниже, то есть ровно туда, где он был бы без патча.

---

## 2. Статическая проверка

### 2.1 `git apply --check`

Состояние дерева на момент проверки: **CUDA-порт уже применён параллельным
агентом** (`ggml/src/ggml-cuda/mmvq-q4kt.cu`, 22:40 — в файле есть `Q4KT_MINW` /
`Q4KT_STATIC` / ветки `__HIP_PLATFORM_AMD__`), `mmvq-q4kt.cu/.cuh` untracked,
`core.autocrlf=true`. То есть патч проверялся **поверх порта**, а не на голом
дереве — это более сильное условие.

```
D:\Ai_Progs\llama.cpp> git apply --check D:\Ai_Progs\Zluda\bench\mmq_hookup\llama-cpp-q4kt-mmq.patch
(пусто, exit 0)
```

`--ignore-whitespace` **не понадобился**: в рабочей копии CRLF, в патче LF, git
конвертирует сам (та же ситуация, что описана в `bench/cuda_port_fix/README.md`).

Хунки в `ggml-cuda.cu` — `@@ -24,6 +24,7 @@` (include) и `@@ -2615,6 +2615,26 @@`
(диспетчер). Контекст диспетчерского хунка — три строки **после** блока
`if (ne11 == 1) { ... }`, поэтому строка `if (ne11 == 1 && ggml_cuda_q4kt_use_gemv())`,
которую правит CUDA-порт, в него не попадает. Проверено и в обратную сторону:
на голом (непортированном) `mmvq-q4kt.cu` оба патча применяются в любом порядке —
`cuda_port_fix` сам по себе сейчас уже неприменим именно потому, что **уже
применён** (это и печатает `test_apply.py`), а не из-за конфликта с MMQ.

| сценарий (`test_apply.py`) | результат |
|---|---|
| текущее дерево (с портом) → MMQ-патч | **exit 0** |
| результат применения == `patch-src/ggml-cuda.cu.new` | **побайтово**, 307 861 Б / 7 258 строк |
| три новых файла легли в `ggml/src/ggml-cuda/` | ok / ok / ok |
| `cuda_port_fix` на текущем дереве | exit 1 — «уже применён», ожидаемо |

Первая версия диспетчерского хунка (сгенерированная difflib) цеплялась контекстом
за `if (ne11 == 1) {` — на непортированном дереве это давало
взаимоисключающие патчи. Поэтому хунки теперь строятся вручную, по якорям, и
контекст не содержит строк, которые правит CUDA-порт.

### 2.2 Компиляция обоими компиляторами дерева

`static_check.ps1` берёт командную строку из `ninja -C <build> -t commands
<target>` (то есть **ровно** ту, которой дерево соберёт этот файл, со всеми
`-DGGML_*`, `--offload-arch=gfx1010` / `--generate-code arch=compute_86`), меняет
только `-c <src>` и `-o <obj>`, добавляет `-I .../ggml-cuda` и `-Xptxas -v`.
Компилируется `patch-src/mmq-q4kt.cu`; проверено, что патч ставит в дерево
**тот же текст** (после нормализации окончаний строк: `core.autocrlf=true`
запишет CRLF, содержимое побайтово совпадает с `patch-src/*`).

```
hipcc  (build-scratch, gfx1010) : exit 0, 595 warnings — все из заголовков дерева,
                                 ни одного из mmq-q4kt.{cu,cuh,common.h}
nvcc   (build-cuda, compute_86) : exit 0
```

Ресурсы из полученного `gfx1010`-объекта (`kd_parse.py`, 128 потоков/блок) —
**совпадают с числами анализа** `bench/q4kt_mmq_impl/RESULTS.md` §2, то есть
патч не изменил ядро:

```
kernel                                  VGPR  SGPR   priv   waves/SIMD  limiter
<128,16,128>  (dst, default cfg 0)       64    30     524 B   16/20      VGPR
<128,16,128>  (SPLIT=1, split-K)         64    30     524 B   16/20      VGPR
<128,16,256>  (cfg 1)                    64    30     140 B   16/20      VGPR (14 по LDS)
<128, 8,128>  (cfg 2, safe)              48    30     216 B   20/20      waves/SIMD cap
mmq_q4kt_reduce                            6    15       0 B   20/20      waves/SIMD cap
```

`priv` 524/140/216 Б — это и есть 155/75/56 слотов спилла из отчёта (цена капа
64 VGPR). CUDA-плечо того же файла (`-Xptxas -v` по PTX, `static/cuda_ptxas.txt`):

```
<128,16,128,SPLIT=0>  128 regs, 0 spill        <128,16,256>  128 regs, 0 spill
<128,16,128,SPLIT=1>  128 regs, 0 spill        <128, 8,128>  102 regs, 0 spill
mmq_q4kt_reduce        39 regs, 0 spill
PTX: cvt.f32.f16 28736, fma.rn.f32 15232, fma.rn.f16 0, fma.rn.f16x2 0, add.f16x2 512
.minnctapersm 4  (MMQ_MINW зажал 16/20 в 4 — 128 потоков × 16 блоков/SM не бывает)
```

`fma.rn.f16*` = 0 — fp16-аккумулятора нет, как и в MMV-порте; ядро считает в fp32.

Счёт инструкций по тому же `gfx1010`-ассемблеру (`isa_count2.py --groups`,
`static/isa_count.txt`) — те же сырые числа, что в отчёте анализа, то есть в дерево
попал ровно тот код, который мерили:

```
q4kt<128,16,128,1,0,16>   тело 6719 инстр  ->  52.5 /группу   (+0.9 fill = 53.4)
q4kt<128,16,256,1,0,16>   тело 6384 инстр  ->  49.9 /группу   (+1.3 fill = 51.2)
q4kt<128,8,128,1,0,20>    тело 3649 инстр  ->  57.0 /группу   (+0      = 57.0)
```

6 719 инструкций × 8 Б = **53.8 КБ тела** — это и есть «54 КБ > 32 КБ L1I» из §6.1.

Скрипт запускается так:

```
powershell -NoProfile -File bench\mmq_hookup\static_check.ps1           :: оба
powershell -NoProfile -File bench\mmq_hookup\static_check.ps1 -Hip      :: только HIP
powershell -NoProfile -File bench\mmq_hookup\static_check.ps1 -Cuda     :: только CUDA
```

Найденные им **настоящие** ошибки CUDA-плеча (обе исправлены до финального патча,
обе видны только nvcc, hipcc их не замечает):

1. `__builtin_memcpy` в `mmq_pack_h2` — nvcc его не знает → на CUDA-пути бит-каст
   через `union`.
2. `template __global__ void ...<..., MMQ_MINW(nt,w)>(...)` — nvcc отвергает
   явную инстанциацию, у которой аргумент записан через макрос, сворачивающийся в
   условное выражение («no instance of function template ... matches the specified
   type») → список инстанциаций убран совсем, четыре конфигурации инстанциируются
   неявно из четырёх вызовов `mmq_launch_one<>` (hipcc генерирует те же 4 ядра +
   reduce, что и раньше — см. таблицу выше).

### 2.3 Символы, типы, аллокатор

| проверка | результат |
|---|---|
| все три символа объявлены в `mmq-q4kt.cuh`, который включён и в `ggml-cuda.cu`, и в `mmq-q4kt.cu` | да (`ggml_cuda_q4kt_mmq_enabled`, `ggml_cuda_q4kt_mmq_min_m`, `ggml_cuda_mul_mat_q4kt_mmq`) |
| `-Wmissing-declarations/-Wmissing-prototypes` (они в командной строке дерева) | не срабатывают: у трёх внешних есть объявления, `q4kt_mmq_launch`/`q4kt_mmq_pick_ks`/`mmq_launch_one` — `static` |
| `int64_t` для strides сведён к `int` **с проверкой диапазона** | `x_s1`, `dst_stride`, `nrows`, `nkb`, `ncols` проверяются на `INT_MAX` до запуска, иначе `return false` |
| `ggml_cuda_pool_alloc<float>` для partials | как в MMV: `partials.alloc(ctx.pool(), (size_t) ks*ncols*nrows)` только при `ks > 1`, `partials.get()` иначе `nullptr` |
| `ctx.stream()` / `ctx.device` / `ggml_cuda_info().devices[].nsm` | как в `ggml_cuda_mul_mat` и `mmq`-путях |
| stream-порядок | ядро и reduce запускаются в `ctx.stream()` подряд, без синхронизаций (кроме `GGML_Q4KT_DEBUG=2`) |

---

## 3. Контракт ядра и как диспетчер его проверяет

### 3.1 `q4kt_mmq_launch(...)` — аргументы по порядку

```cpp
int q4kt_mmq_launch(const void * qsT, const void * metaT,
                    const float * x, float * dst, float * partials,
                    int N, int nkb, int M,
                    int x_s1, int dst_stride,
                    int ks, int cfg, int nsm, cudaStream_t stream);
```

| # | аргумент | смысл | откуда берётся в обёртке |
|---|---|---|---|
| 1 | `qsT` | плоскость qs, `uint4 qsT[(kb*8+g)*N + row]` | `src0->data` |
| 2 | `metaT` | плоскость meta, `uint4 metaT[kb*N + row]` | `qsT + 8*nkb*nrows*16` (байт) |
| 3 | `x` | активации `[M][K]` f32 | `(const float *) src1->data` |
| 4 | `dst` | результат `[M][N]` f32 | `(float *) dst->data` |
| 5 | `partials` | `[ks][M][N]` для split-K, иначе `nullptr` | `ggml_cuda_pool_alloc<float>` |
| 6 | `N` | `nrows` = `src0->ne[1]` | `src0->ne[1]` |
| 7 | `nkb` | `K/256` = `src0->ne[0]/QK_K` | `src0->ne[0]/QK_K` |
| 8 | `M` | `ncols` = `src1->ne[1]` | `src1->ne[1]` |
| 9 | `x_s1` | шаг строки активаций (в float) | `src1->nb[1]/sizeof(float)` |
| 10 | `dst_stride` | шаг строки dst (в float) | `dst->nb[1]/sizeof(float)` |
| 11 | `ks` | split-K; `<= 0` → политика `q4kt_mmq_pick_ks()` | `GGML_Q4KT_MMQ_KS` или 0 |
| 12 | `cfg` | 0=`128/16/128`, 1=`128/16/256`, 2=`128/8/128` | `GGML_Q4KT_MMQ_CFG` (0) |
| 13 | `nsm` | CU/CU-число для политики ks | `ggml_cuda_info().devices[ctx.device].nsm` |
| 14 | `stream` | поток | `ctx.stream()` |

Возврат: фактический `ks` (>0) либо `-1`, если `ks > 1`, а `partials == nullptr`
(обёртка это трактует как «не смог» → `false`).

Формулы сетки (внутри): `grid = (ceil(N/128), ceil(M/M_TILE), ks)`,
`block = 128`, `shmem = M_TILE*K_TILE*2 + M_TILE*(K_TILE/32)*4` байт
(4160 Б для cfg 0, 8320 Б для cfg 1, 2080 Б для cfg 2). Reduce:
`grid = (ceil(N/256), M)`, `block = 256`.

### 3.2 Жёсткие ограничения и где они проверяются

| ограничение | почему | проверка в обёртке | что если нарушено |
|---|---|---|---|
| `K % 256 == 0` (`ne00 % QK_K`) | k-блок = 256 значений, `K_TILE` делит его | `ne00 % QK_K != 0 → false` | dequant-фолбэк |
| `ncols >= 17` | ниже MMV выигрывает по построению (см. §6.5) | `ncols < ggml_cuda_q4kt_mmq_min_m() → false` (и в диспетчере) | MMV |
| `src0->ne[2] == ne[3] == 1` | 3-D (MoE) не подключён | `→ false` | MMV/dequant |
| `src1->ne[2] == ne[3] == 1`, `nb[0] == 4` | активации считаются 2-D f32 | `→ false` | MMV/dequant |
| `dst->nb[0] == 4` | запись скалярная, но шаг в float | `→ false` | dequant |
| `x_s1 >= K`, `x_s1 % 4 == 0` | чтения активаций — `float4` (16 Б) | `→ false` | dequant |
| `(uintptr_t)src0->data & 15 == 0`, `(uintptr_t)src1->data & 15 == 0` | `uint4`/`float4` | `→ false` | dequant |
| `dst_stride >= nrows` | строки dst не перекрываются | `→ false` | dequant |
| все `int` не переполняются | аргументы ядра — `int` | `> INT_MAX → false` | dequant |
| `ks*ncols*nrows` не гигантское | partials — `float[ks][M][N]` | `> 1<<26` элементов → `ks = 1` | — |

**`nrows % 128` и `ncols % 16` НЕ требуются** — и это не предположение: в CPU-модели
прогнаны `N = 37, 40, 45, 200` и `M = 5, 11, 16, 17` при `K = 256, 512, 1280, 2048`
(`cpu_proof.txt`), плюс one-hot 177 920 проб с `max|d| = 0`. Хвостовая строка
клэмпится (`mmq_row`: `ok = rr < N`, читается грань `N-1`), хвостовой токен
зануляется (`j < M` в стадии LDS), запись — только под `ok[r] && j < M`. Поэтому
clamp'ы внутри ядра, а не assert'ы снаружи.

Важное следствие: **ни один отказ не ассертит**. Все проверки — это `return false`,
после чего диспетчер идёт в MMV/деquant. Единственный путь, где мог бы быть
`GGML_ASSERT`, — `src0->type != Q4_K_T`: и он тоже `return false`, хотя вызвать
функцию с другим типом невозможно (ветка внутри `if (type == Q4_K_T)`).

### 3.3 Что ядро ждёт от `src0->data` (раскладка)

```
qs-плоскость  : 8*nkb*nrows*16 Б, uint4[(kb*8+g)*N + row], g = 2c+hh
meta-плоскость: nkb*nrows*16 Б,   uint4[kb*N + row] = {fp16 d, fp16 dmin, u8 sc[12]}
metaT = qsT + 8*nkb*nrows*16
```

То же, что у MMV (`mmvq-q4kt.cu:629-630`) — обе стороны читают `src0->data`
одинаково, поэтому «другой» раскладки тут появиться не может.

---

## 4. Как включается и что происходит при выключенном флаге

| env | по умолчанию | смысл |
|---|---|---|
| `GGML_Q4KT_MMQ` | **0** | `1` — префилл (`ncols >= 17`) идёт в MMQ. Не задан/`0` — всё как раньше |
| `GGML_Q4KT_MMQ_MIN_M` | 17 | минимальный `ncols` для MMQ (`17` = «строго > 16») |
| `GGML_Q4KT_MMQ_CFG` | 0 | 0=`128/16/128` (16 волн, 4.2 КБ LDS), 1=`128/16/256` (14 волн по LDS), 2=`128/8/128` (20 волн, 48 VGPR) |
| `GGML_Q4KT_MMQ_KS` | 0 | 0 — политика `5*nsm`; иначе форсировать split-K (1 = выключить) |
| `GGML_Q4KT_DEBUG` | — | `>=2` — печать `q4kt MMQ: nrows=... ncols=... ks=... cfg=... us` на каждый op (синхронизирует) |

**Байт-в-байт при выключенном флаге.** Механизм, а не обещание:

1. `mmq_ok` начинается с `ggml_cuda_q4kt_mmq_enabled() != 0`; при незаданном env
   это `false`, и остальные операнды (включая `min_m()`) не вычисляются благодаря
   `&&` — ни одного лишнего вызова, ни одной аллокации, ни одного запуска ядра.
2. В `ggml_cuda.cu` **нет удалённых и нет изменённых строк** (`+21/−0`): `mmv_ok`,
   GEMV-ветка, MMV-ветка и dequant-фолбэк — тот же текст, что был.
3. В новом файле нет статических инициализаторов (все `static int` — внутри
   функций), нет `__attribute__((constructor))`, нет изменения глобального
   состояния. Единственный наблюдаемый эффект — одно предсказуемое сравнение
   `static int` на каждый `MUL_MAT` типа `Q4_K_T`.
4. Ядра (4 инстанциации) попадают в модуль, но не запускаются: время загрузки
   модуля — единственная «цена» выключенного флага.

Проверка этого на живой сборке — §5.4 (PPL `-b 1` обязан быть ровно 2.6599, tg128
не должен сдвинуться вообще).

---

## 5. План замера (команды)

Всё ниже — для **native HIP** (`build-scratch`), потому что именно там числа
«~900 сейчас» (pp512 907) и там же MMQ-ядро исполняется как задумано (VOP3P asm).
Для ZLUDA/`build-cuda` — §5.6.

Модель: `D:\models_llm\gemma-side-cand.gguf` (108 тензоров `Q4_K_T`, 942 МБ,
`token_embd` намеренно оставлен `Q4_K`). Формы `Q4_K_T` в ней:

| K | N | nkb | bx (N/128) | блоков при M=512 | ks по политике |
|---|---|---|---|---|---|
| 2048 | 16384 | 8 | 128 | 4096 | 1 |
| 2048 | 2048 | 8 | 16 | 512 | 1 |
| 2048 | 256 | 8 | 2 | 64 | **4** |
| 16384 | 2048 | 64 | 16 | 512 | 1 |

То есть на pp512 только 27 маленьких тензоров (`attn_k/v`, 288 КБ каждый) уйдут в
split-K; если это окажется дороже, чем польза — `GGML_Q4KT_MMQ_KS=1`.

### 5.1 Применить и собрать

```bat
cd /d D:\Ai_Progs\llama.cpp
git apply --check D:\Ai_Progs\Zluda\bench\mmq_hookup\llama-cpp-q4kt-mmq.patch
git apply         D:\Ai_Progs\Zluda\bench\mmq_hookup\llama-cpp-q4kt-mmq.patch
git status --porcelain
::   M  ggml/src/ggml-cuda/ggml-cuda.cu
::  ??  ggml/src/ggml-cuda/mmq-q4kt.cu
::  ??  ggml/src/ggml-cuda/mmq-q4kt.cuh
::  ??  ggml/src/ggml-cuda/mmq-q4kt-common.h

:: glob'ы CMake вычисляются на конфигурации -> без этого новые файлы не попадут в сборку
cmd /c '"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul && ninja -C D:\Ai_Progs\llama.cpp\build-scratch rebuild_cache'
cmd /c '"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul && ninja -C D:\Ai_Progs\llama.cpp\build-scratch ggml-hip llama-bench llama-perplexity test-backend-ops'
```

Если `git apply` упадёт из-за правок параллельного агента в `ggml-cuda.cu`
(контекст диспетчера), есть три выхода по возрастанию усилий: `git apply -3`
(трёхсторонний, нужен blob в индексе — тут не сработает, файл modified),
`patch -p1 --fuzz=3 < ...patch`, или перегенерировать патч **на дереве без моего
патча**: `py -3.11 bench\mmq_hookup\make_patch.py` (скрипт сам возьмёт текущий
`ggml-cuda.cu`, найдёт два якоря и пересчитает номера строк; текст вставки не
меняется). Откат — `git apply -R ...patch` (новые файлы удаляются, `ggml-cuda.cu`
возвращается).

Ожидание: `mmq-q4kt.cu.obj` компилируется один раз, ~1–3 мин (4 больших
развёрнутых тела); `ggml-hip.dll` линкуется. Ошибок быть не должно — этот же файл
уже собран командой из этого же `build.ninja` (§2.2).

### 5.2 Проверить, что маршрут включился (30 секунд, до всякой скорости)

```bat
set GGML_Q4KT_MMQ=1
set GGML_Q4KT_DEBUG=2
build-scratch\bin\llama-bench.exe -m D:\models_llm\gemma-side-cand.gguf -ngl 99 -fa 0 -p 32 -n 1 -r 1
```

Ожидание в stderr: ~108 строк на проход, вида

```
q4kt MMQ: nrows=  16384 nkb= 8 ks=1 ncols= 32 cfg=0     ... us   ... GB/s
q4kt MMQ: nrows=    256 nkb= 8 ks=8 ncols= 32 cfg=0     ... us   ... GB/s
```

Если строк нет — MMQ не включился (проверять `GGML_Q4KT_MMQ`, `ncols`, `MMQ_MIN_M`);
если есть строки с `ncols= 32`, но `pp32` не изменился — ядро работает, но не
выигрывает (см. §6).

### 5.3 Корректность: `test-backend-ops`

```bat
build-scratch\bin\test-backend-ops.exe -o MUL_MAT -p "type_a=(q4_K|q6_K)"
```

Ожидание (база, зафиксирована в `bench/q4kt/RESULTS.md` §2): **242 кейса, 206 OK,
0 FAIL**. Прогнать дважды — с `GGML_Q4KT_MMQ=0` и `=1`; числа должны совпасть.
Оговорка: этот фильтр — про `q4_K`/`q6_K`, тип `Q4_K_T` в него не попадает, поэтому
дополнительно (если тип есть в таблице теста):

```bat
build-scratch\bin\test-backend-ops.exe -o MUL_MAT -p "type_a=q4_K_T"
```

— это единственный тест, который сравнивает MMQ с эталоном на *всех* формах
`ncols`, включая хвосты; `GGML_Q4KT_DEBUG=1` при этом полезен, чтобы видеть, что
путь действительно MMQ.

### 5.4 Качество: PPL (два разных гейта)

```bat
:: (a) выключенный флаг обязан дать ровно записанное число (бит-в-бит)
set GGML_Q4KT_MMQ=0
build-scratch\bin\llama-perplexity.exe -m D:\models_llm\gemma-side-cand.gguf -c 512 -b 1   --chunks 1 -ngl 99 -fa 0
::   ожидание: PPL = 2.6599

:: (b) включённый флаг: MMQ реально считается (ncols=512)
set GGML_Q4KT_MMQ=1
build-scratch\bin\llama-perplexity.exe -m D:\models_llm\gemma-side-cand.gguf -c 512 -b 512 --chunks 1 -ngl 99 -fa 0
::   ожидание: PPL ≈ 2.6726 (число MMV-пути при -b 512), допуск ±0.01
::   мусор в ядре дал бы >= 2.8 или NaN — так ловился баг пустых split-K срезов
```

Почему два: `-b 1` идёт через GEMV и **не трогает** MMQ — это гейт «ничего не
сломал»; `-b 512` идёт через MMQ — это гейт «ядро считает правильно». Число
2.6599 — из `bench/q4kt/RESULTS.md` (там же 2.6726 для MMV `-b 512` и 2.6828 для
dequant-пути `-b 512`).

### 5.5 Скорость: A/B в одном окне

Правило проекта: дрейф машины ~3% за сессию, поэтому только чередование в одном
окне, по 3 раунда на плечо, медиана.

```bat
set MODEL=D:\models_llm\gemma-side-cand.gguf
set LB=build-scratch\bin\llama-bench.exe

:: A: база — префилл через MMV (то, что есть сейчас)
set GGML_Q4KT_MMQ=0
%LB% -m %MODEL% -ngl 99 -fa 0 -p 512 -n 128 -r 3

:: B: MMQ
set GGML_Q4KT_MMQ=1
%LB% -m %MODEL% -ngl 99 -fa 0 -p 512 -n 128 -r 3

:: C (контроль): старый dequant-префилл, чтобы отделить «MMQ vs f16» от «MMQ vs MMV»
set GGML_Q4KT_MMQ=0
set GGML_Q4KT_MMV_MAX_M=16
%LB% -m %MODEL% -ngl 99 -fa 0 -p 512 -n 128 -r 3
```

Повторить A→B→C три раза подряд в одном окне. Кривая по M (одна команда):

```bat
set GGML_Q4KT_MMQ=1
%LB% -m %MODEL% -ngl 99 -fa 0 -p 16,32,64,128,256,512,1024 -n 128 -r 3
```

Свип конфигурации (кто выигрывает — 16 волн/4.2 КБ или 14 волн/8.7 КБ — решает карта):

```bat
set GGML_Q4KT_MMQ=1 & set GGML_Q4KT_MMQ_CFG=1
%LB% -m %MODEL% -ngl 99 -fa 0 -p 512 -n 128 -r 3
set GGML_Q4KT_MMQ_CFG=2
%LB% -m %MODEL% -ngl 99 -fa 0 -p 512 -n 128 -r 3
```

### 5.6 ZLUDA-плечо (`build-cuda`), если он тоже нужен

CMake-глоб там тот же, поэтому: `git apply` (если ещё не) →
`ninja -C build-cuda rebuild_cache` → `build-cuda\bench_zluda.cmd
build-cuda\bin\llama-bench.exe -m ... -ngl 99 -fa 0 -p 512 -n 128 -r 3`
(обёртка ставит `ZLUDA_HIP_PATH`, `GGML_CUDA_DISABLE_GRAPHS=1`, `GGML_CUDA_PDL=0`;
`ZLUDA_CC=8.6` — PTX собран под compute_86). Важно: CUDA-плечо этого патча
компилируется на интринсиках (без AMD-asm) — проверено nvcc (§2.2), но **на карте
не запускалось ни разу**; если под ZLUDA что-то пойдёт не так, самый быстрый способ
изолировать — `-DMMQ_HAVE_KERNEL=0` (одна директива в `mmq-q4kt.cu`): обёртка
начинает возвращать `false`, путь уходит в MMV, HIP-плечо не затрагивается.

### 5.7 Критерии приёмки

| # | гейт | порог |
|---|---|---|
| 1 | `GGML_Q4KT_DEBUG=2` | строки `q4kt MMQ:` есть и их ~108 на проход |
| 2 | PPL `-b 1`, флаг off | **ровно 2.6599** |
| 3 | PPL `-b 512`, флаг on | **2.6726 ± 0.01** (и никогда ≥ 2.8) |
| 4 | `test-backend-ops` | 206 OK / 0 FAIL, одинаково с флагом on и off |
| 5 | tg128 | **не меняется** (157.4…157.8): MMQ не касается `ncols < 17` |
| 6 | pp512 | если ≥ 950 (+5% к 907) — направление верное; 1180–1250 — прогноз; < 907 — выключать (флаг off, ничего откатывать не надо) |
| 7 | pp16…pp64 | не должны просесть: там MMV (порог 17) |

Прогноз из `RESULTS.md` §3: потолок по инструкциям ~1180–1250 tok/s; ближайшая
цель — 835.6 (×1.042 к базе Q4_K 819.2) покрывается уже одним сокращением счёта
инструкций при неизменной issue-эффективности. Пессимистичный сценарий — падение
эффективности ниже 0.53 из-за спиллов и I-cache (см. §6.1/§6.2).

---

## 6. Риски, видимые статически

### 6.1 Тело 54 КБ > 32 КБ L1I (главный риск)

Полностью развёрнутое тело k-блока — 6 719 инструкций ≈ 54 КБ на конфигурацию, а
instruction cache у gfx10 — 32 КБ. Если карта промахивается по I-cache на каждом
k-блоке, выигрыш съедается. Лечится `#pragma unroll 1` на цикле `hh` (тело ~2 200
инструкций ≈ 18 КБ), но тогда счёт инструкций надо мерить динамически
(`isa_count2.py` для свёрнутых циклов не годится — в `RESULTS.md` §4.3 это уже
зафиксировано). Проверять по `pp512` и по `GGML_Q4KT_MMQ_CFG=1` (у него другое
тело/LDS-соотношение).

### 6.2 155 слотов спилла у `<128,16,128>`

Прямая цена капа 64 VGPR (2.4 инструкции на группу из 53.4). Вариант `cfg=1`
(`<128,16,256>`) имеет 75 слотов (140 Б), но 8.7 КБ LDS → **14 волн вместо 16**.
Вариант `cfg=2` (`<128,8,128>`) — 48 VGPR/20 волн, но 57.0 инструкций. Все три
собраны и лежат в патче; выбирать замером (`GGML_Q4KT_MMQ_CFG`), а не рассуждением.

### 6.3 LDS ограничивает occupancy

`cfg=0`: 4 160 Б/блок → 16 волн (по VGPR тоже 16) — паритет.
`cfg=1`: 8 320 Б/блок → 7 блоков/CU → **14 волн по LDS**, то есть VGPR-кап 16 волн
не реализуется. `cfg=2`: 2 080 Б → 20 волн.

### 6.4 `supports_op` не знает про ограничения MMQ

`ggml_backend_cuda_supports_op` для `MUL_MAT` с `Q4_K_T` возвращает `true` для
любого `ncols` (проверяется только `a->type`, `b->nb[0]`). Значит бэкенд обещает
посчитать форму, которую MMQ может и отказаться брать. Сейчас это безопасно:
отказ = `return false` → MMV/dequant. Но **если когда-нибудь MMQ станет
единственным путём** (dequant уберут), в `supports_op` придётся добавить
`ne00 % QK_K == 0`, 2-D `src1`, `nb[0] == sizeof(float)` и выравнивание — иначе
бэкенд возьмёт форму, которую не умеет, и это будет `abort`, а не фолбэк.

Там же лежит и «тихая» часть риска: у `test-backend-ops` фильтр `type_a=(q4_K|q6_K)`
`Q4_K_T` не покрывает, поэтому 206/206 сами по себе **не** доказывают корректность
MMQ — нужен `-p "type_a=q4_K_T"` или PPL (§5.3/§5.4).

### 6.5 Формы с малым `ncols`: там MMV выигрывает

MMV читает веса один раз на 2…16 токенов, LDS у него втрое меньше, а MMQ платит
за стадию LDS и за 16 аккумуляторов на lane. Поэтому порог 17 зашит и в диспетчер,
и в обёртку. Если его опустить (`GGML_Q4KT_MMQ_MIN_M=2`), на `pp2…pp16` станет
хуже (по замерам MMV: pp2 208.1, pp4 325.7, pp8 389.0 — против них MMQ с M_TILE=16
будет простаивать). Обратная ошибка тоже возможна: на `pp17…pp32` MMQ уже
включается, но выигрыш там минимален — смотреть кривую из §5.5.

### 6.6 Split-K на 27 маленьких тензорах

При `ncols=512`, `nrows=256` политика даёт `ks=4` (64 блока < 5·40): лишний
проход reduce и 2 МБ partials на тензор 288 КБ. Может быть и плюсом (1.6 блока/CU →
6.4), и минусом (два запуска вместо одного на 288 КБ данных). Лечится
`GGML_Q4KT_MMQ_KS=1`; решать по `GGML_Q4KT_DEBUG=2` (время на op).

### 6.7 Выравнивание активаций — тихий фолбэк

Ядро читает `x` как `float4`. Если `src1` окажется view'ом с `nb[1] % 16 != 0` или
с base не по 16 Б, обёртка **молча** отдаст форму в MMV — снаружи это выглядит как
«MMQ почему-то не ускорил». Диагностика: `GGML_Q4KT_DEBUG=2` показывает, какие
`nrows/ncols` реально пошли в MMQ (строки `q4kt MMQ:`), а каких нет.

### 6.8 `dst_stride`/`x_s1` — int

Если когда-нибудь появится тензор с `nb[1]/4 > 2^31` (невозможно на этой карте),
обёртка откажется. Это осознанно: ядро принимает `int`.

### 6.9 Первый запуск: что может пойти не так

1. **Пустая выдача `q4kt MMQ:`** — маршрут не включился (`GGML_Q4KT_MMQ` не тот,
   `ncols < 17`, или `MMQ_MIN_M` переопределён). Проверять §5.2 до всякой скорости.
2. **`GGML_Q4KT_DEBUG=2` сам по себе синхронизирует** каждый op — на нём нельзя
   мерить скорость, только смотреть, что путь тот.
3. **Мусор в результатах** (PPL ≥ 2.8 или NaN) — сначала `test-backend-ops` с
   `type_a=q4_K_T`, потом `GGML_Q4KT_MMQ_CFG=2` (у него M_TILE=8 — другой
   код-путь: если он чист, а cfg=0 нет, дело в M_TILE=16); затем `KS=1`
   (единственный подозрительный участок — reduce).
4. **Зависание/сброс карты** — маловероятно (все обращения в пределах тензоров и
   проверены CPU-моделью), но первый прогон лучше делать `-p 32 -n 1`, а не `-p 512`.
5. **Первый вызов дольше обычного** — модуль вырос на 4 кода (54 КБ ISA каждый);
   под ZLUDA это ещё и JIT PTX→LLVM на 4 телах, то есть первый `pp512` может
   занять секунды. Мерить только со второго прогона.
6. **`rebuild_cache` забыт** → `mmq-q4kt.cu` не попал в сборку, и линковка
   падает на `undefined symbol ggml_cuda_mul_mat_q4kt_mmq`. Это самая вероятная
   ошибка первого запуска; лечится одной командой из §5.1.

### 6.10 Чего в патче сознательно нет

* `nrows % 128`/`ncols % 16` ассертов нет — хвосты обрабатываются в ядре.
* MoE/`MUL_MAT_ID` для `Q4_K_T` не подключён (3-D отсекается в обёртке).
* `GET_ROWS` не тронут (там свой путь, `ggml_cuda_get_rows_q4kt`).
* Второй проход «доквантовать в f16 и вызвать обычный mul_mat» как *фолбэк внутри
  MMQ* не делается: этим занимается диспетчер строкой ниже.

---

## 7. Файлы каталога

```
llama-cpp-q4kt-mmq.patch        сам патч (3 новых файла + 2 хунка в ggml-cuda.cu)
patch-src/mmq-q4kt-common.h     то, что патч кладёт в дерево (генерируется из
patch-src/mmq-q4kt.cu           bench/q4kt_mmq_impl/, чтобы не переписывать 584
patch-src/mmq-q4kt.cuh          строки руками)
patch-src/ggml-cuda.cu.new      ожидаемый результат применения (для побайтовой сверки)

make_common_header.py           генерирует patch-src/mmq-q4kt-common.h (9 правок)
make_patch.py                   собирает патч; хунки в ggml-cuda.cu строятся по якорям
test_apply.py                   git apply --check на дереве + побайтовая сверка +
                                определение состояния CUDA-порта (дерево не меняет)
static_check.ps1                hipcc/nvcc ровно командой из ninja + kd_parse
static/apply_checks.txt         вывод test_apply.py (as-run)
static/hip_build.log            hipcc: 595 warnings из заголовков дерева, 0 ошибок
static/cuda_build.log           nvcc: 0 ошибок
static/cuda_ptxas.txt           ptxas -v по PTX CUDA-плеча (regs/спиллы/счёт инструкций)
static/isa_count.txt            isa_count2.py по gfx1010-ассемблеру патча
static/*.o, *.hsaco, *.ptx      объекты, на которых это всё посчитано
gguf_types.py                   быстрый дамп типов/форм тензоров в .gguf (без GPU)
```

Воспроизвести статику целиком:

```
py -3.11 bench\mmq_hookup\make_common_header.py
py -3.11 bench\mmq_hookup\make_patch.py
py -3.11 bench\mmq_hookup\test_apply.py
powershell -NoProfile -File bench\mmq_hookup\static_check.ps1
```
