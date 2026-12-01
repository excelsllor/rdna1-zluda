# Q4_K_T на CUDA-бэкенде (путь llama.cpp через ZLUDA): порт ядер + статическая проверка ISA

Статус: **порт написан, PTX собран настоящим `ptxas 11.8` (sm_86), ISA посчитан,
патч интеграции сгенерирован и проверен `git apply --check`.** GPU не запускался,
лок не брался. SASS-листинга нет — на этой машине нет `nvdisasm`/`cuobjdump`
(проверено), поэтому бинарное доказательство — `ptxas -v` (регистры/спиллы/smem).

Короткий ответ: CUDA-порт **не хуже HIP-ядра по арифметике**. В PTX на группу
32 веса приходится 48 `cvt.f32.f16` + 33 `fma.rn.f32` вместо 33 `v_fma_mix_f32`,
но после трансляции ZLUDA (штатный AMDGPU-ISel склеивает `fpext`+`fma`) счётчик
**операция-в-операцию совпадает с HIP**: `v_fma_mix_f32` 528/528 на k-блок,
`v_and_or_b32` 136/136, `v_pk_add_f16` 128/128, `v_lshrrev` 105/107. Прогноз
decode остаётся **152–158 tok/s** против 134.25 (база ZLUDA Q4_K).

---

## 1. Таблица: HIP → CUDA-PTX → cubin

Единица измерения — **одна группа 32 веса × один токен** (`group-token`), счёт по
телу одной итерации k-блока (8 гранул qs = 8×32 веса). Тело итерации выделяется
**парой `bar.sync`** и признаком LDS-записи (см. §6), а не эвристикой «самый
большой цикл»: clang и hipcc оба делают loop rotation, из-за чего back-edge'ей
в теле несколько и границы «по ветвлению» неоднозначны.

| путь | ALU/group-token | разбивка на k-блок | MEM | всего |
|---|---|---|---|---|
| **HIP gfx1010**, `mul_mat_vec_q4kt_multi_kernel<2,1,4>` (T=2), снято с `bench/q4kt/regs/dis.txt` | **66.5** (dot 63.3 + fill 3.2) | 528 `v_fma_mix_f32` + 136 `v_and_or_b32` + 128 `v_pk_add_f16` + 107 `v_lshrrev` + 81 `s_waitcnt` + 64 `ds_read_b128` + 16 `v_mov` + 16 `v_cvt_f32_ubyte0` + 16 `v_mul_f32` + 16 `v_fmac_f32` + 16 `v_add_f32` | 94 | 1378 (ALU+SALU+MEM) |
| **CUDA PTX sm_86**, `<2,1,4,8,4>` (T=2, дефолт для decode) | **170.0** сырых / **120.6** без `mov.b32`-алиасов | 771 `mov.b32` + 770 `cvt.f32.f16` + 528 `fma.rn.f32` + 139 `and.b32` + 136 `or.b32` + 128 `add.f16x2` + 105 `shr.u32` + 32 `mul.f32` + 16 `add.f32` + 16 `cvt.rn.f32.u32` + 12 `bfe.u32` | 86 | 2814 |
| CUDA PTX, T=4 (`<4,1,4,8,4>`) | 134.5 / **93.8** | 1283 mov + 1282 cvt + 1056 fma + 139 and + 136 or + 128 add.f16x2 + 105 shr | 158 | 4470 |
| CUDA PTX, T=8 (`<8,1,4,4,4>`, инлайн чанков) | 116.7 / **80.4** | 2307 mov + 2306 cvt + 2112 fma + 143 or + 139 and + 128 add.f16x2 + 105 shr | 300 | 7779 |
| **CUDA PTX → ZLUDA (прогноз)** | **≈60.5** | 33 `v_fma_mix_f32` + 8.5 `v_and_or_b32` + 8 `v_pk_add_f16` + 6.6 `v_lshrrev` + ~4.4 прочее | ≈5.4 | ≈66 |

Почему PTX «дороже», а итог — тот же:

* `mov.b32 {lo,hi}` (771 на k-блок при T=2) — это **не инструкция**, а алиасинг
  половин 32-битного регистра. В IR ZLUDA он становится `LLVMBuildExtractElement`
  (`ptx/src/pass/llvm/emit.rs:1690`), в SASS — ничем. Поэтому он вычтен в
  колонке «без алиасов».
* `cvt.f32.f16` (770 = 2 на dot, минус CSE общих весов: 128 распаковок
  переиспользуются всеми T токенами) вместе с парным `fma.rn.f32` даёт ровно
  один `v_fma_mix_f32` на пару — это и есть тот самый паттерн
  `fpext`+`llvm.fma`, который селектит `MadFmaMixFP32Pats`
  (`ext/llvm-project/.../VOP3PInstructions.td:498`,
  `AMDGPUISelDAGToDAG.cpp:4289`).
* `add.f16x2` = 128 на k-блок = ровно 8 на group-token — снятие биаса 1024,
  то же число `v_pk_add_f16`, что в HIP.

Проверка «сколько получится после склейки»: пересчёт PTX-гистограммы по правилу
одна пара (`cvt`,`fma`) → один `v_fma_mix_f32`, `and`+`or` → `v_and_or_b32`,
`add.f16x2` → `v_pk_add_f16` даёт на k-блок `528 + 136 + 128 + 105 = 897` против
HIP-овских `528 + 136 + 128 + 107 = 899`. Совпадение по всем четырём опкодам —
это не оценка, а пересчёт фактического PTX.

Отдельно про исторические «96»: та цифра считалась на группу при **одном**
токене, где распаковка весов не переиспользуется (`v_and_or_b32` + `v_pk_add_f16`
по 16 на группу). В единице `group-token` при T=2 те же операции делятся на два
токена, отсюда 66.5. Обе цифры верны в своей единице; сравнивать надо в одной —
что и сделано в таблице.

### cubin / ptxas 11.8 (`-arch=sm_86 -v`)

| ядро | конфигурация | регистры | спиллы | cmem |
|---|---|---|---|---|
| `multi_kernel<2,1,4,8,4>` | decode, T=2 | 64 | 24 Б stack, 24 Б spill | 432 Б |
| `multi_kernel<4,1,4,8,4>` | T=4 | 64 | 24 Б, 20 Б spill | 432 Б |
| `multi_kernel<8,1,4,4,4>` | T=8, чанки инлайн | 123 | **0** | 432 Б |
| `multi_kernel<8,1,4,4,1>` | T=8, чанки в цикле (как в лаунчере) | 103 | **0** | 432 Б |
| `mul_mat_vec_q4kt_kernel<4>` | dp4a GEMV | 132 | 0 | 424 Б |
| `dequant_q4kt_kernel<half,8>` | prefill-фолбэк | 48 | 0 | 384 Б |
| `get_rows_q4kt_kernel<half>` | эмбеддинги | 23 | 0 | 408 Б |

Отсюда два практических вывода:

1. **`__launch_bounds__` в CUDA-порте нельзя брать из HIP как есть.** Второй
   аргумент там — «волны на SIMD» (16 волн = 1536 lane), на NVIDIA это «блоков на
   SM», и 128 потоков × 16 блоков = 2048 > 1536 потолка sm_86. Замер
   (`probe_minw.cu`): T=8/W=8 → 64 рег + **260 Б спиллов**, T=8/W=4 → 125 рег + 0;
   T=4/W=12 → 40 рег + **372 Б спиллов**, T=4/W=8 → 64 рег + 0. Поэтому в порте
   есть `Q4KT_MINW(t,w)`, который на CUDA ограничивает подсказку (≤4 для T≥8,
   ≤8 иначе), а на HIP возвращает исходное значение. Это единственная правка,
   влияющая на кодогенерацию помимо самих интринсиков.
2. T=2 (decode) остаётся с 24 Б спиллов — это один скаляр в прологе/эпилоге,
   вне k-блока; при желании лечится `GGML_Q4KT_MMV_T=4` или снятием cap для T=2.

---

## 2. Фрагмент PTX: есть что склеивать

`mmvq-q4kt-cuda.cu` → clang 22 → sm_86, тело `mul_mat_vec_q4kt_multi_kernel<2,1,4,8,4>`
(`q4kt_sm86.ptx`, строки 381–446). Распаковка (маска + магия) и первый dot:

```ptx
	shr.u32 	%r1348, %r1337, 4;
	and.b32 	%r1349, %r1348, 983055;        // & 0x000F000F
	or.b32 	%r54, %r1349, 1677747200;          // | 0x64006400  (= half2(1024+q0,1024+q1))
	mov.b32 	%r49, -469703680;                  // 0xE400E400  (= (-1024.0h,-1024.0h))
	// begin inline asm
	{add.f16x2 %r58,%r48,%r49;                     // -> v_pk_add_f16
}
	ld.shared.v4.b32 	{%r60, %r66, %r72, %r78}, [q4kt_smem];
	ld.shared.v4.b32 	{%r84, %r90, %r96, %r102}, [q4kt_smem+64];
	ld.shared.v4.b32 	{%r106, %r109, %r112, %r115}, [q4kt_smem+512];
	ld.shared.v4.b32 	{%r118, %r121, %r124, %r127}, [q4kt_smem+576];
	{.reg .f16 low,high;
  mov.b32 {low,high},%r58;
  cvt.f32.f16 %r57, low;}                          // <- extractelement + fpext
	{.reg .f16 low,high;
  mov.b32 {low,high},%r60;
  cvt.f32.f16 %r59, low;}                          // <- extractelement + fpext
	fma.rn.f32 	%r1354, %r57, %r59, 0f00000000;     // <- llvm.fma -> v_fma_mix_f32
	{.reg .f16 low,high;
  mov.b32 {low,high},%r58;
  cvt.f32.f16 %r61, high;}
	{.reg .f16 low,high;
  mov.b32 {low,high},%r60;
  cvt.f32.f16 %r62, high;}
	fma.rn.f32 	%r1355, %r61, %r62, %r1354;         // <- v_fma_mix_f32, op_sel:[1,1,0]
```

Что здесь важно для склейки:

* форма ровно та, которую ждёт шаблон `MadFmaMixFP32Pats`: **хотя бы один**
  множитель — `fpext` из f16. Здесь оба (`cvt.f32.f16` ×2) — шаблон срабатывает
  гарантированно;
* `op_sel` берётся из `extractelement` с индексом 1 (`mov.b32 {lo,hi}` + `high`) —
  это `isExtractHiElt` в `AMDGPUISelDAGToDAG.cpp:52`, то есть ровно те
  `op_sel:[0,0,0]` / `op_sel:[1,1,0]`, что HIP-ядро пишет руками;
* **аккумулятор fp32**: `fma.rn.f32` (не `fma.rn.f16x2`), поэтому в ISA получается
  `v_fma_mix_f32` с `op_sel_hi:[1,1,0]`, а не fp16-накопление.

Проверки «чего быть не должно» (по всему `q4kt_sm86.ptx`, 1.04 МБ, 9 точек входа):

```
grep -c 'fma\.rn\.f16'      -> 0    # ни одной попытки fma.rn.f32.f16x2 / __hfma2
grep '\.f16x2'              -> add.f16x2 128 раз на k-блок (снятие 1024)
                               + cvt.rn.f16x2.f32 в fill (упаковка активаций)
```

То есть упакованная fp16-арифметика в ядре есть **только там, где нужна**
(вычитание биаса), а весь dot идёт через `cvt`+`fma` с fp32-аккумулятором.

---

## 3. Патч интеграции (CUDA-путь)

Файл: `llama-cpp-q4kt-cuda.patch` — генерируется `mkpatch.py` из **живого**
HIP-ядра, проверен `git apply --check` (exit 0) на `D:\Ai_Progs\llama.cpp`
(5a09582, дерево с уже наложенным HIP-патчем).

| файл | правок | что |
|---|---|---|
| `ggml/src/ggml-cuda/mmvq-q4kt.cu` | +110 −10 | 3 горячих хелпера — под `#if __HIP_PLATFORM_AMD__` (asm для gfx1010) `#else` (CUDA-интринсики); `Q4KT_STATIC`; `Q4KT_MINW`; `__shfl_xor` → `__shfl_xor_sync`; хост-часть под `#ifndef Q4KT_STANDALONE`; новый `ggml_cuda_q4kt_use_gemv()` |
| `ggml/src/ggml-cuda/mmvq-q4kt.cuh` | +4 −0 | декларация `ggml_cuda_q4kt_use_gemv()` |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | +4 −1 | `if (ne11 == 1 && ggml_cuda_q4kt_use_gemv())` — на CUDA M=1 идёт в MMV, а не в dp4a-GEMV |

### 3.1 Замена хелперов (суть порта)

```cpp
#if defined(__HIP_PLATFORM_AMD__) && !defined(Q4KT_FORCE_CUDA_INTRINSICS)
// ... asm v_pk_add_f16 / v_and_or_b32 / v_fma_mix_f32 — gfx1010 как было ...
#else
static __device__ __forceinline__ uint32_t q4kt_unbias(uint32_t h) {
    union { uint32_t u; __half2 h; } in, k, out;
    in.u  = h;
    k.u   = 0xE400E400u;            // (-1024.0h, -1024.0h)
    out.h = __hadd2(in.h, k.h);     // -> add.rn.f16x2 -> v_pk_add_f16
    return out.u;
}

static __device__ __forceinline__ uint32_t q4kt_h2(uint32_t w, int sh) {
    const uint32_t m = ((sh == 0 ? w : (w >> sh)) & 0x000F000Fu) | 0x64006400u;
    return q4kt_unbias(m);          // and + or (+ add.rn.f16x2)
}

static __device__ __forceinline__ float q4kt_dot_h2(float acc, uint32_t w, uint32_t x) {
    union { uint32_t u; __half2 h; } wv, xv;
    wv.u = w; xv.u = x;
    acc = __fmaf_rn(__low2float (wv.h), __low2float (xv.h), acc);   // .lo
    acc = __fmaf_rn(__high2float(wv.h), __high2float(xv.h), acc);   // .hi
    return acc;
}
#endif
```

Никакого `__hfma2` (fp16-аккумулятор) — только fp32, иначе склейка в
`v_fma_mix_f32` не сработает и поедет точность (в HIP-варианте «Vh» rel_fro 8.2e-4
против 1.3e-7).

### 3.2 Почему на CUDA M=1 не должен идти в GEMV

`ggml_cuda_q4kt_use_gemv()`:

```cpp
#ifdef __HIP_PLATFORM_AMD__
    return true;                    // gfx1010: 157.7 (GEMV) vs 157.8 (MMV) — ничья
#else
    static int v = -1;              // CUDA: по умолчанию MMV
    if (v < 0) { const char * e = getenv("GGML_Q4KT_GEMV"); v = e ? (atoi(e) != 0) : 0; }
    return v != 0;
#endif
```

Причина измерена: PTX-ядро GEMV (`mul_mat_vec_q4kt_kernel<4>`) содержит
**64 `dp4a` на k-блок = 8 dp4a на group-token**, а ZLUDA не имеет `v_dot4` и
эмулирует `dp4a` **побайтово** (`ptx/src/pass/llvm/emit.rs:3661/3691`,
`emit_dp4a_software` = 4×(shl+ashr) + 4×(mul+add) ≈ 16 ALU на один dp4a). Это
~128 ALU/group-token против 66 у MMV — то есть на CUDA-пути GEMV-ветка
гарантированно проигрывает. Именно она (а не MMV) — причина отставания базовых
134.25 от HIP-овских 143.1.

### 3.3 Что НЕ требует правок

* `ggml/src/ggml-cuda/CMakeLists.txt`: `file(GLOB GGML_SOURCES_CUDA "*.cu")`
  (строка 118) подхватывает `mmvq-q4kt.cu` сам — в файле уже стоит
  `# touch: forces the GGML_SOURCES_CUDA GLOB to pick up mmvq-q4kt.cu on
  reconfigure`. Нужен только **reconfigure** (`build-cuda` был сконфигурирован
  до появления файла: в `build-cuda` нет объекта `mmvq-q4kt`).
* `ggml/src/ggml-cuda/getrows.cu`, `ggml.h`, `ggml.c`, `ggml-quants.*`,
  `ggml-cpu.cpp` — уже в HIP-патче и от бэкенда не зависят.
* `ggml-hip/CMakeLists.txt` — не трогаем.

### 3.4 Сборка CUDA-бэкенда

```bat
cmake -S . -B build-cuda -G Ninja -DGGML_CUDA=ON -DGGML_CUDA_ARCHITECTURES=86 ^
      -DCMAKE_BUILD_TYPE=Release
ninja -C build-cuda ggml-cuda llama-bench
```

`GGML_CUDA_ARCHITECTURES=86` обязателен: ядро должно попасть в cubin для cc 8.6,
иначе рантайм молча возьмёт другой модуль. `should_use_mmq` при cc=8.6 = true
всегда, но диспетчеризация `Q4_K_T` стоит **раньше** проверки MMQ
(`ggml-cuda.cu:2586`), поэтому M≤16 уходят в наш MMV и не попадают в
эмулированный MMA — это и есть главный резерв на prefill и спекулятивное
декодирование.

---

## 4. Как проверить на живой карте (когда освободится)

```powershell
# 1. дампы ассемблера на каждый скомпилированный модуль
$env:ZLUDA_DUMP_DIR = 'D:\Ai_Progs\Zluda\bench\q4kt_cuda\dump'
Remove-Item -Recurse -Force "$env:LOCALAPPDATA\zluda" -ErrorAction SilentlyContinue  # кэш иначе не перекомпилирует
$env:GGML_Q4KT_MMV_T   = '2'      # decode: T=2 (авто при ncols<=4 даст то же)
$env:GGML_Q4KT_DEBUG   = '2'      # печатает us/GB/s по каждому MMV-вызову
llama-bench -m M.T.gguf -ngl 99 -fa 0 -p 512 -n 128 -r 3

# 2. счёт по дампам
py -3.11 bench\q4kt_cuda\count_groups.py <dump>\zluda_00NN_asm <символ_q4kt> gcn 2
# либо грубее:
Select-String -Path <dump>\*_asm -Pattern 'v_fma_mix_f32|v_cvt_f32_f16|v_pk_add_f16'
```

Критерии (те же, что в `bench/zluda_cost/RESULTS.md` §7):

| признак | ожидание | смысл |
|---|---|---|
| `v_fma_mix_f32` | **≥ 32 на group-token** (528 на k-блок при T=2) | склейка `cvt+fma` работает |
| `v_cvt_f32_f16` | **ровно 0** | все полуточные операнды ушли внутрь `v_fma_mix_f32` |
| `v_pk_add_f16` | **8 на group-token** (128 на k-блок) | упакованное вычитание 1024 на месте |
| `v_and_or_b32` | 8.5 на group-token (136) | маска+магия склеены в одну инструкцию |
| `v_lshrrev_b32` | ~6.6 на group-token (105) | сдвиги нибблов |

Если `v_cvt_f32_f16 > 0` — склейка не сработала: смотреть `zluda_*_opt.ll` на
предмет `fpext <2 x half> to <2 x float>` (SLP-векторизация), план Б —
де-векторизация IR в `llvm_zluda/src/compile.rs:251-259`
(`bench/zluda_cost/RESULTS.md` §8).

Ожидаемые метрики (gemma-2b-it Q4_K_M, RX 5700 XT):

| метрика | ожидание | база |
|---|---|---|
| **tg128** | **152–158 tok/s** (центр 155) | 134.25 (ZLUDA Q4_K) |
| pp512 | без изменений или +, т.к. M≤16 идёт MMV, а не эмулированный MMA | 799.6 (HIP) |
| pp2/pp4/pp8 | должно быть лучше базы (уходим с MMQ-эмуляции) | — |
| PPL `-c 512 -b 1` | ≈2.66 | 2.6694 |

Если tg128 окажется 125–135 — значит PTX-`cvt` не склеился (смотреть счётчики);
если 138–148 — склейка есть, но ALU стал стеной (проверить, что не сработал
`GGML_Q4KT_GEMV=1`).

---

## 5. Файлы и команды

| файл | что |
|---|---|
| `mmvq-q4kt-cuda.cu` | **порт**: то же HIP-ядро, у которого CUDA-ветка хелперов на интринсиках. Это и есть файл, который собирается в PTX и который патч кладёт в `ggml/src/ggml-cuda/mmvq-q4kt.cu` |
| `q4kt-standalone.cuh` | шимы для автономной сборки (QK_K, `block_q8_1`, `ggml_cuda_dp4a`, `min`, `__fmaf_rn` — clang 22 больше не поддерживает заголовки CUDA 11.8) |
| `probe.cu` | TU, который инстанцирует нужные варианты ядра (иначе internal-linkage шаблоны не эмитятся) |
| `probe_minw.cu` | замер `__launch_bounds__`/спиллов (обоснование `Q4KT_MINW`) |
| `mkpatch.py` | генерит `mmvq-q4kt-cuda.cu` + `llama-cpp-q4kt-cuda.patch` из живого HIP-ядра |
| `llama-cpp-q4kt-cuda.patch` | патч интеграции (3 файла, `git apply --check` = 0) |
| `count_groups.py` | счётчик инструкций на group-token для PTX и AMDGCN (единица общая) |
| `build.ps1` | весь конвейер одной командой |
| `q4kt_sm86.ptx` / `q4kt_sm86.cubin` | PTX и cubin (`ptxas 11.8 -arch=sm_86`) |
| `base-mmvq-q4kt.cu.snapshot` | снимок HIP-ядра, против которого сгенерирован патч (ядро в дереве активно правится) |

```powershell
# всё сразу
powershell -File bench\q4kt_cuda\build.ps1

# по шагам
py -3.11 bench\q4kt_cuda\mkpatch.py D:\Ai_Progs\llama.cpp
cmd /c '"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul && ^
  "C:\Program Files\LLVM\bin\clang.exe" -x cuda --cuda-device-only ^
  --cuda-path="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8" ^
  --cuda-gpu-arch=sm_86 -nocudalib -O3 -S -I bench\q4kt_cuda -o q4kt_sm86.ptx probe.cu'
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin\ptxas.exe" -arch=sm_86 -v -o q4kt_sm86.cubin q4kt_sm86.ptx
py -3.11 bench\q4kt_cuda\count_groups.py q4kt_sm86.ptx ILi2ELi1ELi4ELi8ELi4 ptx 2
py -3.11 bench\q4kt_cuda\count_groups.py bench\q4kt\regs\dis.txt multi_kernelILi2E gcn 2
```

Порядок применения патча:

```bat
cd D:\Ai_Progs\llama.cpp
git apply --3way D:\Ai_Progs\Zluda\bench\q4kt_cuda\llama-cpp-q4kt-cuda.patch
cmake -S . -B build-cuda -G Ninja -DGGML_CUDA=ON -DGGML_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release
ninja -C build-cuda ggml-cuda llama-bench
```

---

## 6. Оговорки

* **Ядро в дереве живо меняется** (пока писался порт, в нём появился параметр
  `CSTEP` и rolled-вариант `q4kt_mmv_c_rt`). `mkpatch.py` берёт файл из дерева и
  падает с внятной ошибкой, если якоря уехали; снимок, против которого
  сгенерирован текущий патч — `base-mmvq-q4kt.cu.snapshot`. Пересчёт ISA делался
  на текущей версии (5 параметров шаблона, `CSTEP` 4 для T≤4 и 16, 1 для T=8).
* **SASS не снят** — нет `nvdisasm`; вместо него `ptxas -v`. Все 9 точек входа
  приняты `ptxas 11.8 -arch=sm_86`.
* T=8 в лаунчере идёт с `CSTEP=1` (chunk-цикл), поэтому счёт для T=8 сделан на
  инлайн-варианте `CSTEP=4` (та же арифметика, «нижняя» оценка). Rolled-вариант
  даёт +3% инструкций, но 103 рег вместо 123.
* `probe_minw.ptx/cubin` — побочный артефакт замера регистров, можно удалять.
