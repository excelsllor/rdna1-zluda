# llvm-mca на gfx1010 (RDNA1): применимость к нашим HIP-ядрам

Исследование + воспроизводимый рецепт. Продакшн-код не менялся, GPU не использовался
(лок `gpu.lock` не брался), из `rocm-sdk` только читали.

Дата: 2026-11-29. Машина: RX 5700 XT (gfx1010, 40 CU, 448 GB/s), Windows, ROCm SDK с clang 23.0.0git.

---

## TL;DR

1. **llvm-mca у нас теперь есть** — `bench\mca_study\bin\llvm-mca.exe`, `AMD LLVM 23.0.0git`,
   собран из исходников tool'а ровно того коммита, на котором собран ROCm-LLVM
   (`ROCm/llvm-project@0bace190`), и слинкован со статическими библиотеками SDK.
   Готовый `llvm-mca.exe` в SDK не поставляется, но в нём **есть** `LLVMAMDGPUTargetMCA.lib`
   и заголовки `llvm/MCA/*` — этого достаточно.
2. **gfx1010 поддержан** (`-mtriple=amdgcn -mcpu=gfx1010`): модель выдаёт latency,
   throughput, uOps и resource pressure по пайпам `HWVALU / HWVMEM / HWSALU / HWRC / …`.
   Но модель **in-order, на одну волну, generic для gfx10/gfx11** (gfx1010 и gfx1030
   совпадают до знака, gfx1100 — в пределах 0.3%), а `-bottleneck-analysis` официально не поддерживается
   для in-order CPU gfx1010.
3. **На нашем GEMV** (`gemv_m1_f16_r8`, K-цикл `0x3ABC..0x3B50`): 15 VALU + 2 VMEM
   (+3 SALU-инструкции и ветка) на итерацию; `Block RThroughput = 24` цикла, `Total Cycles = 337` на итерацию.
   Измерение даёт **~102 цикла на волна-итерацию на CU**, и это ровно время прокачки
   512 байт `w` при 381 ГБ/с. ALU занят **3.7%** времени, issue — 5.9%, память — 100%.
   То есть ручная оценка («ALU прячется за памятью») **подтверждается**, но подтверждает
   её арифметика roofline, а не llvm-mca: MCA не знает ни байт, ни HBM.
4. **Вердикт**: llvm-mca применим как *счётчик ALU-пола и микса инструкций*, не применим
   как *предсказатель времени* для memory-bound ядер. Абсолютные циклы MCA для этого ядра
   расходятся с реальностью в 3.3× (вверх) или в 17× (вниз) в зависимости от того, какое
   поле читать. Для решений «ALU или память» нужен roofline: `uOps/VALU из MCA` +
   `измеренная полоса` (`roofline.py` в этой папке).

---

## 1. Чем проверяли

```
D:\Ai_Progs\Zluda\bench\mca_study\bin\llvm-mca.exe --version
AMD LLVM version 23.0.0git
  Optimized build.
  Default target: x86_64-pc-windows-msvc
  Host CPU: znver2

  Registered Targets:
    amdgcn  - AMD GCN GPUs
    ...
```

```
bin\llvm-mca.exe -mtriple=amdgcn -mcpu=help
  ...
  gfx1010         - Select the gfx1010 processor.
  gfx1030         - Select the gfx1030 processor.
  ...
```

Важно: `--mcpu=help` без `-mtriple` печатает только x86-список; чтобы увидеть gfx-процессоры,
нужен `-mtriple=amdgcn`. Список `gfx1010` содержит.

## 2. Как добыли llvm-mca (и почему не скачивали LLVM)

Что проверили на машине:

| кандидат | результат |
|---|---|
| `where.exe llvm-mca.exe` | нет в PATH |
| `C:\Program Files\LLVM\bin\llvm-mca.exe` | **есть, LLVM 22.1.8, но в нём НЕТ цели AMDGPU** (registered targets: aarch64/arm/bpf/nvptx/riscv/wasm/x86). Для gfx1010 бесполезен. |
| WSL | дистрибутив не установлен (`wsl -l -v` печатает справку) |
| MSYS2 (`C:\msys64`) | нет |
| 7-Zip | только заглушка из WindowsApps |
| python / интернет | python 3.11.9; GitHub доступен |

Ключевая находка: **ROCm SDK — это dev-установка LLVM**. В `rocm-sdk\lib\llvm` лежат
`include\llvm\MCA\*`, `lib\LLVMMCA.lib`, `lib\LLVMAMDGPUTargetMCA.lib`,
`lib\LLVMX86TargetMCA.lib`, `LLVMConfig.cmake` и `llvm-config.exe`, а `bin\llvm-mca.exe`
не положили. `Config\TargetMCAs.def` прямо перечисляет `LLVM_TARGETMCA(AMDGPU)`.

Поэтому вместо скачивания 260–860 МБ релиза LLVM мы собрали только сам tool:

```powershell
# исходники tool'а — ровно с коммита, которым собран SDK (его печатает clang --version)
# https://github.com/ROCm/llvm-project/commit/0bace1908348b840e6aa1b4b6e12151dae208158
# llvm/tools/llvm-mca/{llvm-mca.cpp,CodeRegion*,PipelinePrinter*,Views/*}
# + llvm/lib/Target/AMDGPU/MCA/AMDGPUCustomBehaviour.cpp (только для справки)

cd D:\Ai_Progs\Zluda\bench\mca_study
.\build_mca.ps1          # ~3 минуты, 14 .cpp, clang-cl + lld-link
```

`build_mca.ps1` делает: vcvars64 → `clang-cl /std:c++17 /O2 /GR- /MD` →
`lld-link` со списком `llvm-config --link-static --libs all` + `zs.lib` (zlib-ng из
`rocm_sdk\lib\rocm_sysdeps\lib`) + `zstd_static.lib`. Тонкости, на которые ушло время:
`/MD` обязателен (SDK-либы собраны с `MD_DynamicRelease`, а clang-cl по умолчанию `/MT`),
и без `zstd_static.lib` линковка падает на `ZSTD_decompress`.

Результат: `bin\llvm-mca.exe` (29.8 МБ), версия совпадает с SDK — значит, парсер ISA и
дизассемблер видят ровно тот же gfx1010, что и `llvm-objdump` из SDK.

## 3. Что модель умеет и чего не умеет

Умеет (проверено на реальном листинге):

* `-instruction-info`: latency/uOps/RThroughput на инструкцию;
* `-resource-pressure`: давление на пайпы `HWVALU, HWVMEM, HWSALU, HWRC, HWLGKM,
  HWBranch, HWExport, HWTransVALU`;
* `-dispatch-stats`, `-scheduler-stats`, `-register-file-stats`, `-timeline`;
* учитывает семантику `s_waitcnt` — в `AMDGPUCustomBehaviour.cpp` есть полноценная
  обработка счётчиков VMCNT/EXPCNT/LGKMCNT/VSCNT (поэтому наш `s_waitcnt vmcnt(0)`
  в модели реально ждёт).

Не умеет (тоже проверено):

* `-bottleneck-analysis` → `warning: bottleneck analysis is not supported for in-order CPU 'gfx1010'`;
* модель **in-order** (`Dispatch Width: 1`) — это одна волна, а не CU с 4 SIMD;
* **нет байт**: `global_load_dword` и `global_load_dwordx4` дают абсолютно одинаковый
  отчёт (Total Cycles 32305 на 100 итераций, HWVMEM 1.00, RThroughput 4.0) — см.
  `out\load_dword.s` vs `out\load_x4.s`;
* **нет кэшей/HBM/occupancy**: латентность глобальной загрузки — фиксированные 320 циклов;
* **нет gfx1010-специфики**: `gfx1010` и `gfx1030` дают одинаковые 337.03 цикла/итерацию,
  `gfx1100` — 336.03, `gfx1200` — 352.01, при одинаковом RThroughput 24. Это общая
  модель gfx10/gfx11/gfx12, а не моделирование конкретного Navi 10.

## 4. Прогон на нашем GEMV

### 4.1 ISA

```powershell
D:\Ai_Progs\rocm-sdk\lib\llvm\bin\llvm-objdump.exe -d --mcpu=gfx1010 `
  D:\Ai_Progs\Zluda\zluda_blas\hsaco\gemv_m1_gfx1010.hsaco > out\hsaco_disasm.txt
```

Флаг — **`--mcpu` (два дефиса)**. `-mcpu=gfx1010` разбирается как `-m -c -p -u` и падает
с `unknown argument '-c'`. Код возврата objdump — 0.

Горячий K-цикл `gemv_m1_f16_r8`: адреса `0x3ABC..0x3B50` (ветка `s_cbranch_execnz`
в конце ведёт обратно на `0x3ABC`). Тело — 20 инструкций (+ветка):

| что | сколько на итерацию |
|---|---|
| `global_load_dwordx4` (w и x) | 2 (VMEM) |
| `v_fma_mix_f32` (8 half → 8 f32 MAC) | 8 |
| `v_add_f32` (аккумулятор), `v_cmp`, `v_add_nc_u32`, 4× `v_add_co*` (адреса) | 7 |
| `s_or_b32`, `s_andn2_b32`, `s_waitcnt` | 3 (SALU) |
| `s_cbranch_execnz` | 1 |

То есть **15 VALU + 2 VMEM + 3 SALU + waitcnt + branch** на итерацию, и итерация тащит
32 Б/поток (16 Б `w` + 16 Б `x`), т.е. **512 Б `w` на волну** (32 lane × 16 Б).

Для сравнения `gemv_m1_f32_r8` (`0x58BC..0x5924`, 17 инструкций): 11 VALU + 2 VMEM,
`Block RThroughput = 21`, `Total Cycles = 349` — MCA считает f32-цикл *дешевле* f16-цикла,
хотя на элемент f32 везёт вдвое больше байт. Это хороший пример того, что метрика MCA
не нормализована на работу.

### 4.2 Что сказал llvm-mca

`out\mca_loop_body.txt`, `out\mca_loop_with_branch.txt`, `out\gemv_m1_f16_r8.mca.txt`:

```
Iterations: 100   Instructions: 2000   Total Cycles: 33703   Total uOps: 2400
Dispatch Width: 1   uOps Per Cycle: 0.07   IPC: 0.06
Block RThroughput: 24.0
...
Resource pressure per iteration:
[3] HWRC 24.00   [4] HWSALU 7.00   [6] HWVALU 15.00   [7] HWVMEM 2.00
```

С веткой: `Total Cycles = 33832` (338.3/итер), `Block RThroughput = 25.0`.

Расшифровка:

* `Block RThroughput = 24` — **issue-пол**: 24 uOps на итерацию при ширине выдачи 1/цикл.
  Это нижняя граница времени одной волны, если у неё бесконечно много независимой работы.
* `Total Cycles = 337` — модель **in-order одной волны**: `s_waitcnt vmcnt(0)` ждёт
  загрузку, у которой в модели latency 320 циклов, поэтому каждая итерация «стоит»
  320 + ~17 циклов. Это не пропускная способность, а латентность одной волны.
* `HWVALU 15` — ровно те 15 VALU-инструкций из листинга. `HWVMEM 2` — две загрузки,
  безразмерно (16 Б или 4 Б — модели всё равно).
* 24 uOps при 20 инструкциях: каждый `v_add_co_u32`/`v_add_co_ci_u32` разворачивается
  в 2 uOps (+4), т.е. **5 инструкций адресной арифметики съедают 9 из 24 issue-слотов (37%)**.
  `HWSALU 7` — это 3 настоящие SALU-инструкции плюс по одному слоту SALU на каждый
  carry из 64-битных сложений; `HWRC 24` — чтение регистров, тоже с учётом разворота.
  Это как раз тот сорт фактов, который MCA даёт надёжно.

### 4.3 Сверка с измерением (0.0880 мс / 381.3 ГБ/с)

Измерение (`bench\gemv_kernel\README.md`, fp16 M=1 N=4096 K=4096): 0.0880 мс, 381.3 ГБ/с,
90.5% от измеренного потолка 421 ГБ/с. Трафик — 32 МиБ весов `w` (33 554 432 Б).

Пересчёт на «волна-итерацию» (40 CU, считаем 1.9 ГГц — частоты у нас не фиксируются):

| величина | значение |
|---|---|
| волна-итераций всего | 4096/8 блоков × 8 волн × 16 итераций = 65 536 |
| циклов на CU за ядро | 0.088 мс × 1.9 ГГц = 167 200 |
| на CU приходится волна-итераций | 65 536 / 40 = 1638 |
| **циклов на волна-итерацию на CU** | **102** |
| байт `w` на волна-итерацию | 512 |
| эффективная полоса на CU | 381 ГБ/с / (40 × 1.9 ГГц) = **5.0 Б/цикл** |
| 512 Б / 5.0 Б/цикл | **102 цикла** ✔ сходится |

Теперь roofline (`roofline.py`, MCA-числа + измеренная полоса):

```
gemv f16_r8 @381 (measured): 15 VALU + 24 uOps per iter, 512 B/iter, 381 GB/s
  ALU floor   :     3.75 CU-cycles/iter  (  3.7% of memory time)
  Issue floor :     6.00 CU-cycles/iter  (  5.9%)
  Memory      :   102.13 CU-cycles/iter  (100.0%)
  => bound by : MEMORY
```

Вывод: **ядро упирается в память, ALU занят на ~4%, issue — на ~6%.** Ручная оценка
(«ALU прячется за памятью») верна; более того, запас по ALU ~25×, а не 6×, как в
прикидке «12 мкс против 71 мкс» (там считались операции, а не VALU-инструкции:
на 8 half-элементов уходит 15 VALU-инструкций, а не 3).

При потолке 421 ГБ/с ALU-доля была бы 4.1% — то есть даже идеальный bandwidth не
сделает ALU значимым. Единственный способ упереться в ALU в этом ядре — убрать
память (кэш/регистры), чего в GEMV нет.

## 5. Где MCA врёт (и почему это не лечится флагами)

| модель MCA | реальность gfx1010 |
|---|---|
| одна волна, in-order, без occupancy | 40 волн/CU (10 на SIMD) прячут латентность; `Total Cycles = 337` — это латентность одной волны, а не темп |
| фиксированная latency загрузки 320 циклов | HBM ~300–400 циклов, но ограничивает **полоса**, а не латентность |
| 1 uOp на загрузку, размер не важен | 16 Б vs 4 Б — доказано, отчёт идентичен |
| `Dispatch Width: 1` | 4 SIMD на CU = 4 инструкции/цикл на CU; абсолютные циклы надо делить на 4 |
| generic-модель gfx10/gfx11 | gfx1010 == gfx1030 до знака (337.03), gfx1100 336.03 |
| bottleneck analysis | не поддерживается: `not supported for in-order CPU 'gfx1010'` |
| `s_waitcnt` смоделирован | из-за этого каждая итерация «платит» 320 циклов — для одной волны честно, для ядра бессмысленно |

Итог по достоверности для **memory-bound** ядра: абсолютному времени верить нельзя
(расхождение 3.3× вверх по Total Cycles и ~17× вниз, если наивно взять RThroughput),
но **относительный микс инструкций и ALU-пол — верные**.

## 6. Вердикт применимости

**Применим:**
* посчитать ALU/issue-пол ядра и сравнить с временем памяти (главный сценарий — наш);
* увидеть микс: сколько VALU/SALU/VMEM на итерацию, нет ли лишних скалярных операций,
  раздутого address-счёта (у нас 4× `v_add_co*` + `v_add_nc` на итерацию — 5 из 15 VALU
  уходит на адреса, а не на математику);
* заметить регрессии по ISA: рост uOps после смены компилятора/флагов, лишние
  `v_fma_mix_f32` вместо упакованных `v_pk_fma_f16`, лишние `s_waitcnt`;
* сравнить два варианта одного цикла по uOps при **одинаковом трафике** (у нас f16 vs f32
  по uOps сравнивать нельзя — разная работа на итерацию).

**Не применим:**
* предсказание времени/GB/s любого memory-bound ядра;
* решения «упёрлись в ALU или в память» без внешней полосы;
* occupancy, кэш, L2/HBM, wave-слоты;
* выбор r8/r4/r2, split, block size — всё это меняет трафик и occupancy, чего MCA не видит;
* gfx1010-специфичные эффекты (wave32 vs wave64, dual-issue, VMEM coalescing).

**Чем заменить (по возрастанию цены):**
1. `roofline.py` из этой папки — 10 строк арифметики, использует MCA как счётчик
   инструкций и измеренную полосу (`--mode bwprobe` уже есть в bench). Для наших задач
   этого достаточно.
2. Таблицы RDNA 1.0 ISA Reference Guide (issue rate / latency по категориям VALU, VMEM,
   LDS, SALU) + `llvm-objdump`-листинг — ручной путь, если нужна не «ALU vs память»,
   а конкретная латентность пайпа.
3. Radeon GPU Analyzer (RGA, AMD GPUOpen) — Windows-инструмент, даёт ISA и ресурсы
   (VGPR/SGPR/LDS, occupancy), но **не время**; установка требует прав администратора,
   т.е. под наш «без root» не подходит.
4. `rocprof`/`RGP`/`GPUPerfAPI` — счётчики, требуют драйвера/прав; у нас нет (rocprof не
   установлен, WSL без дистрибутива). Это динамика, а не статика.

Честно: **инструмента, который на Windows без root и без драйверов даёт статическую
оценку *времени* для gfx1010, не существует.** Комбинация «llvm-mca (ALU) + измеренный
bwprobe (память)» — единственный практичный статический roofline, и он у нас теперь есть.

## 7. Рецепт (5 команд)

```powershell
# 0) один раз: собрать llvm-mca (если bin\llvm-mca.exe ещё нет)
cd D:\Ai_Progs\Zluda\bench\mca_study; .\build_mca.ps1

# 1) ISA из hsaco (флаг с двумя дефисами!)
D:\Ai_Progs\rocm-sdk\lib\llvm\bin\llvm-objdump.exe -d --mcpu=gfx1010 `
  D:\Ai_Progs\Zluda\zluda_blas\hsaco\gemv_m1_gfx1010.hsaco > out\hsaco_disasm.txt

# 2) вырезать горячий цикл по адресам из дампа (метки/ветки можно оставить или убрать)
.\extract_loop.ps1 -Dump out\hsaco_disasm.txt -Start 3ABC -End 3B50 -Out out\loop.s

# 3) прогнать MCA
.\bin\llvm-mca.exe -mtriple=amdgcn -mcpu=gfx1010 -iterations=100 `
  -instruction-info -resource-pressure out\loop.s

# 4) то же одной командой (дамп + вырезка + отчёт в out\<Name>.mca.txt)
.\run_mca.ps1 -Hsaco D:\Ai_Progs\Zluda\zluda_blas\hsaco\gemv_m1_gfx1010.hsaco `
              -Start 3ABC -End 3B50 -Name gemv_m1_f16_r8

# 5) roofline: ALU из MCA против измеренной полосы
python roofline.py --valu 15 --uops 24 --bytes 512 --bw 381 --cu 40 --clock 1.9
```

Читать в отчёте: `Block RThroughput` = issue-пол на итерацию, `HWVALU` = сколько VALU
на итерацию. `Total Cycles` для AMDGPU игнорировать (это одна волна с фиксированной
латентностью 320 циклов). Дальше — `roofline.py`.

## 8. Файлы

| путь | что |
|---|---|
| `bin\llvm-mca.exe` | собранный tool, LLVM 23.0.0git, цель amdgcn |
| `build_mca.ps1` | сборка из libs SDK (14 .cpp, ~3 мин) |
| `run_mca.ps1` | hsaco → дамп → вырезка → отчёт |
| `extract_loop.ps1` | вырезать диапазон адресов из `llvm-objdump`-дампа |
| `roofline.py` | MCA-числа + измеренная полоса → ALU/issue/memory |
| `src\` | исходники tool'а (llvm-mca.cpp, CodeRegion*, Views/*) |
| `out\hsaco_disasm.txt` | полный дизасм 9 ядер (gfx1010) |
| `out\gemv_m1_f16_r8.mca.txt` | отчёт MCA по горячему циклу (с веткой) |
| `out\mca_loop_body.txt` | отчёт по телу цикла без ветки/waitcnt |
| `out\loop_f16_r8.s`, `out\loop_f32_r8.s` | входные .s для MCA |
| `out\load_dword.s`, `out\load_x4.s` | доказательство «MCA не видит байты» |
| `out\mca_timeline.txt` | timeline (усечён cycle limit) |

## 9. Что не проверено / допущения

* GPU не запускался: цифры 0.088 мс / 381 ГБ/с взяты из `bench\gemv_kernel\README.md`
  (там это конфиг th=256/rows=2; HSACO-ядро `f16_r8` — другой rows-per-block, но на байт
  `w` микс инструкций тот же, поэтому отношение ALU:память переносится).
* Частота 1.9 ГГц — номинал; частоты не фиксируются, поэтому все циклы — оценочные,
  а вывод «memory-bound» от частоты не зависит (считается в Б/цикл на CU).
* Официальный LLVM-релиз (MSI ~610 МБ) не скачивался — сборка из SDK дешевле и точнее
  по версии. Если SDK обновится, `build_mca.ps1` надо перезапустить.
* `llvm-mca` на других целях (x86) не проверялся — не нужен.
