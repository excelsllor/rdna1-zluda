# GitHub-hunt: что из CUDA-мира переносится на RX 5700 XT (gfx1010, RDNA1)

Дата: 2026-12-05. Режим: только поиск и чтение (GitHub REST search/repos/trees/issues + raw.githubusercontent).
Карта не занималась, ничего не собиралось и не запускалось, коммитов нет. Артефакты — в `bench/github_hunt/data/`.

Фильтр (наше железо): 40 CU, wave32, **нет tensor cores / MFMA / WMMA, нет `v_dot*`/dp4a, нет `cp.async`,
нет FP8/BF16-инструкций**, потолок памяти 421 ГБ/с, LDS 64 КБ/CU, клифф occupancy на 51 VGPR,
L1I 32 КБ при теле ядра 53.8 КБ (уже сжато до 15.7 КБ сворачиванием циклов).

Пять болей, по которым считалась применимость:

| код | боль |
|---|---|
| **P1** | квантованный матмул на префилле: MMQ с эмуляцией int8-dot ≈ 2 инстр/MAC |
| **P2** | dequant/unpack как отдельный проход |
| **P3** | attention без тензорных ядер |
| **P4** | launch overhead на мелких операциях (91 мкс/op на Python-пути) |
| **P5** | icache: тело ядра не влезает в 32 КБ L1I |

---

## 1. Таблица кандидатов (27, сортировка по применимости, не по звёздам)

Оценки: **3** — прямой переносимый приём, **2** — частично/идея с кодом, **1** — косвенно, **0/✗** — мимо
(✗ = требует tensor cores / MFMA / `cp.async`).

| # | repo | ★ | лиц. | P1 | P2 | P3 | P4 | P5 | что взять / вердикт |
|---|------|---|------|----|----|----|----|----|---------------------|
| 1 | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | 137 355 | MIT | 3 | 3 | 3 | 3 | 2 | **БРАТЬ.** Единственный проект, где все пять болей видны в коде и уже размечены по архитектурам (RDNA1 заведён явно). |
| 2 | [turboderp-org/exllamav2](https://github.com/turboderp-org/exllamav2) | 4 661 | MIT | 2 | 3 | 0 | 3 | 1 | **БРАТЬ.** `dot22_*` — готовый шаблон «half2-цепочки + fp32-перенос»; `graph.cu` — обновление параметров узлов графа без пересъёмки. |
| 3 | [mit-han-lab/llm-awq](https://github.com/mit-han-lab/llm-awq) | 3 677 | MIT | 2 | 3 | 0 | 0 | 0 | **БРАТЬ.** `dequantize_s4_to_fp16x2` — LOP3-магия int4→half2 за ~2 инструкции на 4 значения. |
| 4 | [casper-hansen/AutoAWQ](https://github.com/casper-hansen/AutoAWQ) | 2 343 | MIT | 1 | 3 | 0 | 0 | 0 | **БРАТЬ (контекст).** Тот же трюк плюс interleaved-раскладка qweight, которая его и включает. |
| 5 | [fekoester/gfx1010-tuned-rocblas](https://github.com/fekoester/gfx1010-tuned-rocblas) | 0 | MIT | 3 | 0 | 0 | 0 | 0 | **ПРЯМОЕ ПОПАДАНИЕ.** Tensile-логика navi21 → gfx1010, fp16-acc 15–15.8 TF + TunableOp. |
| 6 | [jc1122/rocblas-gfx1010](https://github.com/jc1122/rocblas-gfx1010) | 2 | **NONE** | 2 | 0 | 0 | 0 | 0 | Идеи (патч rocBLAS 6.4 + Tensile logic). Код брать нельзя — лицензии нет. |
| 7 | [ikawrakow/ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) | 3 468 | MIT | 2 | 1 | 1 | 1 | 1 | Смотреть: своя MMVQ-ветка (`iqk_mmvq.cu`) и перекроенные K-кванты; MIT → код можно. |
| 8 | [microsoft/BitNet](https://github.com/microsoft/BitNet) | 42 687 | MIT | 1 | 1 | 0 | 1 | 1 | Идеи: shape-специализация ядер (`ladder_int8xint2_kernel<...>`) и LUT по кодовой книге. |
| 9 | [DefTruth/CUDA-Learn-Notes](https://github.com/DefTruth/CUDA-Learn-Notes) | 101 | **GPL-3.0** | 2 | 0 | 2 | 1 | 1 | Только идеи: SGEMM VALU-путь (block/warp tile, smem swizzle, split-K), наивный flash-attn. |
| 10 | [xlite-dev/LeetCUDA](https://github.com/xlite-dev/LeetCUDA) | 12 255 | **GPL-3.0** | 2 | 0 | 2 | 1 | 1 | Только идеи: 200+ ядер с разбором, есть hgemm/sgemm без TC. |
| 11 | [bitsandbytes-foundation/bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) | 8 565 | MIT | 1 | 2 | 0 | 0 | 0 | Идеи: 4-bit dequant-ядра + готовый HIP-порт (hipify-скрипт). |
| 12 | [ROCm/rocm-libraries](https://github.com/ROCm/rocm-libraries) | 487 | **NONE** (супер-repo) | 2 | 0 | 0 | 0 | 1 | Инфраструктура Tensile/rocBLAS; лицензии — внутри подпроектов (Tensile MIT). |
| 13 | [ROCm/rocBLAS](https://github.com/ROCm/rocBLAS) | 403 | MIT\* | 2 | 0 | 0 | 0 | 0 | Уже используем (tuned 7.1.1). \*API отдаёт NOASSERTION, в файлах MIT. |
| 14 | [ROCm/Tensile](https://github.com/ROCm/Tensile) | 263 | MIT | 2 | 0 | 0 | 0 | 0 | Уже используем (B1-трансфер MAC-конфигов). |
| 15 | [likelovewant/ROCmLibs-for-gfx1103-...](https://github.com/likelovewant/ROCmLibs-for-gfx1103-AMD780M-APU) | 904 | **GPL-3.0** | 2 | 0 | 0 | 0 | 0 | Наши библиотеки; GPL — вопрос только при перераздаче. |
| 16 | [tommaso-vaccari/gfx1010-kernels](https://github.com/tommaso-vaccari/gfx1010-kernels) | 1 | MIT | 0 | 0 | 2 | 0 | 1 | Прямой gfx1010-код: HIP fused residual+LN с wave32-маской, Triton SDPA. |
| 17 | [tpoisonooo/how-to-optimize-gemm](https://github.com/tpoisonooo/how-to-optimize-gemm) | 764 | **GPL-3.0** | 2 | 0 | 0 | 0 | 0 | Только идеи: пошаговая оптимизация матмула (VALU-путь). |
| 18 | [Bruce-Lee-LY/cuda_hgemm](https://github.com/Bruce-Lee-LY/cuda_hgemm) | 576 | MIT | 0 | 0 | 0 | 0 | 0 | ✗ WMMA/MMA. Полезны только L2-swizzle и «RLRL»-порядок регистров. |
| 19 | [IST-DASLab/marlin](https://github.com/IST-DASLab/marlin) | 1 188 | Apache-2.0 | 0 | 0 | 0 | 0 | 0 | ✗ `mma.sp` + `cp.async`. Как источник идей — «dequant в регистры + pipeline». |
| 20 | [NVIDIA/cutlass](https://github.com/NVIDIA/cutlass) | 10 801 | BSD-3 | 0 | 0 | 0 | 0 | 0 | ✗ tensor cores. |
| 21 | [ROCm/flash-attention](https://github.com/ROCm/flash-attention) | 243 | BSD-3 | 0 | 0 | 0 | 0 | 0 | ✗ CK/MFMA. |
| 22 | [ROCm/composable_kernel](https://github.com/ROCm/composable_kernel) | 551 | MIT\* | 0 | 0 | 0 | 0 | 0 | ✗ MFMA. |
| 23 | [ROCm/hipBLASLt](https://github.com/ROCm/hipBLASLt) | 116 | MIT | 0 | 0 | 0 | 0 | 0 | ✗ нет gfx1010-ядер (gfx11xx/gfx12xx). |
| 24 | [pytorch/pytorch](https://github.com/pytorch/pytorch) | 105 978 | BSD-3 | 0 | 0 | 0 | 2 | 0 | Инфра: CUDAGraph/`cudagraph_trees`, hipify. |
| 25 | [ggml-org/ggml](https://github.com/ggml-org/ggml) | 16 344 | MIT | 1 | 1 | 1 | 1 | 1 | Upstream ядер llama.cpp. |
| 26 | [karpathy/llm.c](https://github.com/karpathy/llm.c) | 31 618 | MIT | 0 | 0 | 1 | 0 | 0 | Справочник по «чистому» fp32-attention, не про скорость. |
| 27 | [vosen/ZLUDA](https://github.com/vosen/ZLUDA) | 15 257 | Apache-2.0 | 0 | 0 | 0 | 2 | 0 | Наша инфраструктура (эмуляция mma.sync, dp4a-fallback в `ptx`). |

Рядом, но вне пяти болей: `Marissccal/rccl-gfx1010` (13★, NONE) — RCCL под gfx1010;
`albertoelopez/llama-cpp-amd-gfx1010` (1★, NONE), `Freelance-IT/llama-cpp-turboquant-gfx1010-docker` (0★, NONE) — сборки/докерфайлы.

---

## 2. Топ-10: конкретные приёмы (файл:функция), выигрыш, трудоёмкость, риски

### 2.1 llama.cpp — пять разных приёмов в одном репозитории (MIT)

**(а) Гейт MMQ для «архитектуры без dp4a» — `ggml/src/ggml-cuda/mmq.cu:400 ggml_cuda_should_use_mmq()`**
Что там: если у архитектуры нет нативного dot, MMQ разрешён **только для MoE**:
`if (cc == GGML_CUDA_CC_VEGA || GGML_CUDA_CC_IS_GCN_APU(cc)) return n_experts > 0;` (строка ~512,
комментарий «gfx900 … lack native dp4a, losing to dequant + hipBLAS for dense matrices»), а финальный
`return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;` (строка ~532) отправляет **RDNA1 в MMQ**.
Почему это про нас: `GGML_CUDA_CC_OFFSET_AMD` = 0x1000000 (`common.cuh:64`), поэтому проверка
`highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A` (строка ~453) для gfx1010 **всегда ложна** — «гейт по dp4a»
на HIP мёртв, и RDNA1 попадает в RDNA2-конфиг, который рассчитан на `v_dot4`. Это ровно тот механизм,
который у нас уже измерен (MMQ включён, dot эмулируется).
Что делать: добавить `GGML_CUDA_CC_IS_RDNA1(cc)` в ветку «нет нативного dot → MMQ только для MoE» или в
`should_use_mmq` отдельным правилом по типу/`ne11`.
*Выигрыш:* P1 — снимает заведомо проигрышные случаи (у нас Q2_K: 651 → 2.42× с dequant+hipBLAS).
*Трудоёмкость:* 1–2 часа + парный A/B. *Риски:* почти нет; на dense Q4_K у нас MMQ наоборот выигрывал (819 vs 659),
т.е. правило должно быть по типу, а не «RDNA1 = всегда BLAS».

**(б) Семейство конфигов для железа без dp4a — `ggml/src/ggml-cuda/mmq-config-pascal-older.cuh`**
Что там: отдельная таблица `ggml_cuda_mmq_get_config_pascal_older()` — плитки `I=256, J=64`, `occupancy=2`,
`nthreads` от 8 до 64, `MMQ_ITER_K`, отдельные записи для `fallback=true/false` (пример: строка 2
`CASE(GGML_TYPE_Q1_0, 256, 2, 64, 8, ...Q8_0, MMQ_ITER_K, false, true)`).
Почему это про нас: это ровно тот набор ручек (I, J, nthreads, occupancy, sram layout, stream-K, fallback),
который нужен для RDNA1-таблицы вместо унаследованной RDNA2; наш `cfg=1` — из этого же пространства.
*Выигрыш:* P1/P5 — параметры под 40 CU и волну 32. *Трудоёмкость:* 0.5–1 день на таблицу + замер.
*Риски:* низкие; 48 КБ smem на блок — у нас LDS 64 КБ/CU, влезает, но occupancy падает.

**(в) Векторный flash-attention без матричных инструкций — `ggml/src/ggml-cuda/fattn-vec.cuh`**
Что там: `float KQ_max[ncols]` (135), `float KQ_sum[ncols]` (136), `float KQ_reg[ncols]` (286) — всё в
регистрах; `warp_reduce_sum<nthreads_KQ>` (302) вместо LDS; `half2`-аккумулятор VKQ; `__shared__` только
на блоковый редьюс (451) и `warp_reduce_sum<WARP_SIZE,true>` (516). Плюс важный для AMD комментарий в шапке:
«llvm with the amdgcn target does not support unrolling loops that contain a break».
Почему это про нас: это единственный в апстриме attention-путь, который на RDNA1 и работает, и не требует
mma; PR #17558 подтверждает, что для RDNA1 и старше включается именно FP32-арифметика (нет `v_dot_f32_f16`).
*Выигрыш:* P3 — 10–30 % на fwd (ориентир: у нас Triton FA 3.09 мс против math 7.66 мс на s=2048, есть куда).
*Трудоёмкость:* перенос структуры в Triton/HIP — 2–3 дня. *Риски:* `ncols`-регистровый дизайн упирается в
51-VGPR клифф; на волне 32 `WARP_SIZE`-редьюсы надо переписать.

**(г) Графы CUDA на весь форвард — `ggml/src/ggml-cuda/graph.cuh` + `ggml-cuda.cu:877 cuda_graph()`**
Что там: `struct ggml_cuda_graph` — граф режется на **серию** CUDA-графов, чтобы GPU считал чанк, пока
энкьюится следующий; `node_properties` (копия тензора + указатели/`ne`/`nb` сорцов) для обновления;
`disable_due_to_gpu_arch`, `warmup_complete`, эвикция по времени. Плюс `invalidate_cuda_graphs()` при
освобождении памяти (`ggml-cuda.cu:567`).
Почему это про нас: у нас графы уже работают (`docs/CUDA_GRAPHS_ZLUDA.md`: 1.6–2.1× на eager-decode), но
ломаются на полном форварде `torch.compile`; схема «чанки + обновление узлов» — лекарство от пересъёмки.
*Выигрыш:* P4 — снимает 91 мкс/op там, где граф ещё не стоит. *Трудоёмкость:* 1 день (Python-обвязка уже есть).
*Риски:* ZLUDA-реализация `cudaGraphExecUpdate`/`KernelNodeSetParams` — проверить, что шлётся в HIP.

**(д) dequant внутри dot, а не отдельным проходом — `ggml/src/ggml-cuda/vecdotq.cuh:973 vec_dot_q4_K_q8_1()`**
(рядом `..._impl_mmvq`/`..._impl_mmq`, строки 509/534) + `dequantize.cuh`.
Что там: распаковка 4/6-битных nibble'ов идёт в том же цикле, что и dot; отдельного materialize-прохода нет,
ценой повторной распаковки на каждый tile.
Почему это про нас: это «эталон» того, как НЕ платить за P2 лишним трафиком; наша проблема — что распаковка
съедает ALU, поэтому её надо совмещать с `v_pk_*` (см. 2.3 и 2.4).

---

### 2.2 Готовый патч «packed int16 dot» для MMQ — PR ggml-org/llama.cpp **#32390** (closed, unmerged; код под MIT)

Файлы патча (есть локально: `data/prs/pr_32390.json`):
`ggml/src/ggml-cuda/mmq-vec-dot.cuh` (+482), `mmq-load-tiles.cuh` (+69), `mmq-config-rdna1.cuh` (+273), `mmq.cuh` (+75).

Приём: вместо эмуляции dp4a (`v_mul_i32_i24` ×4 + `v_add3_u32` ×2 ≈ 6 инстр на 4 MAC) — **`v_pk_mad_i16`**,
одна инструкция на **две** пары 16-битных произведений:
```c
static __device__ __forceinline__ int q40_pk_mad(int a,int b,int c){ asm("v_pk_mad_i16 %0, %1, %2, %0":"+v"(c):"v"(a),"v"(b)); return c; }
static __device__ __forceinline__ int q40_ashr8(int a){ asm("v_pk_ashrrev_i16 %0, 8, %1 op_sel_hi:[0,1]":"=v"(a):"v"(a)); return a; }
static __device__ __forceinline__ int q40_shl8 (int a){ asm("v_pk_lshlrev_b16 %0, 8, %1 op_sel_hi:[0,1]":"=v"(a):"v"(a)); return a; }
```
Ключ: 4-битные веса грузятся в SMEM **уже распакованными в 16-битные лейны** (`mmq-load-tiles.cuh`), поэтому
в горячем цикле нет ни nibble-распаковки, ни `__dp4a`; чётные/нечётные байты активаций разделяются
`v_pk_ashrrev_i16`/`v_pk_lshlrev_b16` (2 инстр на u32), потом 4×`q40_pk_mad` на 8 MAC.
Замеры автора на RX 5700 XT: Qwen2.5-7B Q4_K_M **pp512 288 → 358–371 t/s**, прочие типы **+15…+50 %**,
**Q8_0 −28 %** (3.4 vs 4.7 TFLOPS — произведения не влезают в int16), tg не меняется.

*Выигрыш:* P1+P5 — 0.5 инстр/MAC вместо ~1.5–2, и горячий цикл короче (минус распаковка) → давит сразу на
инструкции и на icache. *Трудоёмкость:* 3–5 дней на Q4_K_T (у нас своя раскладка и свой MMV) + парный A/B.
*Риски:* (1) переполнение int16 — считать границы по типу, у Q4_0 ≤16·15·127=30 480 влезает, у Q8_0/Q5_K нет;
(2) PR закрыт — ревью не пройдено, код надо перепроверять; (3) `v_pk_mad_i16` нет в нашем ISA-матриксе
`docs/PLAN_TRACKS_E_F.md` — **сначала 5-минутная проверка `llvm-mc -mcpu=gfx1010`**.

---

### 2.3 AWQ: int4 → half2 за две инструкции — `dequantize.cuh:dequantize_s4_to_fp16x2()` (MIT)

```c
BOTTOM_MASK=0x000f000f; TOP_MASK=0x00f000f0; I4s_TO_F16s_MAGIC_NUM=0x64006400;
lop3(h[0], i4s, BOTTOM_MASK, MAGIC, 0xea);   // (i4s & mask) | 0x6400
...
sub.f16x2(h[0], h[0], 0x64006400);           // -1024 -> значение уже в fp16
fma.rn.f16x2(out, h[0], 0x2c002c00, NEG_64);// *1/16 + (-64) — scale/zero-point
```
Что это даёт: 4 int4 → 4 fp16-значения за ~1 LOP3 + 2 packed-fp16-инструкции, без таблиц и без сдвигов
(«the entire sequence only requires 1 shift instruction»). Всё это на gfx1010 ложится на **есть**:
`v_and_or_b32`/`v_lop3`, `v_pk_add_f16`, `v_pk_mul_f16`, `v_pk_fma_f16` (наша ISA-матрица подтверждает).
Почему это про нас: это прямой ответ на P2 — распаковка перестаёт быть отдельным проходом и стоит ~0.75
инструкции на значение, а дальше `v_pk_fma_f16` даёт 2 MAC/инстр при 2× частоте fp16.
*Выигрыш:* P1/P2 — снимает ALU-налог распаковки; на префилле ожидаю +20–40 % на Q4-подобных типах, на
decode — меньше (там память). *Трудоёмкость:* 2–3 дня (свой GEMV/GEMM для Q4_K_T). *Риски:* у Q4_K своя
схема (sub-block scales/mins, 6-битные скейлы) — «магический» трюк переносится на nibble-часть, а не на весь
формат; fp16-аккумулятор требует периодического переноса в fp32.

---

### 2.4 ExLlamaV2: короткие half2-цепочки с переносом в fp32 — `q_gemm_kernel.cuh:dot22_8/16/32` (MIT)

```c
half2 result = {};
for (int i=0;i<8;i++) result = __hfma2(dq[i], *a2_ptr++, result);
return __hfma2(result, __halves2half2(qs_h, qs_h), g_result);   // dot22_8
float result_f = __half2float(__low2half(result)) + __half2float(__high2half(result)); // dot22_8_f
```
Смысл: 8/16/32 MAC в fp16-аккумуляторе (2 MAC/инстр, `v_pk_fma_f16`), затем перенос в fp32 и накопление.
Ровно «E8» из нашего плана, но с готовой разбивкой длин цепочек и двумя вариантами (fp16-выход и fp32-выход).
Плюс `graph.cu` — граф с **обновлением параметров узлов** (`cudaGraphGetNodes` → `cudaGraphKernelNodeGetParams`
→ `cudaGraphExecKernelNodeSetParams`), т.е. пересъёмка не нужна при смене указателей, и `cudaGraphExecUpdate`
по числу узлов.
*Выигрыш:* P2/P4 — половина ALU на dot и минус пересъёмки графа. *Трудоёмкость:* 1–2 дня на перенос
`dot22_*` в наш MMV; граф — 1 день. *Риски:* точность (перенос каждые 8–32 шага), и на gfx1010 fp16-acc
надо валидировать по PPL, а не только по max-err.

---

### 2.5 gfx1010-tuned-rocblas: Tensile-логика с чужой арки + TunableOp (MIT)

Что делает: собирает tuned-ядра rocBLAS для **gfx1030 (navi21)** на gfx1010 через Tensile на точном коммите
установленного rocBLAS и подсовывает их через `ROCBLAS_TENSILE_LIBPATH`; ничего не пересобирая. Замеры на
RX 5700: fp32 4.7–6.3 → **7.2–7.9 TF**, fp16 fp16-acc → **15–15.8 TF**, `nn.Linear` weight-grad с 0.03–0.2 TF.
Плюс `PYTORCH_TUNABLEOP_ENABLED=1` + CSV — выбор лучшего ядра **по форме**, без написания ядер.
Почему это про нас: мы это уже частично сделали (tuned 7.1.1, 16.73 TF override), но два переносимых элемента
новые: (1) версия-к-версии привязка `library/BUILT_FOR.txt` + релизы под rocBLAS-хеш; (2) TunableOp как
дешёвый per-shape диспатч поверх нашего per-type.
*Выигрыш:* P1 — не отбирает у MMQ, но освобождает голову: префилл-Q4_K можно гнать dequant+F16+BLAS
(у нас 907 на MMV, у них 15.8 TF на чистом GEMM). *Трудоёмкость:* 0.5 дня на TunableOp-обвязку.
*Риски:* низкие, но помним: 8 ГБ VRAM, fp16-материализация весов не влезает — только tile-local dequant.

---

### 2.6 jc1122/rocblas-gfx1010 (без лицензии)

Патч rocBLAS 6.4 + Tensile logic + build-скрипт под RX 5700 XT. Полезно как **второе мнение** по тому, какие
`Logic`-файлы вообще существуют для RDNA1 и как их подключать; код брать нельзя (нет файла лицензии) —
только идеи и имена параметров. *Выигрыш:* P1, косвенно. *Трудоёмкость:* чтение 1 час.

---

### 2.7 ik_llama.cpp (MIT) — альтернативная MMVQ-ветка

Своя реализация `ggml/src/ggml-cuda/iqk_mmvq.cu` + `iqk_mmvq_templates.cuh`, `mmvq-templates.cuh`,
`mmq_kt_tail.cuh`, `mmq_id*.cuh` — то есть у автора IQ-квантов другой набор шаблонов MMV/MMQ, чем в апстриме.
Не читал построчно (только структуру дерева). *Выигрыш:* P1/P2 — потенциально другие решения для тех же
проблем; MIT. *Трудоёмкость:* 0.5–1 день на обзор. *Риски:* код заточен под NVIDIA (`__dp4a`, mma) —
смотреть только те ветки, где нет mma.

---

### 2.8 BitNet (MIT) — специализация ядра по форме + LUT

`gpu/bitnet_kernels/bitnet_kernels.cu`: диспатч по точным `(M,N,K)` на `ladder_int8xint2_kernel<1,3840,2560,3,8,16>`
— под каждую матрицу модели своё, полностью развёрнутое ядро; `include/bitnet-lut-kernels.h` — кодовые книги
(LUT) для 2-битных весов, т.е. «dequant через таблицу» вместо арифметики.
Почему это про нас: идея «одно ядро на форму» ортогональна нашим болячкам и **ухудшает** P5 (кода больше),
но для M=1 GEMV даёт нулевой loop-overhead. LUT-подход применим, если пойдём в ternary/2-bit.
*Выигрыш:* P1 — нишевый. *Трудоёмкость:* 2 дня на эксперимент с LUT. *Риски:* LUT в LDS → bank conflicts,
а у нас LDS 64 КБ/CU и без того тесно.

---

### 2.9 CUDA-Learn-Notes / LeetCUDA (GPL-3.0 — только идеи)

SGEMM-путь без матричных инструкций: block tile (BM×BK), warp tile (T 8×8), 128-bit LDST, SMEM padding,
multi-stage double buffering, **block/warp swizzle**, split-K, «Collective Store (Shfl)». Это ровно тот
набор, который применим к VALU-GEMM на gfx1010 (у нас 9.75 TF fp32 / 19.5 TF fp16-acc).
*Выигрыш:* P1 — концептуальная база, если делать **свой** GEMM вместо Tensile. *Трудоёмкость:* 3–5 дней.
*Риски:* GPL-3.0 → код нельзя, только переписать по идее; `cp.async`-стадии неприменимы (нет `cp.async`),
multi-stage надо делать через явный prefetch в VGPR.

---

### 2.10 gfx1010-kernels (MIT) — единственный «живой» gfx1010-HIP-код в поиске

`residual_layer_norm` — fused dropout+residual+mean/var+affine на HIP, **wave32-битовая маска дропаута**,
явные проверки совместимости и фолбэки; отдельный Triton-SDPA. Ценность не в скорости, а в том, что это
готовый шаблон «как писать под gfx1010 и не падать»: `__ballot`-маска на 32 лейна, hidden-size-специализация
(128…1024), tail-row обработка. *Выигрыш:* P4/P3 — каркас. *Трудоёмкость:* чтение 2 часа.

---

## 3. Готовые HIP/AMD-ядра и Tensile именно под gfx10 / RDNA1

Что реально нашлось (и чего не нашлось):

| находка | что внутри | вердикт |
|---|---|---|
| `fekoester/gfx1010-tuned-rocblas` (MIT, 0★) | Tensile-логика navi21 → gfx1010, релизы под хеш rocBLAS, `ROCBLAS_TENSILE_LIBPATH`, TunableOp | **лучшее прямое попадание**; fp16-acc 15–15.8 TF на RX 5700 |
| `jc1122/rocblas-gfx1010` (NONE, 2★) | патч rocBLAS 6.4 + Tensile `Logic` + build | идеи; код без лицензии |
| `tommaso-vaccari/gfx1010-kernels` (MIT, 1★) | HIP fused residual+LN (wave32), Triton SDPA, рецепты сборки | каркас для своих HIP-ядер |
| `Marissccal/rccl-gfx1010` (NONE, 13★) | RCCL под gfx1010 | вне болей |
| `likelovewant/ROCmLibs...` (GPL-3.0, 904★) | Tensile-библиотеки по аркам (наши gfx1010-либы) | уже используем |
| **HIP-ядра квантованного GEMV/GEMM под gfx1010** | **не найдено** | ниже — почему |

Почему «прямых» квантованных HIP-ядер под RDNA1 нет: всё, что существует, — либо MFMA/WMMA-ветки
(`ROCm/flash-attention`, CK, hipBLASLt — gfx11+/12+), либо CUDA-код с `mma.sync`/`__dp4a`, который на
gfx1010 компилируется в эмуляцию. Единственные **реально RDNA1-специфичные** квантованные ядра, которые
нашлись, — это PR в llama.cpp от стороннего владельца RX 5700 XT: **#32389** (MMVQ-таблица для RDNA1,
1 warp/block при `ncols=1`: tg128 52.3 → 57.8, +10 %) и **#32390** (packed-int16 MMQ, pp512 +15…50 %).
Оба **закрыты и не влиты**, код лежит в патчах (у нас сохранены в `data/prs/`). Это одновременно и
«готовые HIP-ядра под gfx1010», и предупреждение: апстрим их не принял.

---

## 4. Как обходят отсутствие dp4a (и что из этого работает на RDNA1)

| приём | цена | статус на gfx1010 | доказательство |
|---|---|---|---|
| `v_dot4_i32_i8` / `__builtin_amdgcn_sdot4` | 1 инстр / 4 MAC | **нет** (ISA-матрица, `llvm-mc`) | `docs/PLAN_TRACKS_E_F.md:279` |
| Эмуляция как в llama.cpp: 4×`v_mul_i32_i24` + 2×`v_add3_u32` | ~1.5 инстр/MAC | есть, но int-mul дорогой | `common.cuh:813 ggml_cuda_dp4a()` (ветка `RDNA1\|\|__gfx900__`) |
| **`v_pk_mad_i16`** (packed int16) | **0.5 инстр/MAC** | есть; +15…50 % pp, Q8_0 −28 % | PR #32390 |
| **LOP3-магия int4→half2 + `v_pk_fma_f16`** | ~0.75 инстр/значение распаковки + 0.5 инстр/MAC | всё есть (`v_and_or_b32`, `v_pk_*`) | AWQ `dequantize.cuh`; наша ISA-матрица |
| half2-цепочки + fp32-перенос (exllamav2 `dot22_*`) | 0.5 инстр/MAC | есть | `q_gemm_kernel.cuh:16` |
| dequant → fp16 → hipBLAS HH | 2 MAC/инстр на 2× частоте | **измерено у нас: Q2_K 2.42×** | наш `dispatch_per_type` |
| split-K / stream-K | не меняет MAC, лечит occupancy при малом M | есть (`MMQ_ITER_K`) | `mmq-config-pascal-older.cuh` |
| LUT по кодовой книге (BitNet) | 1 LOP3+LDS на 2–4 веса | есть, но LDS тесный | `microsoft/BitNet` |
| mma.sync-эмуляция (ZLUDA) | ~1.7 инстр/MAC без распаковки | наша текущая | наш git log `b541bcd` |

**Вывод.** На gfx1010 int8-dot не выиграть: лучший «честный» целочисленный вариант — packed int16 (0.5 инстр/MAC),
но он ограничен 16-битным диапазоном и умирает на Q8_0. Универсальный вариант — **не считать в int8 вообще**:
распаковать в fp16 магией LOP3 и считать `v_pk_fma_f16` (2 MAC/инстр при 2× частоте), с переносом в fp32
каждые 8–32 шага. Это же объясняет, почему у нас dequant+hipBLAS бьёт MMQ на Q2_K.

---

## 5. Три идеи на эту неделю

### Идея 1. `v_pk_mad_i16` в MMQ для Q4_K_T (P1 + P5)
Почему: 0.5 инстр/MAC вместо ~2, **и** из горячего цикла уходит nibble-распаковка (веса грузятся в SMEM
16-битными лейнами) — то есть бьёт сразу по инструкциям и по размеру тела (наш текущий 15.7 КБ после
сворачивания можно уменьшить ещё). Внешний ориентир: +15…50 % pp на Q4_K_M у такого же RX 5700 XT.
Шаги: (1) `llvm-mc -mcpu=gfx1010` подтвердить `v_pk_mad_i16` (5 мин); (2) посчитать границу суммы на лейн
для Q4_K_T (16·15·127 = 30 480 — влезает); (3) реализовать в нашем `cfg=1`, мерить парно против 934.5.
Трудоёмкость 3–5 дней. Риск: переполнение int16 и VGPR-давление (у нас клифф 51 VGPR).

### Идея 2. RDNA1-гейт MMQ + MMVQ-таблица (P1 + P4), часы
Почему: это два независимых «конфигурационных» патча, которые апстрим уже сформулировал, но не принял.
(а) не пускать dense-случаи в MMQ, когда dot эмулируется (как сделано для gfx900), (б) `ncols=1 → 1 warp/block`.
Внешние цифры: +10 % tg на (б); на (а) у нас свой замер (Q2_K: 651 vs 269). Дешёво, обратимо, без нового кода.
Риск: сломать Q4_K, где MMQ у нас наоборот выигрывает — поэтому правило по типу, не по архитектуре.

### Идея 3. FMA-путь для attention вместо `tl.dot` (P3), 1–2 дня
Почему: на gfx1010 `tl.dot` → эмуляция mma ≈1.7 инстр/MAC, а обычный FMA — 1 инстр/MAC (и `v_pk_fma_f16`
даёт 0.5). Апстрим это уже признал: PR #17558 переводит векторный FA на FP32-арифметику именно для RDNA1
«или старше». У нас измерено: Triton FA fwd 3.09 мс против math 7.66 мс на s=2048 — запас есть, а `tl.dot`
там не бесплатный. Шаги: собрать вариант QK^T/PV на явных multiply-accumulate циклах (broadcast + `tl.sum`
по K-блоку), сравнить с текущим на 512/1024/2048. Риск: Triton может сгенерировать плохой код на broadcast'ах;
тогда — HIP-ядро по структуре `fattn-vec.cuh` (ncols-регистры, warp-reduce).

Отдельно, **не на этой неделе**: CUDA-графы у нас уже работают (1.6–2.1× на eager-decode), остаток — полный
форвард `torch.compile`; схема «чанки + `cudaGraphExecKernelNodeSetParams`» из `exllamav2/graph.cu` — на потом.

---

## 6. Что проверить не удалось / ограничения

1. **GitHub code search недоступен без токена** (401): искал по репозиториям (search/repositories), деревьям
   (`git/trees?recursive=1`) и raw-файлам. То есть «поиск по коду» в масштабе всего GitHub не делался —
   могли пропустить мелкие репозитории без внятного описания.
2. **Лимиты API**: 60 core-запросов/час, 10 search/мин без авторизации. Сделано ~38 repo-запросов,
   ~30 карточек репозиториев, 8 issue-запросов, 2 PR-diff'а. Часть запросов вернула 0 из-за AND-семантики
   (`int8 dot product cuda`, `quantized gemv hip`, `lds bank conflict swizzle cuda`).
3. **`pppppM/llama.cpp-fattn-amd` — 404**, репозиторий удалён/переименован. Именно он был бы главным
   кандидатом по P3 (HIP flash-attention для AMD), проверить не смог.
4. **AutoAWQ**: в дереве нет `.cu` (ядра вынесены/сабмодуль) — читал `llm-awq`, код там тот же.
5. **PR #32389/#32390 закрыты без влития** — цифры взяты из описания PR, не воспроизведены; код в master
   отсутствует. Лицензионно это MIT (llama.cpp), но «как есть» из апстрима не возьмёшь.
6. **PR #29427** (rekk30) утверждает, что у **gfx1012** есть нативные `v_dot2_f32_f16`/`sdpt4` и даёт −35 %
   латентности. Наш собственный `llvm-mc` для gfx1010 показывает обратное, а gfx1010/gfx1012 — одна ISA-семья.
   Верифицировать без карты нельзя; если правда — это меняет всю картину P1, поэтому стоит 10 минут
   `llvm-mc -mcpu=gfx1012`.
7. **`v_pk_mad_i16` отсутствует в нашей ISA-матрице** (`docs/PLAN_TRACKS_E_F.md`) — не проверял лично.
8. Платные/закрытые: TensorRT-LLM-плагины, cuBLAS-внутренности, NVIDIA-шные «kernel libraries» — не смотрел
   (закрытый код либо TC-only).
9. Ничего не запускалось и не собиралось: все «выигрыши» — либо чужие замеры (с указанием источника), либо
   оценки, помеченные как оценки.

---

## 7. Артефакты

```
bench/github_hunt/
  REPORT.md                      этот отчёт
  search_batch.ps1, issue_search.ps1
  data/candidates.tsv            490 строк: repo, ★, язык, лицензия, pushed_at, описание, запрос
  data/curated_meta.json         карточки 27 отобранных репозиториев (API /repos)
  data/search_*.json             38 выдачи search/repositories
  data/issues_*.json             8 выдач search/issues (gfx1010/RDNA1/icache/dp4a)
  data/repos/*.json              метаданные отобранных репо
  data/trees/*.json              деревья AutoAWQ / exllamav2 / BitNet / ik_llama.cpp
  data/prs/pr_32389.json, pr_32390.json   диффы RDNA1-PR'ов
  data/llamacpp_*.{cu,cuh}       common.cuh, mmq.cu(h), fattn-vec.cuh, graph.cuh, vecdotq.cuh,
                                 mmq-config-pascal-older.cuh, dequantize.cuh, vendors/hip.h
  data/llmawq_*, awq_*, exl2_*, bitnet_kernels.cu, ik_iqk_mmvq.cuh
  data/readme/*.md               README 16 репозиториев
```
