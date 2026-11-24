# Vulkan на RX 5700 XT (Navi10, gfx1010) vs HIP — исследование для ZLUDA-for-RDNA1

Дата: 2026-11-24. Карта: AMD Radeon RX 5700 XT (deviceID 0x731f), Windows-драйвер Adrenalin 25.10.30.02 (32.0.21030.2001), Vulkan 1.4.315, `vulkaninfo` локально.

## 0. Локальный Vulkan-рантайм (измерено, не из интернета)

- Рантайм есть из коробки (ставится с драйвером Adrenalin): `vulkaninfo` → Instance 1.4.357, GPU0 API 1.4.315, driverID `DRIVER_ID_AMD_PROPRIETARY`, 184 device-расширения.
- Слои валидации Khronos (1.4.357, `VK_LAYER_KHRONOS_validation`) установлены — VUID-валидация доступна сразу.
- `maxComputeSharedMemorySize = 32768`, `maxComputeWorkGroupInvocations = 1024`, `maxMemoryAllocationSize = 0x80000000` (2 ГБ на одну аллокацию — важно для оффлоада/D5).

## 1. Таблица фич: Navi10 через Vulkan vs HIP

Источник колонки «AMD Windows»: вывод `vulkaninfo` на этой машине. RADV/AMDVLK — Linux-драйверы, на этом боксе их нет (Windows), поэтому их колонка — по документации, где не проверено — помечено.

| Фича | AMD Windows-драйвер (измерено) | RADV / AMDVLK (Linux, по докам) | Аналог в HIP (gfx1010) |
|---|---|---|---|
| Subgroups | min 32 / max 64, `subgroupSizeControl` + `subgroupSizeControl+compute` ✓, 10 subgroup-операций | то же железо, wave32/64 | wavefront 32/64, DPP-интринсики (см. A3: CU vs WGP) |
| `shaderFloat16` / 16-bit storage | ✓ (`shaderFloat16=true`, `storageBuffer16BitAccess=true`, `VK_KHR_16bit_storage`) | ✓ (Vulkan 1.4 на GFX8+ — ядро стандарта) | fp16 типы/арифметика есть; bf16 — эмуляция (B5) |
| `shaderInt8` / `shaderInt16` | ✓ оба `true` | ✓ (ядро 1.4 на GFX8+) | int8/int16 типы есть |
| `VK_KHR_shader_integer_dot_product` | ✓, но ускорены **только 16-битные** dot (`...16Bit...Accelerated=true`, все 8-битные = `false`) | то же железо → так же | dp4a/int8-dot **нет** на gfx1010 (подтверждает EXPERIMENTS §3: только `MatrixInstruction=False`-конфиги). Вывод для B6: только unpack→fp16, чуда не будет нигде |
| `VK_KHR_cooperative_matrix` (rev 2) | **Есть**: `cooperativeMatrix=true`, только COMPUTE-стадия, subgroupSize 64 | RADV: требует проверки на Linux-боксе (не проверено); AMDVLK поддерживает RX 5700-серию как продукт | Нет аналога: MFMA/WMMA на gfx1010 отсутствуют в принципе |
| Польза coopmat на RDNA1 | ~нулевая: матричных юнитов в Navi10 нет, драйвер вынужденно эмулирует через обычные VALU/DPP — прироста пропускной способности не даёт (тот же вывод, что EXPERIMENTS §3 для Tensile) | — | — |
| Mesh/task шейдеры | **Нет** в списке расширений (нужны RDNA2+) | RADV: с GFX10.3+ | Нерелевантно для compute |
| Ray tracing | **Нет** (`VK_KHR_ray_tracing`/`ray_query`/`acceleration_structure` отсутствуют) | RADV: только программная эмуляция (`radv_emulate_rt` — «Expose RT extensions on GFX10 and below through software emulation») | Нерелевантно (вопрос снят: RT не нужен) |
| AMD-специфичное | `VK_AMD_gcn_shader`, `gpu_shader_half_float/int16`, `shader_ballot`, `device_coherent_memory`, `gpa_interface` (RGP-профилирование!) | AMDVLK: Vulkan 1.4, 180+ расширений, RGP-трейсинг | RGP/rocprof — паритет по профилированию |

Источники: [RADV docs](https://docs.mesa3d.org/drivers/radv.html) (Vulkan 1.4 на GFX8+, `radv_emulate_rt`); [AMDVLK README](https://raw.githubusercontent.com/GPUOpen-Drivers/AMDVLK/master/README.md) (поддержка RX 5700/5600/5500, Linux-only, Vulkan 1.4).

Вывод по §1: весь compute-релевантный набор (subgroups 32/64, fp16/int8/int16, dot16) на Navi10 **уже светится** в Windows-драйвере. Но ничего, чего нет в HIP, там тоже нет: ни матричных юнитов, ни 8-битного dot. Coopmat есть формально, толку — ноль.

## 2. Библиотеки: есть ли на Vulkan аналоги rocBLAS/MIOpen с ядрами под RDNA1

Коротко: **нет**. Есть только фреймворки и hand-written шейдеры общего назначения:

- [Kompute](https://raw.githubusercontent.com/KomputeProject/kompute/master/README.md) — фреймворк-оркестратор Vulkan compute (менеджер/очереди/память, C++/Python), а не ML-библиотека. Образцовых ядер уровня GEMM/conv с тюнингом под GCN/RDNA там нет (примеры — logistic regression). Для B/C-треков польза нулевая, кроме как заготовка «диспетчер SPIR-V + кэш пайплайнов» (ср. A1-стиль кэширования).
- [VkFFT](https://raw.githubusercontent.com/DTolm/VkFFT/master/README.md) — header-only FFT/conv-библиотека с бэкендами Vulkan/CUDA/HIP/OpenCL, ядра компилируются в рантайме из GLSL. Умеет C2C/R2C/DCT и conv 1x1/2x2/3x3. Это аналог rocFFT/cuFFT, а не rocBLAS/MIOpen: полноразмерных conv под UNet (3x3 stride/pad/dilation-зоопарк MIOpen) и GEMM там нет. Потенциально — кросс-чек FFT-корректности, не замена MIOpen (D4).
- [CLBlast](https://raw.githubusercontent.com/CNugteren/CLBlast/master/README.md) — тюнируемый OpenCL BLAS (не Vulkan!): GEMM-ядра + autotuner + база тюнингов под конкретные GPU. Ближайший аналог «BLAS без вендора», но: (а) это OpenCL, не Vulkan; (б) «if out-of-the-box performance is poor, run the tuners first» — под gfx1010 готового тюнинга может не быть, придётся гонять тюнер самим; (в) уровень — далёк от tuned rocBLAS 7.1.1 (наши 7.81 TF fp32).
- Отдельные проекты (Vulkan Kompute GEMM-примеры, vkTune-стиль) — разрозненные hand-written шейдеры без базы тюнингов под Navi10.

Что это значит для B/C: GEMM/внимание на Vulkan = писать и тюнить всё с нуля (уровень Tensile, но без генератора ядер и без solver'ов). Tuned rocBLAS (B1, +60% одной заменой dll) и MIOpen-zoo (D4) на Vulkan **невосполнимы**: готовых эквивалентов нет, а написать «свой rocBLAS» — человеко-годы. Вывод: B1–B6/C1–C4 остаются на HIP.

## 3. llama.cpp Vulkan backend на 5700 XT — главный живой пример «ML без ROCm»

Проверено по исходникам/документации (свежий master):

- Сборка: `-DGGML_VULKAN=ON`, нужен Vulkan SDK (glslc) — [docs/build.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/build.md). Windows (w64devkit/Git Bash/MSYS2), Linux (LunarG SDK или `libvulkan-dev + glslc + spirv-headers`), macOS (MoltenVK/KosmicKrisp), Docker с `/dev/dri`. ROCm/HIP не нужен вообще.
- Признак работы: `ggml_vulkan: Using <GPU> | uma: X | fp16: 1 | warp size: 32`.
- Можно собирать несколько бэкендов рядом (`-DGGML_CUDA=ON -DGGML_VULKAN=ON`) и выбирать `--device` / `--list-devices` — бэкенды уживаются, что важно для сайд-кара.
- Покрытие (по листингу `ggml/src/ggml-vulkan/vulkan-shaders`, [API](https://api.github.com/repos/ggml-org/llama.cpp/contents/ggml/src/ggml-vulkan/vulkan-shaders)): есть **flash_attn_*** (`prefill`, `split_k_reduce`, `mask_opt`, `dequant`, `mmq_funcs`) — т.е. fused attention на Vulkan уже существует; есть **coopmat-варианты** (`*_cm.comp`) — путь через `VK_KHR_cooperative_matrix`, который наш драйвер expose'ит; есть `conv2d_mm`, `get_rows_quant`, `copy_to_quant` — т.е. кванты (включая k-quants через де квант-шейдеры) оффлоадятся полностью, `-ngl 99` реален.
- Ограничения, специфичные для 5700 XT (вывод из §1, не из замеров): coopmat-путь на RDNA1 почти наверняка медленнее/наравне subgroup-пути (эмуляция без матричных юнитов) — какой путь выберет рантайм, покажет только прогон; 8-битный dot не ускорен — k-quants идут через dequant→fp16, как и везде; UMA=0 (дискретка), VRAM 8 ГБ — потолок моделей как у HIP-пути (D5-оффлоад на CPU работает и там, и там).
- **Свежих опубликованных бенчмарков «Vulkan vs ROCm/HIP именно на 5700 XT» найти не удалось** (поиск API недоступен; в проверенных источниках цифр нет). Не выдумываю: вместо чужих цифр — рецепт замера ниже (30 минут на этом боксе).

## 4. Может ли Vulkan быть запасным/параллельным бэкендом ZLUDA

Что такое «Vulkan-бэкенд ZLUDA» технически: вместо PTX→AMDGPU (LLVM + comgr) — PTX→SPIR-V, вместо шимов cuBLAS/cuDNN/cuFFT (rocBLAS/MIOpen/rocFFT/hipBLASLt под капотом) — свои Vulkan-диспатчи.

| Потеряется | Комментарий |
|---|---|
| tuned rocBLAS 7.1.1 (7.81 TF fp32 / 6.68 fp16) | §2: замены нет; hand-шейдеры дадут ~стоковый уровень и ниже |
| hipBLASLt, MIOpen (conv zoo + solver'ы), rocFFT, rocSPARSE | всё заново или никак (Lt-эпилоги из §7 API-бэклога — только верхушка) |
| comgr/JIT-цепочка, `TRITON_PTXAS_PATH`, весь Triton-путь (FA из §0b) | Triton не умеет в SPIR-V-бэкенд для AMD; C-треки умирают целиком |
| Существующие шимы (cuBLAS 15, Lt 13, cuDNN legacy-conv, cuFFT 32, cuSPARSE) | переписывать все: объём — человеко-годы, итог — медленнее |
| HIP Graphs (D3), VMM/pools, `expandable_segments` | в Vulkan другая модель памяти/синхронизации |

| Приобретётся | Честная цена |
|---|---|
| Работа без ROCm-рантайма | Реально ценно только для инференс-сценариев — но их уже закрывает готовый llama.cpp-Vulkan без единой строчки нашего кода |
| Windows-стабильность | Наш стек и так на Windows (HIP SDK + Adrenalin); падения — от смешивания rocBLAS library (§0b), Vulkan тут не лечит |
| VUID-валидация | Ценна для отладки **наших** HIP-кернелов лишь косвенно (валидирует Vulkan API-usage, а не numerics); numerics-кроссчек дешевле через host-референс |

Оценка скоупа: **полный Vulkan-бэкенд ZLUDA = переписывание PTX-бэкенда + своего rocBLAS + своего MIOpen. Не месяцы — годы, с результатом хуже текущего.** Как «запасной» он не запасной: чинить ROCm-чудачества (dll-mismatch, clock-профили D1) Vulkan-путь не помогает, а дублирует.

## 5. Вердикт

**Нет — как бэкенд ZLUDA. Да — как соседний инструмент. Конкретно:**

1. **Инференс через llama.cpp-Vulkan параллельно стеку ZLUDA — делать.** Это готовый «ML без ROCm» на этой же карте: собирается за вечер (`cmake -B build -DGGML_VULKAN=ON`), HIP/ROCm не трогает, модели/кванты те же GGUF. Польза: (а) независимый перф-якорь для B6 (k-quants на 8 ГБ — их вотчина); (б) страховка «инференс работает, даже если ROCm-рантайм чудит»; (в) поархитектурные MMQ-конфиги `mmq-config-gcn.cuh` уже учтены как донор B6 (EXPERIMENTS §8.2) — теперь можно сверить их поведение вживую.
   Первый шаг (рецепт, ~30 мин): собрать Vulkan-билд, прогнать `llama-bench -m <та же GGUF> -ngl 99` (pp512 + tg128) и сравнить с HIP-билдом; записать в EXPERIMENTS §10 (новый раздел «Vulkan-якорь»). Ожидание без гарантий: pp близко, tg обычно ниже HIP из-за отсутствия tuned GEMM — сверить, а не предполагать.
2. **Vulkan как второй numerics-бэкенд для тестов — точечно, дёшево.** Маленький harness (Kompute или голый Vulkan compute, ~200 строк): прогнать B6-кандидаты (int8 unpack→fp16, k-quant dequant) и FA-тайлы, сверить с HIP-результатами бит-в-бит/eps. Это ловит баги транслятора (A2-стиль), не требует библиотек. Не делать до закрытия A-трека.
3. **VkFFT — только если понадобится FFT-кроссчек** (SD-хвост D4 почти весь про conv; приоритет низкий).
4. **Полный PTX→SPIR-V бэкенд ZLUDA — не делать.** Обоснование: §4, цена/выгода разгромно отрицательная; все треки B/C/D остаются на HIP + tuned rocBLAS.

Итого: Vulkan на Navi10 — полноценный compute-рантайм (всё нужное для инференса есть уже в драйвере 25.10), но не замена HIP-экосистеме. Правильная роль в проекте: **llama.cpp-Vulkan как параллельный инференс-якорь и страховка**, плюс опциональный кроссчек numerics. Одна строка в журнал — и дальше B1-доточка Tensile.
