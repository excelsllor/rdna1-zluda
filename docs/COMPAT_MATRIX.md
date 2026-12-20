# Compatibility matrix: llama.cpp, torch.compile, attention paths, ComfyUI

Date: 2026-11-26. GPU: RX 5700 XT (gfx1010, 8 GB), ZLUDA fork as of this repo.
Each attention path was run in a separate process because crash-prone backends
poison the CUDA context for the whole process.

## 1. Attention paths (fp16, B=1, H=8, D=64)

### Prefill: S=256, causal

| path | status | max err vs math | time |
|---|---|---|---|
| math SDPA (MATH backend) | **OK** | 0 | 0.266 ms |
| `sdpa_default` (PyTorch chooses backend) | **FAIL** | - | `unspecified launch failure` + `hipModuleLoadData ... 719` |
| `sdpa_flash` (FLASH_ATTENTION) | **FAIL** | - | `no available kernel` / launch failure |
| `sdpa_efficient` (EFFICIENT_ATTENTION) | **FAIL** | - | `unspecified launch failure` |
| `sdpa_cudnn` (CUDNN_ATTENTION) | **FAIL** | - | `FATAL: kernel fmha_cutlass...sm80 is for sm80-sm100` |
| Triton FA (`zluda_ops.flash_attention`) | **OK** | 0.00195 | 0.228 ms |
| flex attention (`torch.nn.attention.flex_attention`) | **OK** | 0.00195 | 3.93 ms (slow: block-mask path) |
| flash_attn shim (Triton FA backend) | **OK** | 0.00195 | 0.271 ms |
| xformers shim (Triton FA backend) | **OK** | 0.00195 | 0.274 ms |

### Decode: GQA 14 q / 2 kv heads, q_len=1, KV=1024, non-causal

| path | status | max err | time |
|---|---|---|---|
| math SDPA | **OK** | 0 | 0.305 ms |
| `sdpa_default` | **OK** | 0 | 0.277 ms (falls back to math) |
| Triton flash-decoding (GQA-aware) | **OK** | 6.1e-5 | **0.121 ms** (2.5x faster) |
| flash_attn shim (flash-decoding) | **OK** | 6.1e-5 | **0.113 ms** |
| xformers shim (flash-decoding) | **OK** | 6.1e-5 | 0.154 ms |

Rule: PyTorch's flash/efficient/cudnn SDPA backends are unusable under ZLUDA
(crash or wrong-arch cutlass fmha). `zluda_ops.auto` now disables them globally
and keeps MATH as the fallback; Triton FA (prefill) and flash-decoding (decode)
are the fast paths. Decode attention is 2.5x faster with flash-decoding; flex
attention works but is ~17x slower than Triton FA for prefill.

## 2. llama.cpp (custom compute_86-PTX build, full -ngl 99 offload)

| model / flags | status | result |
|---|---|---|
| F16, `-fa 0` | **OK** | pp64 1762 tok/s, tg4 172 tok/s |
| F32 GGUF, `-fa 0` | **OK** | pp64 2841 tok/s, tg4 139 tok/s (F32 prefill is faster than F16 because fp32 GEMM is faster on gfx1010) |
| F16, `-fa 1` | **FAIL** | `named symbol not found`: a specific fatnn kernel variant is not translated yet; not the absence of tensor cores (upstream PR #551 ships a software-fallback MMA for RDNA1/RDNA2 in this fork) - re-check on the current fork |
| Q4_K_M / Q8_0 (MMQ quant kernels) | **not testable safely** | Q4_K_M hangs the driver on this stack (requires reboot); Q8_0 uses the same MMQ kernel family - do not run without reboot readiness |

Official SASS-only llama.cpp builds remain unusable (no PTX for sm_86); the
custom build with `-DCMAKE_CUDA_ARCHITECTURES=86-virtual` is the supported path
(docs/LLAMACPP_ZLUDA_BUILD.md).

## 3. torch.compile

Raw `torch.compile(model)` fails while tracing SDPA: PyTorch selects the cuDNN
attention path during compilation, which hits
`FATAL: kernel fmha_cutlassF_f16... is for sm80-sm100` and aborts.
With MATH-only SDPA (the safe configuration; e.g. the `--attn math` wrapper in
bench/model_bench.py) compile succeeds for prefill:

| config | status |
|---|---|
| prefill compile (`mode=default`/`max-autotune-no-cudagraphs`, math SDPA) | **OK** - 6449-6733 tok/s prefill (vs 4525 eager) |
| prefill compile with raw SDPA backend selection | **FAIL** - cuDNN fmha arch fatal |
| prefill compile with `zluda_ops.auto` imported | **FAIL** - `InductorError: Triton Error [CUDA]: error` |
| decode compile with StaticCache | **FAIL** - Inductor kernel generation (`Triton Error [CUDA]`) |
| decode compile with DynamicCache | unusable - recompiles per token (0.27 tok/s measured earlier) |
| `mode=reduce-overhead` (CUDA graphs in Inductor) | **FAIL** - graph capture unsupported |

Working recipe: use `torch.compile` for **prefill only**, with math SDPA (or
Triton FA through zluda_ops but *outside* the compiled region), and keep decode
on CUDA-graph replay (`zluda_ops.graph_decode.GraphDecoder`).

## 4. ComfyUI (target resolution 0.5 MP = 704x704)

- Base-mode launcher (`comfy-zluda.cmd`) starts python and imports ComfyUI but
  **did not reach the HTTP API within 200 s** under ZLUDA (process alive, no
  error in the log) - startup is either very slow or stuck in an import.
- Custom-nodes launcher (`comfy-zluda-nodes.cmd`) fails during node startup:
  `comfyui-sam3` prestartup script raises `No module named 'comfy_env'`, and
  the startup does not complete.
- Available assets: Flux-like GGUF `unstableRevolutionF2K_AlphaF2K4BQ51.gguf`
  (2.87 GB), `flux2-vae.safetensors`, Qwen3-VL GGUF text encoders; custom nodes
  for GGUF/Flux/attention exist under `D:\comfyui\Data\CustomNodes`.
- e2e 0.5 MP generation: **not completed in this cycle**. Blocker: ComfyUI
  startup under ZLUDA + the Flux GGUF pipeline requires its matching text
  encoders and more VRAM than a 8 GB card has together with the runtime.
  Plan: after a fresh reboot, launch with only the required nodes
  (ComfyUI-GGUF + flux2k), 704x704, 1-4 steps, and measure.

## 5. Summary of what does NOT work (documented)

1. PyTorch fast SDPA backends (flash/efficient/cudnn) -> crash / wrong-arch kernels.
2. llama.cpp `-fa 1` (a specific fatnn kernel variant is still not translated, even though software-fallback MMA exists) and quantized MMQ models (Q4/Q8 hang).
3. torch.compile for decode (StaticCache) and reduce-overhead (CUDA graphs).
4. ComfyUI startup / Flux GGUF e2e under ZLUDA (not yet achieved).
5. fp64 BLAS (cublasDgemm), cublasDgemv (fp64 only; fp32/fp16 GEMV work).
6. CUPTI/torch profiler traces are empty; GPU clocks cannot be fixed (ADL).
## 2026-11-29: torch.compile decode retry with workarounds (still blocked)

Retried the StaticCache decode compile with a fresh `TORCHINDUCTOR_CACHE_DIR`,
`TORCHINDUCTOR_CUDAGRAPHS=0` and `TORCHINDUCTOR_MAX_AUTOTUNE=0` (no zluda_ops
auto): still fails while loading/launching Inductor-generated Triton kernels
(`zluda: hipModuleLoadData failed for gfx1010:xnack- ... Err(hipErrorCode_t(719))`,
`RuntimeError: CUDA error: unspecified launch failure`). Inductor kernel generation
remains the blocker for decode compile; prefill compile (math SDPA) and raw
CUDA-graph replay (`zluda_ops.graph_decode.GraphDecoder`) remain the working
paths. GPU state after the failed launch: see sanity run in the same commit.


## 2026-11-29: llama.cpp experiments (FA=1, Q4 + FORCE_CUBLAS)

Both were attempted on the current fork under kill-only supervision; the GPU
survived both (driver not wedged this time).

- **F16, `-fa 1`:** still fails. `ggml_cuda_flash_attn_ext_mma_f16_case`
  (fattn-mma-f16.cuh:2252) calls
  `cudaFuncSetAttribute(fattn_kernel, MaxDynamicSharedMemorySize, ...)` and ZLUDA
  returns `CUDA error: named symbol not found` -> the specific fatnn MMA kernel
  variant is not resolvable/translatable (software-fallback MMA covers only a few
  mma/ldmatrix shapes). FA=0 (vector kernels) remains the working path.
- **Q4_K_M + `GGML_CUDA_FORCE_CUBLAS=1`:** model/device init succeeds (8176 MiB,
  CC 8.6) but the run hangs during model loading/dequant before any benchmark
  line; the watchdog killed it after the timeout, driver stayed healthy. MMQ was
  already unusable; FORCE_CUBLAS does not rescue Q4_K_M at this stage.
- Practical state unchanged: llama.cpp works only with the custom compute_86-PTX
  build, F16 GGUF, `-fa 0`, `-ngl 99`, graphs/PDL disabled.


## 2026-11-29: агентный тест-флот (127 PASS / 7 FAIL)

Полный отчёт: docs/AGENT_TEST_REPORT_2026-11-29.md (собран верификатором по
артефактам на диске), сырые артефакты: bench/results/agent-tests-20261129/.

- **Инфраструктура 4/4**: GPU-гейт PASS (36 проверок, 0 регрессий), safe-run
  exit 0, CPU pre-commit PASS, check_patch OK.
- **CUDA runtime**: runtime-probe 10/11; infra_probe теперь **20/25** после
  исправления probe-бага (pinned NameError -> честный FAIL). Память/стримы/
  события/графы: alloc/copy/free бит-в-бит, 2-стримовый fork/join err 0.0,
  graph capture+3 replay детерминированы, mem_get_info точен (8176 MB).
- **CUDA-библиотеки 39/39**: cuBLAS fp32/fp16/bf16/batched/GEMV/addmm,
  cuFFT fft/ifft+C2C+rfft2 (err ~1e-7), cuSPARSE COO/CSR mm (integer exact 0.0),
  cuRAND randn/rand/generator/dropout детерминизм, cuDNN conv/pool/convT,
  expected-fail BN/LSTM и fp64/cuSOLVER (подтверждены точные ошибки).
- **Ядра/шимы/квант 50/50**: phase2 9/9, shim 4/4, multirow GEMV 18/18
  (padded путь 1.06-2.75x), fused attention 1.21-1.27x @1k и 32/32 токенов,
  int4 1.07-3.24x, int8 2.94-12.09x vs dequant-путь.
- **Движки 4/5**: llama.cpp F16/F32 -fa 0 работают (в общем прогоне pp64 1070 /
  tg8 25.7 — под контеншеном агентов; чистые замеры ранее 1762/172); -fa 1
  ожидаемо падает (named symbol) и Q4 не тестировался; ComfyUI startup 16-54 c
  (0.45.0, 1058 нод base / 1668 nodes), e2e генерация вне ZLUDA-скоупа.

### Новые инфраструктурные проблемы (agent fleet, 2026-11-29)

1. **cuFFT/cuSPARSE teardown crash:** после корректных результатов процесс
   падает на DLL_PROCESS_DETACH (0xC0000409 / 0x80000003); минимальные репро:
   matmul exit 0, torch.fft.fft 0x80000003, torch.sparse.mm 0xC0000409.
   Результаты/JSON валидны, но **exit code ненадёжен** для CI (добавить
   нормализацию кодов в гейте/скриптах).
2. **pinned root cause:** ZLUDA nvcuda/hip корректно отдают memoryType 1/2, но
   cudart64_110 `cudaPointerGetAttributes` возвращает type=3 (managed) для
   torch-тензоров, а `cudaHostGetFlags` = 801 NotSupported → `is_pinned()` всегда
   False. P2: реализовать `cudaHostGetFlags/cuMemHostGetFlags` и поправить
   type для host-памяти.
3. **infra_probe bug:** `NameError: name 't' is not defined` в pinned-проверке
   (ложный OK/NameError) — исправлено: теперь честный FAIL, SUMMARY 20/25;
   teardown-краш самого probe связан с п.1 (не влияет на JSON).


## 2026-12-01: cuDNN/MIOpen — что реально работает

Проверено на текущей сборке (`bench/cudnn_status.py`,
`bench/conv.py --quick`, артефакты `bench/results/cudnn_status-20261201-190808.json`,
`bench/results/conv-20261201-190659.json`). ZLUDA маппит cuDNN на MIOpen
(`zluda_dnn`); `torch.backends.cudnn.version()` = 91301.

| операция | статус | детали |
|---|---|---|
| conv2d NCHW fp32/fp16 forward | **OK** | корректность fp32 max_abs 1.9e-5 vs CPU |
| conv2d NCHW forward+backward | **OK** | (8,64,56,56,64,3x3) fp16 fwd 0.93 ms / fwd+bwd 3.46 ms; fp32 fwd 0.24 ms / 1.27 ms |
| conv2d channels_last | OK, но **очень медленно** | fp16 23.2 ms vs 0.93 ms NCHW (25x); fp32 33.7 ms vs 0.24 ms (не использовать) |
| depthwise / groups conv | OK | finite, корректные значения |
| convTranspose2d | OK | shape/finite |
| max_pool2d / avg_pool2d | OK | |
| BatchNorm2d **fp16** (cuDNN path) | OK | |
| BatchNorm2d **fp32** (cuDNN path) | **FAIL** | CUDNN_STATUS_NOT_SUPPORTED (MIOpen) |
| BatchNorm fp32 через native fallback | **OK** | `zluda_ops.cudnn_fallback` (autoload в `zluda_ops.auto`), max_abs 7.2e-7 |
| LSTM/GRU raw cuDNN | **FAIL** | CUDNN_STATUS_INTERNAL_ERROR (MIOpen kernel: invalid argument) |
| LSTM/GRU через `rnn_context()` fallback | **OK** | runs на native RNN (медленнее), shape корректны |
| fp64 conv / Dgemm | **FAIL** | нет fp64 Tensile/rocBLAS GEMM — известное ограничение |

### conv1d / conv_transpose1d (2026-12-01)

PyTorch на ZLUDA прогоняет conv1d через cuDNN->MIOpen (1d разворачивается в
2d-дескриптор). Проверено `bench/conv1d_status.py`,
артефакт `bench/results/conv1d_status-20261201-191428.json`:

| кейс | результат |
|---|---|
| conv1d fp32 forward, корректность vs CPU | **OK**, max_abs 2.98e-6 |
| conv1d fp16 forward, корректность (vs fp32-референс) | **OK**, max_abs 7.5e-3 |
| (1,80,1000) -> 64, k3 | fp32 fwd **0.092 ms** (fwd+bwd 0.467); fp16 fwd 0.133 ms |
| (8,256,256) -> 256, k3 | fp32 fwd **0.384 ms** (1.518); fp16 fwd 1.060 ms (2.116) |
| stride=2 (8,256,256) -> 256 | fp32 fwd 0.531 ms (1.142); fp16 1.022 ms (1.551) |
| depthwise (4,64,4096) k3 | fp32 fwd 0.144 ms (0.539); fp16 0.164 ms (1.712) |
| conv_transpose1d fp16/fp32 | **OK** |
| channels_last_1d | не применимо в этом torch (нет `torch.channels_last_1d`); обычный NCHW-путь |

Итог по conv1d: **работает полностью** (forward/backward, stride/dilation,
groups/depthwise, transpose), fp32 обычно быстрее fp16 на малых/средних длинах —
та же картина, что у conv2d. Wav2vec/CRNN/MMVC-подобные пайплайны на conv1d
должны идти без fallback'ов.

Итог: **conv/pool/convT/depthwise работают** (NCHW — быстро; fp16 conv медленнее
fp32 на этом shape, fp16-выигрыш только на больших batch), **BN ограничен
fp16-путём**, **RNN только через fallback**. Приложения с channels_last
(часть SD/ComfyUI путей) запускаются, но теряют порядок величины скорости —
предпочтителен NCHW.

## 2026-11-29: torch.linalg после фиксов cublas (apply ref выше)

| операция | статус | примечание |
|---|---|---|
| torch.matmul (fp16/bf16/fp32) | OK | 19/19 корректность |
| torch.linalg.solve/inv (n=8..256) | OK | vendor cuSOLVER + наши cublas trsm_v2/getrsBatched/getrfBatched |
| torch.linalg.lu | OK | |
| torch.linalg.svd | OK | |
| torch.linalg.det | OK | |
| batched torch.linalg.solve | OK | getrfBatched/getrsBatched через hipsolver |
| torch.linalg.eigvalsh | FAIL | vendor cusolverDnSsyevj INTERNAL_ERROR под ZLUDA (open) |


## 2026-11-29: CUDA graphs - итог

Capture/replay работает полноценно (multi-kernel, rocBLAS+Triton, полный
decode-шаг). Скорость декода 0.5B/1k ctx: eager 44.2 ток/с, graph replay
91.9 ток/с, graph+fused 115.8 ток/с; end-to-end graph generate 72.6/90.4 ток/с,
токены 8/8 совпадают с eager. Детали: docs/CUDA_GRAPHS_ZLUDA.md.

## 2026-12-07: FLA (flash-linear-attention) — GLA/GDN/RWKV6/RWKV7/DeltaNet работают

Причина «Triton Error [CUDA]: error» при загрузке FLA-кернелов: FLA включает
tf32 `tl.dot` (считает, что cc>=8 ⇒ есть tensor cores), а ZLUDA не парсит
`mma.m16n8k8.tf32`; дополнительно мешали устаревший кэш Triton и
float-литерал `20.` в PTX. Исправлено: `zluda_ops/fla_compat.py`
(`IS_TF32_SUPPORTED=False`, переписывание `tl.constexpr('tf32'/'tf32x3')`,
`TRITON_F32_DEFAULT=ieee`, чистка кэша), дефолт в `run-zluda.cmd`, фикс
лексера PTX-литералов. Проверка: `bench/fla_fixtest.py` — GLA/GDN/RWKV7
fwd+bwd OK (расхождение с эталоном 1.2e-04 / 5.0e-03 / 9.8e-04),
`bench/fla_probe.py` — 16/17 OK (единственный SKIP — Mamba3, внешний
`mamba_ssm`; Mamba2 работает через naive fallback). RWKV-7: работают
`chunk_rwkv7`, `fused_recurrent_rwkv7` и слой `RWKV7Attention`; нюансы —
`layer_idx=0` + `num_hidden_layers`, `o_proj` zero-init, `scale` по
умолчанию разный у chunk/recurrent. Авто-подключение проверено отдельно
(`ZLUDA_AUTO_OPS=1` + свежий кэш, `bench/fla_autoinstall_check.py` →
`AUTOINSTALL OK`). Подробности: docs/FLA_ZLUDA.md.

## 2026-12-07: Mamba2/Mamba3 — быстрый путь через pure-Triton mamba_ssm

- Найден и исправлен **общий баг ZLUDA**: runtime src-size `cp.async` для
  маскированных загрузок в software-pipelined циклах (`num_stages>=2`).
  ZLUDA отбрасывала регистр размера и копировала 16 байт вместо zero-fill —
  любые pipelined Triton-ядра получали мусор (bmm dstate=16: max err 77 → 0;
  chunk_scan: 36 → 1.9e-6). Фикс: `ptx_parser/src/{ast.rs,lib.rs}` +
  `ptx/src/pass/llvm/emit.rs`; регрессия `bench/cpasync_zero_fill_test.py`
  (5/5, max_err 0.0).
- `mamba_ssm`-шим `integrations/mamba_ssm/` — только Triton-кернелы из upstream
  `state-spaces/mamba` main (commit e9594ce, Apache-2.0), без CUDA/C++ сборки.
  Mamba3 SISO forward портирован с TMA на masked `tl.load`/`tl.store`, autotune
  приглушён до одной безопасной конфигурации; step-ядро (pointer-based) +
  адаптер `ops/cute/mamba3/mamba3_step_fn.py` для decode-пути FLA.
- Активация автоматическая: `venv/zluda_ecosystem.pth` добавляет
  `G:\zluda\integrations` в sys.path (`tools/install_ecosystem.py`), FLA видит
  `is_fast_path_available=True`.
- Скорость Mamba2 (fast vs naive `torch_forward`, CUDA events, batch=1, fp16):
  hidden=512 — T=512 **2.2x** (1.45 vs 3.19 мс), T=2048 **5.6x** (2.73 vs
  15.31 мс); hidden=64 — naive быстрее на малых T (0.4–0.5x), fast выигрывает
  с ~2k (2.9x). Численно fast совпадает с naive: max err 1.95e-3, rel 5e-4.
- Mamba3 (без шима не работает вовсе): prefill hidden=512 T=512 — 1.49 мс
  (344k ток/с), T=2048 — 6.18 мс (332k ток/с); decode hidden=64 — 0.85 мс/ток
  (1173 ток/с). Cached-vs-full расхождение 4.0e-3 (T=16) / 6.4e-3 (T=65);
  kernel-level forward vs upstream ref — rel 3.4–3.8e-2 (в пределах upstream
  `rtol=1e-1`, приближённые inline-PTX exp/tanh/cos/sin).
- Ограничения: только инференс (тренировочный fused-путь требует
  `causal_conv1d` CUDA-расширение), MIMO/TileLang-варианты не поддерживаются,
  Mamba3 только через шим. Детали: docs/MAMBA_ZLUDA.md.

## 2026-12-10: TF32 MMA, VMM, кэш-ключ компилятора, GEMV M=1

- **TF32 MMA.** Добавлена продукция `mma.sync.aligned.m16n8k8` с `.tf32` (A/B):
  `ptx_parser` (тип `ScalarType::Tf32` + грамматика), эмиттер (`m16n8k8` вместо
  `m16n8k16` для tf32), шим `mma_sync_aligned_m16n8k8_row_col_f32_tf32_tf32_f32`
  (сбор A-квада/столбцов B через `ds_bpermute`, 8 FMA на элемент, операнды
  усекаются маской 0xFFFFE000 до 10-битной мантиссы tf32). Проверка
  `bench/tf32_mma_test.py`: против эталона на усечённых операндах **max_rel = 0.0**,
  против полного fp32 — 4.495e-3 (128³). Это исходная причина падения FLA:
  `load_binary` возвращал пустой модуль из-за нераспознанного `mma…tf32`.
  Дефолт FLA остаётся IEEE (`zluda_ops/fla_compat.py`), tf32 теперь загружается
  и работает. E2E-проверка `bench/gla_tf32_e2e.py` (свежий `TRITON_CACHE_DIR`,
  без fla_compat): `chunk_gla` с tf32-путём компилируется и даёт finite-выход
  (absmean 0.839, shape (2,64,4,32)), второй вызов — из тёплого кэша.
- **VMM.** `cuMemGetAllocationGranularity/AddressReserve/Create/Map/SetAccess/
  GetAllocationPropertiesFromHandle/RetainAllocationHandle/Unmap/AddressFree/Release`
  реализованы в `zluda/src/impl/memory.rs` через HIP VMM (`hipMemCreate` и др.).
  `bench/vmm_test.py`: granularity min=65536/recommended=262144, reserve 0x404000000
  (2 MiB), свойства PINNED/device 0, `cuMemsetD8_v2` + `cuMemcpyDtoH_v2` → 2 MiB
  нулей записаны 0x2A и прочитаны байт-в-байт. Ограничение: torch 2.7.1+cu118
  собран без `PYTORCH_C10_DRIVER_API_SUPPORTED`, поэтому `expandable_segments`
  остаётся недоступен в этом колесе (VMM нужен кастомным аллокаторам/новым колёсам).
- **Кэш-ключ компилятора (A1) и дамп (A2)** перенесены из `fork/RDNA1_Doman`:
  в `ExtraCacheAttributes` добавлены `compiler_inputs` (blake3 от
  `llvm_zluda::compile::baked_inputs()` + `ptx::baked_bitcode()`, т.е. от
  shim/ockl/PTX-биткодов) и `wave64`; старые записи кэша инвалидируются
  автоматически. `ZLUDA_DUMP_DIR=<dir>` сохраняет `zluda_NNNN_{asm,elf,linked.ll,
  opt.ll,o}`; `ZLUDA_ERRLOG=1` печатает разрешение `cuGetProcAddress` для
  Graph/Capture-символов.
- **cuBLAS GEMV M=1** (`zluda_blas/src/gemv.rs`, HSACO gfx1010 из ветки, перехват
  в `gemm_ex`/`gemm_batched_ex`/`gemm_strided_batched_ex` для layout'ов mv/addmm):
  addmm M=1 на RX 5700 XT (warm, ms/iter) — fp16 2048² 0.084→**0.043 (2.0x)**,
  8192×2048 1.73→**0.112 (15.4x)**, 1024×16384 0.70→**0.094 (7.4x)**;
  bf16 2048² 0.775→**0.044 (17.5x)**, 8192×2048 2.27→**0.112 (20.2x)**,
  1024×16384 3.99→**0.095 (42x)**; fp32 без изменений. `F.linear` идёт тем же путём.
  Точность: fp32 rel_med ≤2e-6, fp16 ≤1.7e-4, bf16 ≤1.4e-3 (ожидаемое округление).
  Выключение: `ZLUDA_GEMV_M1=0`; трассировка: `ZLUDA_GEMV_TRACE=1`.
- **Деплой.** torch грузит `cublas64_11.dll` (а не `cublas.dll`) из `target\release`,
  поэтому после `cargo build` нужно запускать `tools\deploy_shims.ps1`
  (обновляет versioned-копии; `-Check` — только проверка). Занятые чужими
  процессами файлы скрипт перечисляет и завершается с кодом 1.

## 2026-12-11: CUDA graphs (починка capture и быстрый replay), packed `setp`

- **Крах `hipStreamEndCapture` при захвате backward.** Причина: autograd во время capture делает
  `hipEventRecord` на capture-стриме, затем `hipStreamWaitEvent` с другого стрима → `hipErrorStreamCaptureImplicit`,
  после чего вендорный рантайм падает в `hipStreamEndCapture` (0xC0000005). Фикс в `zluda/src/impl/stream.rs`:
  реестр событий, созданных внутри capture (`capture_events`), ожидание на них не передаётся в HIP; `event.rs`
  снимает событие с учёта при destroy; `memory.rs` не делает эмулирующее зануление с `hipStreamSynchronize`
  во время capture.
- **Replay теперь исполняет ZLUDA, а не `hipGraphLaunch`.** Во время capture записываются launch/memcpy/memset
  (`function.rs`, `memory.rs`), аргументы копируются, а `cuGraphLaunch` проигрывает план обычными HIP-вызовами.
  Библиотечные GEMM (cuBLAS/cuBLASLt) записываются через экспорты `zluda_graph_is_capturing` /
  `zluda_graph_record_library` (`zluda_blas/src/graph_hook.rs`, `zluda_blaslt/src/graph_hook.rs`) и проигрываются
  вызовом тех же `rocblas_gemm_ex`/rocBLASLt. Неподдерживаемый узел → fallback на `hipGraphLaunch`;
  `ZLUDA_GRAPH_HIP_REPLAY=1` — принудительно вендорный путь.
- **Цифры (gdn2 D=168 H=3, batch 2 seq 256, `bench/gdn2_graph_bench2.py`, wall-clock, `--iters 50`)**:
  mode 0 eager 2.61–3.31 мс → replay **1.87 мс (1.40–1.77x)**; mode 1 (GDN2_FUSED=1) 2.97–3.14 →
  **1.72–1.76 мс (1.72–1.78x)**; loss/grad diff 0.0. Вендорный `hipGraphLaunch` на том же графе — 1.99 мс ровно
  (наш replay в 2–7x быстрее). План: 86 команд (80 ядер, 3 библиотечных GEMM, 3 D2D memcpy) = 86 узлов
  вендорного графа.
- **Важно про измерения.** `torch.cuda.Event` видит только GPU-таймлайн: у eager ~2.5 мс/шаг уходит на
  CPU-очередь и в событие не попадает, а replay ставит 86 команд за ~0.1 мс. Поэтому event-числа показывают
  «граф в 6–10x медленнее», хотя сквозной цикл обучения с графом в 1.4–1.8x быстрее. В бенче теперь есть
  `eager_wall_ms`/`graph_wall_ms`/`wall_speedup` — решения по обучению принимать по wall.
- **Ограничения.** Legacy default stream захватывать по-прежнему нельзя (ограничение HIP). После HIP-capture
  обычные eager-запуски в том же процессе остаются медленнее (~2.5 мс/шаг); воспроизводится и на чисто
  вендорном пути — побочный эффект HIP, не нашего рекордера. Графы помогают launch-bound нагрузкам,
  GPU-bound шагу не дают ничего.
- **Packed `setp`.** `emit_setp` (`ptx/src/pass/llvm/emit.rs`) распаковывает `f16x2/bf16x2/u16x2/s16x2`,
  сравнивает половины отдельно и пишет два предиката — это чинило падение torch.compile/Triton
  (relu/clamp/where fp16). Батарея блокеров 13/13, включая torch.compile mm+relu.
- **Диагностика.** `ZLUDA_GRAPH_DEBUG=1` (типы узлов/план), `ZLUDA_GRAPH_STATS=1|2` (план и CPU-времена),
  `ZLUDA_DUMP_DIR` (IR/asm модулей).

## 2026-12-11 (2): compute capability 8.5 → 8.6, Triton `sm_85` / `llvm.nvvm.shfl.sync` abort

**Симптом.** Любое Triton-ядро с warp-редукцией (`tl.sum`, `tl.max`, softmax, `tl.cumsum`) роняло процесс:
`LLVM ERROR: Cannot select: intrinsic %llvm.nvvm.shfl.sync.bfly.i32` (или `...up.i32`), exit code
`-2147483645 (0x80000003)`. Затрагивало fla GDN-2, fused-LN/softmax и torch.compile (Inductor генерирует
Triton-ядра), причём даже модели без редукций — падал первый же Triton-компил.

**Причина.** ZLUDA по умолчанию рапортовала compute capability **8.5**. Triton берёт её из драйвера и
строит NVPTX-таргет `sm_85`, которого в LLVM нет:
`'sm_85' is not a recognized processor for this target (ignoring processor)`. LLVM откатывается на
сабтаргет без поддержки `shfl.sync`, и SelectionDAG не может выбрать интринзик. Воспроизводилось только
без переменной `ZLUDA_CC`: `z_direct.ps1` выставляет `ZLUDA_CC=8.6`, а ручные inline-окружения — нет.

**Исправление.** `zluda_common/src/constants.rs`: дефолт 8.6 и `normalize_compute_capability()`,
мапящая явную 8.5 → 8.6 (настоящей NVIDIA-части 8.5 не существует; ближайшая Ampere-совместимая — 8.6).

**Проверка (без `ZLUDA_CC`).** `z_red_test.py sum` — 18.62016 против эталона (было падение),
`cumsum err 4.8e-06`, `softmax err 1.9e-09`; `z_compile_nored.py` — `COMPILE OK`, 0.80 ms/step;
`z_compile_test.py` — `DONE`; `z_graph_test.py` — `DONE` (единственный FAIL — сам тест-скрипт: AdamW без
`capturable=True`); `z_setp_test.py` — `clamp f32 err 0`, `dot_fp16 err 1.5e-05`.

**Wave64.** `ZLUDA_WAVE64=1` теперь компилируется без LLVM-ошибки, но результаты неверны
(`sum -76.63` против эталона `-66.41`): гость (Triton/ATen) компилируется под `warp_size=32`, WGP даёт
2×64 волны, редукции по LDS расходятся. Волна остаётся экспериментальной и непригодной для работы.
После апгрейда первый запуск перекомпилирует Triton-ядра: arch-строка в его кэше меняется с `sm_85` на `sm_86`, поэтому кэш промахивается один раз (дальше — как обычно).
## 2026-12-11 (2): полный охват rocBLAS GEMM в CUDA-графах

На реальных моделях GEMM-ядра запускает rocBLAS, а не CUDA-драйвер, поэтому
рекордер ZLUDA видел только `rocblas_gemm_ex`: граф из 10 293 узлов давал план
из 10 173, `capture_matches_graph` его отвергал и запуск уходил в vendor
`hipGraphLaunch` (~100 мкс/узел на RDNA1 Windows, около 1 с).

Теперь `zluda_blas/src/graph_hook.rs` пишет в план все точки входа, способные
запустить ядро rocBLAS: `rocblas_gemm_ex`, `rocblas_hgemm`, `rocblas_sgemm`,
`rocblas_sgemm_strided_batched`, `rocblas_gemm_batched_ex`,
`rocblas_gemm_strided_batched_ex` и собственный GEMV-ядро M=1 из
`try_gemv_m1`. Скаляры (alpha/beta) копируются по значению на этапе capture,
указатели — как `usize`, replay повторяет тот же вызов rocBLAS на stream графа.

Проверка `bench/graph_lib_entries.py` (по одному графу на форму): mm fp16/fp32/bf16,
addmm, bmm fp16/fp32, baddbmm, mv — 8/8, `maxdiff 0.0`, планы используются,
сообщений «recorded commands do not match» нет; то же с
`ROCBLAS_USE_HIPBLASLT=0`. GDN-2: wall 1.29x / 1.40x, diff 0.0.

Ожидаемый эффект на реальной модели: ~1.3 мкс/узел CPU (~13–15 мс) плюс
GPU-время вместо ~1 с у vendor-пути.
## 2026-12-11 (3): графы — slack по ядрам библиотек, кэш replay-точек, GPU/CPU проба

На реальной модели (10 293 узла-ядра) вскрылись две вещи. Во-первых, вызов
rocBLAS/hipBLASLt может запускать больше одного HIP-ядра (split-K, epilogue),
поэтому в vendor-графе ядер бывает больше, чем команд в плане (10 293 против
10 281), и старый строгий тест на равенство сбрасывал такой граф на vendor
`hipGraphLaunch`. Теперь `capture_matches_graph` требует
`vendor_kernels >= recorded_kernels` при точном совпадении memcpy/memset:
лишние ядра принадлежат библиотечным вызовам и воспроизводятся самим вызовом;
`ZLUDA_GRAPH_STRICT=1` возвращает строгую проверку для диагностики.
Во-вторых, replay-точка шима резолвилась на каждую команду
(`GetProcAddress` под loader lock), что на планах с тысячами библиотечных
вызовов съедало время; теперь она кэшируется в `OnceLock`. Замер на 400 GEMM
96³ fp16: replay 10.7 → **1.9 мс** (eager 3.7 мс, т.е. 2x быстрее eager).
Добавлена диагностика `ZLUDA_GRAPH_SYNC=1` — печатает GPU-время replay
(`[graph] replay gpu (synced) … ms`), чтобы отделять время плана от времени
Python/autograd. GDN-2: mode 0 — 1.15x, mode 1 — 1.41x end-to-end, численно
точно.

## 2026-12-12: параллельная компиляция Inductor на Windows

Inductor компилирует Triton-ядра в пуле процессов: `SubprocPool` держит один
постоянный рабочий процесс на поток, связанный с родителем парой `os.pipe()`
через `subprocess.Popen(pass_fds=...)`. Windows `Popen` не поддерживает
`pass_fds`, поэтому `TORCHINDUCTOR_COMPILE_THREADS=8` падает с
`AssertionError: pass_fds not supported on Windows.` (torch 2.7.1,
`torch/_inductor/async_compile.py:219`), и компиляция остаётся последовательной.
Обход через `TORCHINDUCTOR_WORKER_START=spawn` работает, но каждый воркер
заново импортирует torch, из-за чего в среднем выходит медленнее
последовательной компиляции (замер на 12-слойной модели: 8.38 → 9.17 с).

`tools/patch_torch_inductor_win.py` патчит активный PyTorch так, что на Windows
«процессный» пул заменяется на `ThreadPoolExecutor` (`AsyncCompile.pool()`);
POSIX-путь не меняется. Triton и его LLVM-бэкенд отпускают GIL, поэтому ядра
компилируются параллельно — без импорта torch в воркерах и без требования
`if __name__ == "__main__"`.

Замер (12-слойная MLP: gelu/silu/tanh/relu + layer_norm + softmax, 128×512 fp16,
свежие кэши, по 3 прогона): 8.30 с в среднем на 1 потоке против 7.12 с на 8
(1.16x, −14 %); выигрыш тем больше, чем большую долю времени занимает
кодогенерация Triton. Патч идемпотентен, `--revert` возвращает оригинал из
`async_compile.py.bak_winpar`. После патча рядом с репозиторием пишется маркер
`.inductor_parallel` с числом потоков; `run-zluda.cmd` читает его и выставляет
`TORCHINDUCTOR_COMPILE_THREADS`, если переменная не задана. Без маркера
поведение лаунчера не меняется.

Использование:

```bat
venv\Scripts\python.exe tools\patch_torch_inductor_win.py          :: применить
venv\Scripts\python.exe tools\patch_torch_inductor_win.py --check  :: статус
venv\Scripts\python.exe tools\patch_torch_inductor_win.py --revert :: вернуть как было
```


## 2026-12-12: cuDNN batch norm, deterministic conv, pyiqa on ZLUDA

- `zluda_dnn` had no batch normalization at all: every BN network (NIMA,
  CLIP-IQA, TOPIQ, MANIQA, HyperIQA) failed with
  `cuDNN error: CUDNN_STATUS_NOT_SUPPORTED`.
- Implemented on top of MIOpen: `cudnnBatchNormalizationForwardInference`,
  `...ForwardTraining`, `...Backward`, `cudnnDeriveBNTensorDescriptor` and the
  cuDNN-8 "Ex" wrappers (`...ForwardTrainingEx`, `...BackwardEx`, workspace and
  reserve-space size getters), which is the API PyTorch 2.7 actually calls.
- Training-mode BN reaches MIOpen but its spatial HIP kernel does not compile
  with this ROCm preview's hiprtc (`MIOpenBatchNormFwdTrainSpatial.cpp` ->
  `reduction_functions.hpp` invalid operands), reported as
  `CUDNN_STATUS_INTERNAL_ERROR`. Inference BN and the whole conv path work.
- Second bug found: pyiqa evaluates under
  `torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True)`.
  The deterministic filter asks for convolution algorithm 5
  (IMPLICIT_PRECOMP_GEMM), MIOpen never offers it, the workspace getter
  returned 0 and `cudnnConvolutionForward` could not fit any cached solution
  (`Unable to find a valid cuDNN algorithm to run convolution`). The workspace
  getter now falls back to the first cached solution (the one `run_solution`
  would pick) and the algorithm descriptor reports DETERMINISTIC.
- Verified numerically against CPU: BN inference maxdiff 4.8e-07, conv 1x7 and
  3x3 under deterministic flags 1.7e-06 / 2.4e-06, resnet18 eval 2.6e-06.
- Remaining: PyTorch's memory-efficient attention kernels
  (`fmha_cutlassF_*_sm80`) are built for sm80+ and abort on ZLUDA with
  `FATAL: kernel ... is for sm80-sm100` followed by
  `unspecified launch failure`. `tools/patch_pyiqa_sdpa.py` wraps pyiqa metric
  evaluation in `torch.backends.cuda.sdp_kernel(enable_flash=False,
  enable_math=True, enable_mem_efficient=False)`; all seven metrics then pass:

  | metric | result |
  | --- | --- |
  | musiq | 49.4985 |
  | nima | 4.9253 |
  | clipiqa | 0.6004 |
  | topiq_nr | 0.3989 |
  | maniqa | 0.3238 |
  | hyperiqa | 0.2670 |
  | brisque | 92.3845 |
## 2026-12-13: compressed fatbin payloads patched in memory (relu/clamp modules)

After a clean rebuild, `torch.relu` (and every kernel from `TensorCompareKernel.cu`,
e.g. `clamp`) failed with `CUDA error: named symbol not found`, while `zeros`, `add` and
`mm` worked. Dumps showed the module compiling to `amdhsa.kernels: []`.

Root cause: the fatbin entry for that module is LZ4-compressed and lives inside the
mapped `torch_cuda.dll` image. Something in the process (the CUDA runtime marks
compressed chunks it already handled) patches two bytes of that image before ZLUDA sees
it, so the LZ4 stream decompresses into a corrupted PTX text (72 non-ASCII bytes, no
`define amdgpu_kernel`). The DLL on disk still holds the original bytes and decodes to
valid UTF-8; comparing our in-memory payload with the file showed exactly two differing
bytes (XOR 0x10 each), deterministically on every run.

Fix: `dark_api/src/fatbin.rs` now validates LZ4-decoded PTX as UTF-8 and, when it is not
valid, locates the same payload in the mapped PE file (VirtualQuery ->
GetModuleFileNameW -> PE section table -> file offset) and decompresses the pristine
bytes from disk instead.

Verified: `torch.relu` and the op battery pass, `tmp/dnn_numeric.py` (BN, deterministic
conv, resnet18) stays at ~1e-6, `bench/graph_lib_entries.py` 8/8 `maxdiff 0.0`, GPU CI
green.
## 2026-12-20: CUDA memory pools (cudaMallocAsync allocator)

ComfyUI with its default settings and `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync`
failed on the simplest GPU nodes (`LoadImage`, `EmptyImage` -> `torch.full`) with
`CUDA error: operation not supported`; the workaround was `--disable-cuda-malloc`.

Root cause: PyTorch's `CUDAMallocAsyncAllocator::lazy_init_device()` calls
`cudaDeviceGetDefaultMemPool` and `cudaMemPoolSetAttribute` before the first
allocation, and ZLUDA exported neither `cuDeviceGetDefaultMemPool` nor any
`cuMemPool*` entry point; the generated stubs returned `CUDA_ERROR_NOT_SUPPORTED`.
`cuMemAllocAsync`/`cuMemFreeAsync` were already mapped to `hipMallocAsync`/`hipFreeAsync`.

Fix (driver entry points, all forwarding to the matching HIP calls):

| CUDA | HIP |
| --- | --- |
| `cuDeviceGetDefaultMemPool` | `hipDeviceGetDefaultMemPool` |
| `cuDeviceGetMemPool` | `hipDeviceGetMemPool` |
| `cuMemPoolSetAttribute` | `hipMemPoolSetAttribute` |
| `cuMemPoolGetAttribute` | `hipMemPoolGetAttribute` |
| `cuMemPoolTrimTo` | `hipMemPoolTrimTo` |

`CUmemPool_attribute` and `hipMemPoolAttr` share the same numeric values (1-8:
reuse flags, release threshold, reserved/used current/high), so the enum is passed
through unchanged (`from_cuda_transmute!` mappings in `zluda_common/src/lib.rs`,
wrappers in `zluda/src/impl/device.rs` and `memory.rs`, entries in `zluda/src/lib.rs`).

Verified on 2026-12-20 with `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync` and
`ZLUDA_DEBUG_UNIMPLEMENTED=1` (no unimplemented calls reported): `torch.full`/`add`,
1024^2 fp16 matmul, `empty_cache()` (`reserved` 27.4 -> 10.6 MB, i.e. trim works),
`reset_peak_memory_stats()`, conv/softmax/layernorm, 5 AdamW steps (loss `nan` equally
with the native allocator - the script uses fp16 with lr=1e-2), 20 x 4 MiB
allocate/fill/free churn - all pass. The check is `bench/mempool_async_alloc_check.py`
(run under `run-zluda.cmd` with `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync`;
run once per model compile batch when the GPU is otherwise idle).

Not implemented yet: `cuMemPoolCreate`/`cuMemPoolDestroy`, `cuMemPoolSetAccess`/
`GetAccess`, `cuMemAllocFromPoolAsync`.

## 2026-12-21: zluda_ops flash attention for sequences that are multiples of 64

SDXL 1024x1344 sampling (latent 128x168, WAI-NSFW-Illustrious-17, 20 steps) spent
~3.0 s of the 6.5 s UNet forward in math SDPA: the 60 self-attention calls with
`q = k = (1, 20, 1344, 64)` took ~50 ms each. 1344 = 21 * 64 is not a multiple
of 128, so both `zluda_ops.auto._sdpa` and `zluda_ops.flash_attention._unsupported`
rejected the Triton path (`q.shape[2] % 128 == 0`), a restriction imposed by the
backward kernels (`BLOCK_N1 = 128`). The forward kernel uses `BLOCK_M = BLOCK_N = 64`
with block pointers, so an exact multiple of 64 needs no boundary mask.

Change: the gate now accepts `q.shape[2] % 64 == 0`; `% 128 == 0` is still required
when gradients are needed (`torch.is_grad_enabled()` and any of q/k/v `requires_grad`).
Cross-attention (`k` seq 77) still falls back to math; the FA wrapper still rejects
non-fp16, head_dim != 64, non-cuda.

Verified: micro test (1, 20, 1344, 64) max abs diff vs math 1.22e-4; SDXL UNet
batch-1 output FA vs math max 0.00391, mean 0.000158, rel_max 0.00072 (fp16 noise);
isolated UNet forward 6.55 -> 2.55 s (2.57x), self-attention SDPA 3008 -> 334 ms.
Full warm ComfyUI generation (WAI-NSFW-Illustrious-17 + realcum LoRA, 1024x1344,
20 steps, euler_ancestral, cfg 6.0): wall 336.95 -> 289.85 s, steady sampler step
13.28-13.31 -> 7.70-7.75 s/it. Adding `--fast fp16_accumulation`: 255.04 s wall,
7.06-7.16 s/it (1.32x wall / 1.87x per-step vs baseline). `ZLUDA_CONV_AUTO=1` and
`--fast fp16_accumulation` alone gave no net gain.

Not covered: cross-attention (KV length 77), sequences that are not multiples of
64, backward for seq % 128 != 0. PyTorch Inductor (`TorchCompileModel` node) in
ComfyUI 0.45 + torch 2.7.1 fails here: option `guard_filter_fn` is rejected, after
that patch the compiled graph fails in `triton ... load_binary` (`Triton Error
[CUDA]: error`); `--compile-backend cudagraphs` fails with `cudaMallocAsync does
not yet support checkPoolLiveAllocations`.
