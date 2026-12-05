# win_corr1.ps1 -- window: GEMM cost + perplexity drift + accept suite.  None of these are
# timing measurements of our own kernel (the GEMM bench and PPL are deterministic given the
# model, the accept suite is a pass/fail), so a CPU-quiet window is not required; the GEMM
# microbench is a VRAM-bound loop with no host work in the timed region.
$ErrorActionPreference = "Continue"
$env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\llama.cpp\build-dequant\bin;" + $env:PATH
Set-Location D:\Ai_Progs\Zluda\bench\dequant_fast
$PPL = "D:\Ai_Progs\llama.cpp\build-dequant\bin\llama-perplexity.exe"
$M   = "F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf"

"######## C1: rocBLAS fp16 GEMM cost of one gemma-2b prefill on the dequant route ########"
.\bench_gemm.exe 512 10 | Out-String

"######## C2: perplexity, upstream dequant kernel (hipBLAS route forced) ########"
$env:GGML_CUDA_MMQ_TYPE_OVERRIDE = "q4_k=cublas"
$env:GGML_CUDA_DEQUANT_FAST = "0"
& $PPL -m $M -f ppl_corpus.txt -ngl 99 -fa 0 -b 512 -c 512 --chunks 24 2>&1 |
    Select-String -Pattern "Final estimate|\[\d+\]" | Select-Object -Last 3 | ForEach-Object { $_.Line }

"######## C3: perplexity, fast dequant kernel ########"
$env:GGML_CUDA_DEQUANT_FAST = "1"
& $PPL -m $M -f ppl_corpus.txt -ngl 99 -fa 0 -b 512 -c 512 --chunks 24 2>&1 |
    Select-String -Pattern "Final estimate|\[\d+\]" | Select-Object -Last 3 | ForEach-Object { $_.Line }

"######## C4: perplexity, DEFAULT dispatch (no override), upstream vs fast ########"
$env:GGML_CUDA_MMQ_TYPE_OVERRIDE = ""
$env:GGML_CUDA_DEQUANT_FAST = "0"
& $PPL -m $M -f ppl_corpus.txt -ngl 99 -fa 0 -b 512 -c 512 --chunks 12 2>&1 |
    Select-String -Pattern "Final estimate" | ForEach-Object { $_.Line }

"######## C5: run_accept.py ########"
py -3.11 D:\Ai_Progs\Zluda\bench\q4kt_accept\run_accept.py 2>&1 | Select-Object -Last 10 | ForEach-Object { $_ }
