# win_ppl.ps1 -- window D: perplexity drift check for the fast dequant kernel.
# Both sides are forced onto the hipBLAS route (q4_k=cublas) so the kernel is actually used;
# the only difference between the two runs is GGML_CUDA_DEQUANT_FAST.
$ErrorActionPreference = "Continue"
$env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\llama.cpp\build-dequant\bin;" + $env:PATH
Set-Location D:\Ai_Progs\Zluda\bench\dequant_fast
$PPL = "D:\Ai_Progs\llama.cpp\build-dequant\bin\llama-perplexity.exe"
$M   = "F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf"

$env:GGML_CUDA_MMQ_TYPE_OVERRIDE = "q4_k=cublas"

$env:GGML_CUDA_DEQUANT_FAST = "0"
"==== PPL, upstream dequant kernel ===="
& $PPL -m $M -f ppl_corpus.txt -ngl 99 -fa 0 -b 512 -c 512 --chunks 24 2>&1 |
    Select-String -Pattern "Final estimate|perplexity|\[1\]" | ForEach-Object { $_.Line }

$env:GGML_CUDA_DEQUANT_FAST = "1"
"==== PPL, fast dequant kernel ===="
& $PPL -m $M -f ppl_corpus.txt -ngl 99 -fa 0 -b 512 -c 512 --chunks 24 2>&1 |
    Select-String -Pattern "Final estimate|perplexity|\[1\]" | ForEach-Object { $_.Line }
