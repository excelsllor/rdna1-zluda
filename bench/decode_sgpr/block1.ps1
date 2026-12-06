# decode_sgpr block 1: sanity baseline + the two GEMV schedules against the shipped one.
# Lock: one 12-minute lease, released in finally.  All numbers paired inside a window.
param([int]$WaitMin = 12)
. "$PSScriptRoot\lock.ps1"
Set-BenchPath 'D:\Ai_Progs\llama.cpp\build-decode2'
$bench  = 'D:\Ai_Progs\llama.cpp\build-decode2\bin\llama-bench.exe'
$cand   = 'F:\models_llm\gemma-side-cand.gguf'
$gemma  = 'F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf'
$gate   = 'D:\Ai_Progs\Zluda\bench\quiet_gate.py'
$common = '--rounds 2 --pairs 3 --gpu-max 85 --cpu-max 95 --wait-timeout 600'

if (-not (Take-Lock -TTL 12 -WaitMin $WaitMin)) { exit 3 }
try {
    Write-Host "=== [1] sanity: gemma-side-cand Q4_K_T GEMV, shipped schedule (PF=0 YST=0) ==="
    & $bench -m $cand -ngl 99 -fa 0 -p 512 -n 128 -r 2

    Write-Host "=== [2] A/B  base PF=0,YST=0  vs  cand PF=0,YST=1 (10 waves) ==="
    py -3.11 $gate $common --base-env "GGML_Q4KT_PF=0;GGML_Q4KT_YST=0" `
        --cand-env "GGML_Q4KT_PF=0;GGML_Q4KT_YST=1" `
        -- $bench -m $cand -ngl 99 -fa 0 -p 512 -n 128 -r 1 2>&1 | Select-Object -Last 6

    Write-Host "=== [3] A/B  base PF=0,YST=0  vs  cand PF=1,YST=0 (11 waves, 2 k-blocks in flight) ==="
    py -3.11 $gate $common --base-env "GGML_Q4KT_PF=0;GGML_Q4KT_YST=0" `
        --cand-env "GGML_Q4KT_PF=1;GGML_Q4KT_YST=0" `
        -- $bench -m $cand -ngl 99 -fa 0 -p 512 -n 128 -r 1 2>&1 | Select-Object -Last 6

    Write-Host "=== [4] A/B  base PF=0,YST=0  vs  cand PF=1,YST=1 (10 waves, 2 in flight, lean y) ==="
    py -3.11 $gate $common --base-env "GGML_Q4KT_PF=0;GGML_Q4KT_YST=0" `
        --cand-env "GGML_Q4KT_PF=1;GGML_Q4KT_YST=1" `
        -- $bench -m $cand -ngl 99 -fa 0 -p 512 -n 128 -r 1 2>&1 | Select-Object -Last 6

    Write-Host "=== [5] the default path is untouched: gemma-2b Q4_K (MMVQ) ==="
    & $bench -m $gemma -ngl 99 -fa 0 -p 512 -n 128 -r 2
}
finally { Release-Lock }
