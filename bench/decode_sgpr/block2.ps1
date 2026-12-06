# decode_sgpr block 2: the three GEMV schedules, paired against the shipped one.
# One 12-minute lease; every quiet_gate window writes its own log via cmd /c so
# stderr progress is not swallowed by PowerShell's pipeline.
param([int]$WaitMin = 12)
. "$PSScriptRoot\lock.ps1"
Set-BenchPath 'D:\Ai_Progs\llama.cpp\build-decode2'
$bench  = 'D:\Ai_Progs\llama.cpp\build-decode2\bin\llama-bench.exe'
$cand   = 'F:\models_llm\gemma-side-cand.gguf'
$gate   = 'py -3.11 D:\Ai_Progs\Zluda\bench\quiet_gate.py --rounds 2 --pairs 3 --gpu-max 85 --cpu-max 95 --wait-timeout 600'
$file   = 'D:\Ai_Progs\Zluda\bench\decode_sgpr'

if (-not (Take-Lock -TTL 12 -WaitMin $WaitMin)) { exit 3 }
try {
    Write-Host "=== [1] A/B  base PF=0,YST=0  vs  cand PF=0,YST=1 (10 waves) ==="
    cmd /c "$gate --base-env `"GGML_Q4KT_PF=0;GGML_Q4KT_YST=0`" --cand-env `"GGML_Q4KT_PF=0;GGML_Q4KT_YST=1`" -- $bench -m $cand -ngl 99 -fa 0 -p 512 -n 128 -r 1 > $file\ab_yst.log 2>&1"
    Get-Content "$file\ab_yst.log" | Select-String -Pattern "ratio|median|dropped|foreign|run " | Select-Object -Last 8

    Write-Host "=== [2] A/B  base PF=0,YST=0  vs  cand PF=1,YST=0 (11 waves, 2 k-blocks in flight) ==="
    cmd /c "$gate --base-env `"GGML_Q4KT_PF=0;GGML_Q4KT_YST=0`" --cand-env `"GGML_Q4KT_PF=1;GGML_Q4KT_YST=0`" -- $bench -m $cand -ngl 99 -fa 0 -p 512 -n 128 -r 1 > $file\ab_pf.log 2>&1"
    Get-Content "$file\ab_pf.log" | Select-String -Pattern "ratio|median|dropped|foreign|run " | Select-Object -Last 8

    Write-Host "=== [3] A/B  base PF=0,YST=0  vs  cand PF=1,YST=1 ==="
    cmd /c "$gate --base-env `"GGML_Q4KT_PF=0;GGML_Q4KT_YST=0`" --cand-env `"GGML_Q4KT_PF=1;GGML_Q4KT_YST=1`" -- $bench -m $cand -ngl 99 -fa 0 -p 512 -n 128 -r 1 > $file\ab_pfyst.log 2>&1"
    Get-Content "$file\ab_pfyst.log" | Select-String -Pattern "ratio|median|dropped|foreign|run " | Select-Object -Last 8
}
finally { Release-Lock }
