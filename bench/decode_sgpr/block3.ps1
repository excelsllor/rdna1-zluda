# decode_sgpr block 3: MMVQ rows_per_block 2 -> 4 on the Q4_K decode path.
# One 12-minute lease; each window logs to its own file via cmd /c.
param([int]$WaitMin = 12)
. "$PSScriptRoot\lock.ps1"
Set-BenchPath 'D:\Ai_Progs\llama.cpp\build-decode2'
$bench  = 'D:\Ai_Progs\llama.cpp\build-decode2\bin\llama-bench.exe'
$gemma  = 'F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf'
$gate   = 'py -3.11 D:\Ai_Progs\Zluda\bench\quiet_gate.py --rounds 2 --pairs 3 --gpu-max 85 --cpu-max 95 --wait-timeout 600'
$file   = 'D:\Ai_Progs\Zluda\bench\decode_sgpr'

if (-not (Take-Lock -TTL 12 -WaitMin $WaitMin)) { exit 3 }
try {
    Write-Host "=== [1] A/B  base rows=2 (shipped)  vs  cand rows=4, gemma-2b Q4_K_M ==="
    cmd /c "$gate --base-env `"GGML_MMVQ_ROWS=0`" --cand-env `"GGML_MMVQ_ROWS=4`" -- $bench -m $gemma -ngl 99 -fa 0 -p 512 -n 128 -r 1 > $file\ab_rows4.log 2>&1"
    Get-Content "$file\ab_rows4.log" | Select-String -Pattern "ratio|dropped" | Select-Object -Last 4

    Write-Host "=== [2] absolute: rows=2 and rows=4, r=2 ==="
    & $bench -m $gemma -ngl 99 -fa 0 -p 512 -n 128 -r 2 2>&1 | Select-String "pp512|tg128"
    $env:GGML_MMVQ_ROWS = '4'
    & $bench -m $gemma -ngl 99 -fa 0 -p 512 -n 128 -r 2 2>&1 | Select-String "pp512|tg128"
    Remove-Item Env:\GGML_MMVQ_ROWS
}
finally { Release-Lock }
