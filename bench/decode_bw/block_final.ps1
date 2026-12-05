# Grab the lock and run: gemma-2b baseline + GEMV-vs-MMV(T=1) A/B on gemma-side-cand.
param([int]$MaxWaitMin = 12)
. "$PSScriptRoot\lock.ps1"
function Wait-Take([int]$minutes) {
    $deadline = (Get-Date).AddMinutes($minutes)
    while ((Get-Date) -lt $deadline) {
        $line = Get-Content $script:LockPath -ErrorAction SilentlyContinue | Select-Object -First 1
        $free = (-not $line) -or ($line -match '^decode-bw ')
        if (-not $free) {
            $p = $line -split '\s+'
            try {
                $t = [datetime]::ParseExact($p[1], 'HH:mm:ss', $null); $t = (Get-Date).Date.Add($t.TimeOfDay)
                $free = (((Get-Date) - $t).TotalMinutes -ge [int]$p[2])
            } catch { $free = $true }
        }
        if ($free) {
            "decode-bw $(Get-Date -Format 'HH:mm:ss') 12" | Set-Content -Path $script:LockPath -Encoding ascii
            if ((Get-Content $script:LockPath | Select-Object -First 1) -match '^decode-bw ') { Write-Host "[lock] taken $(Get-Date -Format 'HH:mm:ss')"; return $true }
        }
        Start-Sleep -Seconds 3
    }
    return $false
}
Set-BenchPath 'D:\Ai_Progs\llama.cpp\build-decode'
$bench = 'D:\Ai_Progs\llama.cpp\build-decode\bin\llama-bench.exe'
if (-not (Wait-Take $MaxWaitMin)) { Write-Host "[lock] gave up"; exit 3 }
try {
    Write-Host "=== absolute baseline: gemma-2b Q4_K (MMVQ path) ==="
    & $bench -m F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf -ngl 99 -fa 0 -p 512 -n 128 -r 2
    Write-Host "=== A/B: Q4_K_T GEMV (default) vs MMV T=1 (GGML_Q4KT_GEMV=0 + GGML_Q4KT_T1=1) ==="
    py -3.11 D:\Ai_Progs\Zluda\bench\quiet_gate.py --rounds 2 --pairs 2 `
        --gpu-max 85 --cpu-max 95 --wait-timeout 420 `
        --cand-env "GGML_Q4KT_GEMV=0;GGML_Q4KT_T1=1" `
        -- $bench -m F:\models_llm\gemma-side-cand.gguf -ngl 99 -fa 0 -p 512 -n 128 -r 2 2>&1 | Select-Object -Last 8
    Write-Host "=== A/B: MMV T=2 vs MMV T=1 (both GGML_Q4KT_GEMV=0) ==="
    py -3.11 D:\Ai_Progs\Zluda\bench\quiet_gate.py --rounds 2 --pairs 2 `
        --gpu-max 85 --cpu-max 95 --wait-timeout 420 `
        --base-env "GGML_Q4KT_GEMV=0" --cand-env "GGML_Q4KT_GEMV=0;GGML_Q4KT_T1=1" `
        -- $bench -m F:\models_llm\gemma-side-cand.gguf -ngl 99 -fa 0 -p 512 -n 128 -r 2 2>&1 | Select-Object -Last 8
} finally { Release-Lock }
