# Background worker: wait for the GPU lock, run the paired T=1 A/B, then the gates.
param([int]$MaxWaitMin = 25)
. "$PSScriptRoot\lock.ps1"

function Wait-Take([int]$minutes) {
    $deadline = (Get-Date).AddMinutes($minutes)
    while ((Get-Date) -lt $deadline) {
        $line = Get-Content $script:LockPath -ErrorAction SilentlyContinue | Select-Object -First 1
        $free = (-not $line) -or ($line -match '^decode-bw ')
        if (-not $free) {
            $p = $line -split '\s+'
            try {
                $t = [datetime]::ParseExact($p[1], 'HH:mm:ss', $null)
                $t = (Get-Date).Date.Add($t.TimeOfDay)
                $free = (((Get-Date) - $t).TotalMinutes -ge [int]$p[2])
            } catch { $free = $true }
        }
        if ($free) {
            "decode-bw $(Get-Date -Format 'HH:mm:ss') 12" | Set-Content -Path $script:LockPath -Encoding ascii
            if ((Get-Content $script:LockPath | Select-Object -First 1) -match '^decode-bw ') {
                Write-Host "[lock] taken $(Get-Date -Format 'HH:mm:ss')"; return $true
            }
        }
        Start-Sleep -Seconds 3
    }
    return $false
}

Set-BenchPath 'D:\Ai_Progs\llama.cpp\build-decode'
$bench = 'D:\Ai_Progs\llama.cpp\build-decode\bin\llama-bench.exe'

if (-not (Wait-Take $MaxWaitMin)) { Write-Host "[lock] gave up"; exit 3 }
try {
    Write-Host "=== T=1 A/B on gemma-side-cand ==="
    py -3.11 D:\Ai_Progs\Zluda\bench\quiet_gate.py --rounds 2 --pairs 2 `
        --gpu-max 85 --cpu-max 95 --wait-timeout 420 `
        --base-env "GGML_Q4KT_T1=0" --cand-env "GGML_Q4KT_T1=1" `
        -- $bench -m F:\models_llm\gemma-side-cand.gguf -ngl 99 -fa 0 -p 512 -n 128 -r 2 2>&1 | Select-Object -Last 26
} finally { Release-Lock }

Start-Sleep -Seconds 5
if (-not (Wait-Take 8)) { Write-Host "[lock] gave up for gates"; exit 3 }
try {
    $env:GGML_Q4KT_T1 = '1'
    Write-Host "=== test-backend-ops -o MUL_MAT ==="
    & 'D:\Ai_Progs\llama.cpp\build-decode\bin\test-backend-ops.exe' test -o MUL_MAT 2>&1 | Select-Object -Last 5
    Write-Host "=== run_accept.py ==="
    py -3.11 D:\Ai_Progs\Zluda\bench\q4kt_accept\run_accept.py 2>&1 | Select-Object -Last 6
} finally { Release-Lock }
