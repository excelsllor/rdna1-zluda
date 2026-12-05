# Grab the lock as soon as it frees and run the paired T=1 A/B (quiet_gate).
param([int]$MaxWaitMin = 6, [string]$Model = 'F:\models_llm\gemma-side-cand.gguf')
. "$PSScriptRoot\lock.ps1"
$deadline = (Get-Date).AddMinutes($MaxWaitMin)
$got = $false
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
        $now = Get-Content $script:LockPath | Select-Object -First 1
        if ($now -match '^decode-bw ') { Write-Host "[lock] taken at $(Get-Date -Format 'HH:mm:ss')"; $got = $true; break }
    }
    Start-Sleep -Seconds 3
}
if (-not $got) { Write-Host "[lock] could not get it"; exit 3 }
try {
    Set-BenchPath 'D:\Ai_Progs\llama.cpp\build-decode'
    $bench = 'D:\Ai_Progs\llama.cpp\build-decode\bin\llama-bench.exe'
    py -3.11 D:\Ai_Progs\Zluda\bench\quiet_gate.py --rounds 2 --pairs 2 `
        --gpu-max 85 --cpu-max 95 --wait-timeout 240 `
        --base-env "GGML_Q4KT_T1=0" --cand-env "GGML_Q4KT_T1=1" `
        -- $bench -m $Model -ngl 99 -fa 0 -p 512 -n 128 -r 2 2>&1 | Select-Object -Last 30
} finally {
    Release-Lock
}
