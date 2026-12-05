# Grab the lock: per-op GPU timing of the Q4_K_T decode path (GGML_Q4KT_DEBUG=2).
param([int]$MaxWaitMin = 10)
. "$PSScriptRoot\lock.ps1"
function Wait-Take([int]$minutes) {
    $deadline = (Get-Date).AddMinutes($minutes)
    while ((Get-Date) -lt $deadline) {
        $line = Get-Content $script:LockPath -ErrorAction SilentlyContinue | Select-Object -First 1
        $free = (-not $line) -or ($line -match '^decode-bw ')
        if (-not $free) {
            $p = $line -split '\s+'
            try { $t = [datetime]::ParseExact($p[1], 'HH:mm:ss', $null); $t = (Get-Date).Date.Add($t.TimeOfDay); $free = (((Get-Date) - $t).TotalMinutes -ge [int]$p[2]) } catch { $free = $true }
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
if (-not (Wait-Take $MaxWaitMin)) { Write-Host "[lock] gave up"; exit 3 }
try {
    Write-Host "=== baseline gemma-side-cand (Q4_K_T) ==="
    & 'D:\Ai_Progs\llama.cpp\build-decode\bin\llama-bench.exe' -m F:\models_llm\gemma-side-cand.gguf -ngl 99 -fa 0 -p 512 -n 128 -r 2
    Write-Host "=== per-op: 4-token decode with GGML_Q4KT_DEBUG=2 ==="
    $env:GGML_Q4KT_DEBUG = '2'
    & 'D:\Ai_Progs\llama.cpp\build-decode\bin\llama-cli.exe' -m F:\models_llm\gemma-side-cand.gguf -ngl 99 -fa 0 -no-cnv -p "Hello" -n 4 -t 4 2>&1 | Select-String -Pattern "q4kt MMV" | Select-Object -Last 28
    $env:GGML_Q4KT_DEBUG = $null
} finally { Release-Lock }
