# Grab the lock the moment it goes stale, run the microbenchmark + baselines, release.
param([int]$MaxWaitMin = 10)
. "$PSScriptRoot\lock.ps1"
$deadline = (Get-Date).AddMinutes($MaxWaitMin)
while ((Get-Date) -lt $deadline) {
    $line = Get-Content $script:LockPath -ErrorAction SilentlyContinue | Select-Object -First 1
    $mine = (-not $line) -or ($line -match '^decode-bw ')
    if (-not $mine) {
        $p = $line -split '\s+'
        try {
            $t = [datetime]::ParseExact($p[1], 'HH:mm:ss', $null)
            $t = (Get-Date).Date.Add($t.TimeOfDay)
            $mine = (((Get-Date) - $t).TotalMinutes -ge [int]$p[2])
        } catch { $mine = $true }
    }
    if ($mine) {
        "decode-bw $(Get-Date -Format 'HH:mm:ss') 12" | Set-Content -Path $script:LockPath -Encoding ascii
        Write-Host "[lock] taken at $(Get-Date -Format 'HH:mm:ss')"
        break
    }
    Start-Sleep -Seconds 20
}
if (-not ((Get-Content $script:LockPath | Select-Object -First 1) -match '^decode-bw ')) {
    Write-Host "[lock] could not get it in $MaxWaitMin min"; exit 3
}
try {
    Set-BenchPath 'D:\Ai_Progs\llama.cpp\build-decode'
    Write-Host "=== check the binary talks to gfx1010 ==="
    & 'D:\Ai_Progs\llama.cpp\build-decode\bin\llama-bench.exe' -m F:\models_llm\gemma-side-cand.gguf -ngl 99 -fa 0 -p 0 -n 16 -r 1
    Write-Host "=== micro.exe ==="
    & "D:\Ai_Progs\Zluda\bench\decode_bw\micro.exe" 0 30
} finally {
    Release-Lock
}
