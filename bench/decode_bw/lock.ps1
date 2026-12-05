# GPU lock helpers — protocol: D:\Ai_Progs\Zluda\.rocmlibs\GPU_PROTOCOL.md
# dot-source this file:  . .\lock.ps1 ; Take-Lock "decode-bw" ; ... ; Release-Lock
$script:LockPath = 'D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock'

function Take-Lock([string]$owner = 'decode-bw', [int]$ttl = 12) {
    $deadline = (Get-Date).AddMinutes(10)
    while ($true) {
        if (-not (Test-Path $script:LockPath)) {
            "$owner $(Get-Date -Format 'HH:mm:ss') $ttl" | Set-Content -Path $script:LockPath -Encoding ascii
            Write-Host "[lock] taken by $owner at $(Get-Date -Format 'HH:mm:ss') ttl=$ttl"
            return $true
        }
        $line = (Get-Content $script:LockPath -ErrorAction SilentlyContinue | Select-Object -First 1)
        $parts = $line -split '\s+'
        $ok = $false
        if ($parts.Count -ge 3) {
            $t = [datetime]::ParseExact($parts[1], 'HH:mm:ss', $null)
            $t = (Get-Date).Date.Add($t.TimeOfDay)
            $age = ((Get-Date) - $t).TotalMinutes
            if ($age -lt [int]$parts[2]) { $ok = $true }
        }
        if ($ok) {
            if ((Get-Date) -gt $deadline) { Write-Host "[lock] giving up, held by: $line"; return $false }
            Write-Host "[lock] busy ($line), waiting 60 s"
            Start-Sleep -Seconds 60
        } else {
            Write-Host "[lock] stale ($line) -> overwriting"
            "$owner $(Get-Date -Format 'HH:mm:ss') $ttl" | Set-Content -Path $script:LockPath -Encoding ascii
            return $true
        }
    }
}

function Release-Lock() {
    if (Test-Path $script:LockPath) {
        $line = (Get-Content $script:LockPath | Select-Object -First 1)
        if ($line -match 'decode-bw') { Remove-Item $script:LockPath -Force; Write-Host "[lock] released" }
        else { Write-Host "[lock] not mine, leaving: $line" }
    }
}

function Set-BenchPath([string]$build = 'D:\Ai_Progs\llama.cpp\build-decode') {
    $env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;$build\bin;" + $env:PATH
    $env:ROCBLAS_TENSILE_LIBPATH = 'F:\rocm\tensile-tuned'
}
