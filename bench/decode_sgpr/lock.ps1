# GPU lock helpers for owner "decode-sgpr" -- protocol: D:\Ai_Progs\Zluda\.rocmlibs\GPU_PROTOCOL.md
$script:LockOwner = 'decode-sgpr'
$script:LockPath  = 'D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock'

function Take-Lock {
    param([int]$TTL = 12, [int]$WaitMin = 12)
    $deadline = (Get-Date).AddMinutes($WaitMin)
    while ($true) {
        $line = $null
        if (Test-Path $script:LockPath) { $line = (Get-Content $script:LockPath -ErrorAction SilentlyContinue | Select-Object -First 1) }
        $free = -not $line
        if ($line) {
            $p = $line -split '\s+'
            if ($p.Count -lt 3) { $free = $true }
            elseif ($p[0] -eq $script:LockOwner) { $free = $true }
            else {
                try {
                    $t = [datetime]::ParseExact($p[1], 'HH:mm:ss', $null)
                    $t = (Get-Date).Date.Add($t.TimeOfDay)
                    if (((Get-Date) - $t).TotalMinutes -ge [int]$p[2]) { $free = $true; Write-Host "[lock] stale ($line) -> overwriting" }
                } catch { $free = $true }
            }
        }
        if ($free) {
            "$($script:LockOwner) $(Get-Date -Format 'HH:mm:ss') $TTL" | Set-Content -Path $script:LockPath -Encoding ascii
            $now = (Get-Content $script:LockPath | Select-Object -First 1)
            if ($now -match "^$($script:LockOwner) ") { Write-Host "[lock] taken: $now"; return $true }
        }
        if ((Get-Date) -gt $deadline) { Write-Host "[lock] gave up, held by: $line"; return $false }
        Write-Host "[lock] busy ($line), retry in 60 s"
        Start-Sleep -Seconds 60
    }
}

function Release-Lock {
    if (Test-Path $script:LockPath) {
        $line = (Get-Content $script:LockPath | Select-Object -First 1)
        if ($line -match "^$($script:LockOwner) ") {
            Remove-Item $script:LockPath -Force
            Write-Host "[lock] released $(Get-Date -Format 'HH:mm:ss')"
        } else {
            Write-Host "[lock] not mine, leaving: $line"
        }
    }
}

function Set-BenchPath {
    param([string]$Build = 'D:\Ai_Progs\llama.cpp\build-decode2')
    $env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;$Build\bin;" + $env:PATH
    $env:ROCBLAS_TENSILE_LIBPATH = 'F:\rocm\tensile-tuned'
}
