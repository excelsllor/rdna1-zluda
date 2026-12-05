# Grab the lock the moment it goes stale, run the microbenchmark, release.
param([int]$MaxWaitMin = 8)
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
        if ($now -match '^decode-bw ') { Write-Host "[lock] taken at $(Get-Date -Format 'HH:mm:ss') (prev: $line)"; $got = $true; break }
    }
    Start-Sleep -Seconds 3
}
if (-not $got) { Write-Host "[lock] could not get it in $MaxWaitMin min"; exit 3 }
try {
    Set-BenchPath 'D:\Ai_Progs\llama.cpp\build-decode'
    & "D:\Ai_Progs\Zluda\bench\decode_bw\micro.exe" 0 30
} finally {
    Release-Lock
}
