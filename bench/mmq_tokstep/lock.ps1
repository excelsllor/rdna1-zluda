# lock.ps1 -- acquire / release the shared GPU lock (.rocmlibs/gpu.lock).
#   powershell -File lock.ps1 -Action acquire [-Ttl 12] [-WaitSec 900]
#   powershell -File lock.ps1 -Action release
# Rules: .rocmlibs/GPU_PROTOCOL.md -- one holder, hold <= 12 min, release as soon
# as the measurement block ends, never delete a fresh lock you did not create,
# a lock past its own TTL is stale and may be taken (note it in the report).
param(
    [Parameter(Mandatory=$true)][ValidateSet('acquire','release','status')][string]$Action,
    [int]$Ttl = 12,
    [int]$WaitSec = 900,
    [string]$Me = 'mmq-tokstep'
)
$ErrorActionPreference = 'Stop'
$path = 'D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock'

if ($Action -eq 'status') {
    if (Test-Path $path) { Write-Host "lock: $(Get-Content $path -Raw)" } else { Write-Host 'lock: free' }
    exit 0
}

if ($Action -eq 'release') {
    if (-not (Test-Path $path)) { Write-Host 'lock: already free'; exit 0 }
    $f = (Get-Content $path -Raw).Trim() -split '\s+'
    if ($f.Count -ge 1 -and $f[0] -ne $Me) {
        Write-Host "lock: held by '$($f[0])', not releasing (not mine)"
        exit 1
    }
    Remove-Item $path -Force
    Write-Host 'lock: released'
    exit 0
}

$deadline = (Get-Date).AddSeconds($WaitSec)
while ($true) {
    if (-not (Test-Path $path)) {
        "$Me $((Get-Date).ToString('HH:mm:ss')) $Ttl" | Set-Content -Path $path -Encoding ASCII
        Write-Host "lock: acquired by $Me at $((Get-Date).ToString('HH:mm:ss')), ttl ${Ttl}m"
        exit 0
    }
    $line = (Get-Content $path -Raw).Trim()
    $f = $line -split '\s+'
    $cur = $f[0]
    $hms = $f[1]
    $curTtl = if ($f.Count -ge 3) { [int]$f[2] } else { 12 }
    if ($cur -eq $Me) {
        Write-Host "lock: already mine ($line)"
        exit 0
    }
    $age = ((Get-Date) - [datetime]::ParseExact($hms, 'HH:mm:ss', $null)).TotalMinutes
    if ($age -gt $curTtl) {
        Write-Host "lock: STALE ($line, age $([math]::Round($age,1))m > ttl ${curTtl}m) -> taking it"
        "$Me $((Get-Date).ToString('HH:mm:ss')) $Ttl" | Set-Content -Path $path -Encoding ASCII
        exit 0
    }
    if ((Get-Date) -gt $deadline) {
        Write-Host "lock: still held by $cur ($line), giving up after ${WaitSec}s"
        exit 2
    }
    Write-Host "lock: held by $cur ($line), waiting 60 s"
    Start-Sleep -Seconds 60
}
