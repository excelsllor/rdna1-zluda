# lock.ps1 -- acquire / release / show the shared GPU lock (.rocmlibs/gpu.lock).
# Usage: lock.ps1 acquire [tag] [leaseMinutes] [waitMinutes]
#        lock.ps1 release [tag]
#        lock.ps1 status
param(
    [string]$Action = 'status',
    [string]$Tag = 'zluda-fix',
    [int]$Lease = 12,
    [int]$Wait = 30
)
$ErrorActionPreference = 'Continue'
$path = 'D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock'

function State { if (-not (Test-Path $path)) { return 'FREE' } return ((Get-Content $path -TotalCount 1) -replace '\s+$', '') }
function IsStale($line) {
    $p = $line -split '\s+'
    if ($p.Count -lt 3) { return $true }
    try { $t = [datetime]::ParseExact($p[1], 'HH:mm:ss', $null) } catch { return $true }
    $ttl = 0; if (-not [int]::TryParse($p[2], [ref]$ttl)) { $ttl = 12 }
    $age = ((Get-Date) - $t).TotalMinutes
    if ($age -lt -1) { $age += 1440 }
    return ($age -gt $ttl)
}

switch ($Action) {
    'status' { "gpu.lock: $(State)"; exit 0 }
    'release' {
        $s = State
        if ($s -like "$Tag *") {
            $line = "$Tag $((Get-Date).ToString('HH:mm:ss')) $Lease"
            if ($s -eq (State)) { Remove-Item $path -Force; "LOCK RELEASED ($Tag)"; exit 0 }
        }
        "NOT RELEASED (lock is: $s)"; exit 1
    }
    'acquire' {
        $deadline = (Get-Date).AddMinutes($Wait)
        while ((Get-Date) -lt $deadline) {
            $s = State
            if ($s -eq 'FREE') {
                $mine = "$Tag $((Get-Date).ToString('HH:mm:ss')) $Lease"
                [System.IO.File]::WriteAllText($path, $mine)
                "LOCK ACQUIRED: $mine"
                exit 0
            }
            if (IsStale $s) {
                $mine = "$Tag $((Get-Date).ToString('HH:mm:ss')) $Lease"
                [System.IO.File]::WriteAllText($path, $mine)
                "LOCK STALE-CLAIMED (was: $s) -> $mine"
                exit 0
            }
            Write-Host ("[{0}] lock busy ({1}) -- wait 60 s" -f (Get-Date -Format 'HH:mm:ss'), $s)
            Start-Sleep -Seconds 60
        }
        'ABORT: could not acquire the GPU lock'
        exit 9
    }
    default { 'usage: lock.ps1 acquire|release|status [tag]'; exit 2 }
}
