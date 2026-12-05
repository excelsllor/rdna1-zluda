# lock.ps1 -- GPU lock per D:\Ai_Progs\Zluda\.rocmlibs\GPU_PROTOCOL.md
#   & .\lock.ps1 acquire [-Ttl 12] [-WaitSec 900]
#   & .\lock.ps1 release
#   & .\lock.ps1 status
param(
    [Parameter(Mandatory=$true)][ValidateSet('acquire','release','status')][string]$Action,
    [int]$Ttl = 12,
    [int]$WaitSec = 900
)
$ErrorActionPreference = 'Stop'
$LockFile = 'D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock'
$Owner    = 'mmq-rdna1-cfg'

function Read-Lock {
    if (-not (Test-Path $LockFile)) { return $null }
    $line = (Get-Content $LockFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    if (-not $line) { return $null }
    $parts = $line.Trim() -split '\s+'
    if ($parts.Count -lt 3) { return [pscustomobject]@{ Raw = $line; Owner = $parts[0]; Age = 9999.0 } }
    $age = ((Get-Date) - [datetime]::ParseExact($parts[1], 'HH:mm:ss', $null)).TotalMinutes
    if ($age -lt 0) { $age += 1440 }   # just after midnight
    return [pscustomobject]@{ Raw = $line; Owner = $parts[0]; Age = $age; Ttl = [double]$parts[2] }
}

switch ($Action) {
    'status' {
        $l = Read-Lock
        if ($null -eq $l) { 'free' } else { "$($l.Raw)  (age $([math]::Round($l.Age,1)) min, ttl $($l.Ttl))" }
        exit 0
    }
    'release' {
        $l = Read-Lock
        if ($null -eq $l) { 'already free'; exit 0 }
        if ($l.Owner -ne $Owner -and $l.Age -lt $l.Ttl) {
            throw "refusing to delete a fresh lock owned by '$($l.Owner)': $($l.Raw)"
        }
        Remove-Item $LockFile -Force
        "released ($($l.Raw))"
        exit 0
    }
    'acquire' {
        $deadline = (Get-Date).AddSeconds($WaitSec)
        while ($true) {
            $l = Read-Lock
            if ($null -eq $l) {
                $stamp = (Get-Date).ToString('HH:mm:ss')
                Set-Content -Path $LockFile -Value "$Owner $stamp $Ttl" -Encoding ASCII
                "acquired $Owner $stamp $Ttl"
                exit 0
            }
            if ($l.Owner -eq $Owner) { "already mine: $($l.Raw)"; exit 0 }
            $stale = ($l.Age -ge $l.Ttl)
            if ($stale) {
                $stamp = (Get-Date).ToString('HH:mm:ss')
                Set-Content -Path $LockFile -Value "$Owner $stamp $Ttl" -Encoding ASCII
                "acquired (overwrote stale '$($l.Raw)') $Owner $stamp $Ttl"
                exit 0
            }
            if ((Get-Date) -gt $deadline) { "lock busy: $($l.Raw)"; exit 3 }
            "lock busy: $($l.Raw) -- waiting 60 s"
            Start-Sleep -Seconds 60
        }
    }
}
