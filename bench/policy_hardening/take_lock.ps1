# Take the GPU lock without ever clobbering a fresh foreign lease.
# Rules from D:\Ai_Progs\Zluda\.rocmlibs\GPU_PROTOCOL.md: if the file is absent, write our line;
# if it is ours, keep it; if it is foreign and its timestamp is older than its own TTL it is stale
# (overwrite + note it), otherwise wait and look again.
param(
    [string]$Owner = "policy-hardening",
    [int]$TtlMin = 12,
    [int]$TimeoutSec = 1800
)

$path = "D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock"

function Read-Lock {
    if (-not (Test-Path $path)) { return $null }
    $line = (Get-Content $path -ErrorAction SilentlyContinue | Select-Object -First 1)
    if (-not $line) { return $null }
    $parts = $line.Trim() -split '\s+'
    if ($parts.Count -lt 3) { return [pscustomobject]@{ raw = $line; owner = $parts[0]; age_s = 99999.0; ttl = 12 } }
    $stamp = [datetime]::ParseExact($parts[1], 'HH:mm:ss', $null)
    $age = ((Get-Date) - $stamp).TotalSeconds
    if ($age -lt 0) { $age += 86400 }   # just after midnight
    return [pscustomobject]@{ raw = $line.Trim(); owner = $parts[0]; age_s = $age; ttl = [int]$parts[2] }
}

$sw = [Diagnostics.Stopwatch]::StartNew()
while ($true) {
    $cur = Read-Lock
    if ($null -eq $cur) {
        $stamp = Get-Date -Format 'HH:mm:ss'
        "$Owner $stamp $TtlMin" | Set-Content $path
        $check = Read-Lock
        if ($check -and $check.owner -eq $Owner) {
            "ACQUIRED (was free) owner=$Owner stamp=$stamp ttl=$TtlMin min"
            exit 0
        }
        "RACE: someone wrote between read and write, retrying"
    } elseif ($cur.owner -eq $Owner) {
        "KEPT (already ours) raw=[$($cur.raw)] age=$([math]::Round($cur.age_s,0))s"
        exit 0
    } elseif ($cur.age_s -gt ($cur.ttl * 60)) {
        "STALE foreign lease age=$([math]::Round($cur.age_s,0))s ttl=$($cur.ttl)min raw=[$($cur.raw)] -> overwriting"
        $stamp = Get-Date -Format 'HH:mm:ss'
        "$Owner $stamp $TtlMin" | Set-Content $path
        "ACQUIRED (stale overwrite) owner=$Owner stamp=$stamp"
        exit 0
    } else {
        "WAITING foreign lease raw=[$($cur.raw)] age=$([math]::Round($cur.age_s,0))s"
    }
    if ($sw.Elapsed.TotalSeconds -gt $TimeoutSec) { "GAVE UP after $([math]::Round($sw.Elapsed.TotalSeconds,0))s"; exit 3 }
    Start-Sleep -Seconds 10
}
