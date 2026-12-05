# quiet_gpu.ps1 -- CPU-quiet gate + GPU lock + command, per GPU_PROTOCOL.md and the
# lead's rule (no clang/hipcc/ninja/cmake/ld.lld running, CPU < 20% for 4 probes in a row).
#
#   pwsh -File quiet_gpu.ps1 -Tag q4k_micro -Command ".\dequant_bench.exe bench q4k ..."
#
# On success the command's output goes to <Tag>.log in the current directory and the
# lock is released afterwards, even on failure.
param(
    [Parameter(Mandatory=$true)][string]$Tag,
    [string]$Command = "",
    [string]$ScriptFile = "",
    [int]$Probes = 4,
    [int]$IntervalMs = 5000,
    [double]$CpuMax = 20.0,
    [int]$TtlMin = 10,
    [int]$WaitMaxSec = 2400,
    [switch]$SkipCpuGate,
    [string]$Lock = "D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock",
    [string]$Owner = "dequant-fast"
)

$ErrorActionPreference = "Stop"

function Get-CpuLoad {
    try {
        $c = Get-Counter '\Processor(_Total)\% Processor Time' -SampleInterval 1 -MaxSamples 1 -ErrorAction Stop
        return [double]$c.CounterSamples[0].CookedValue
    } catch { return 100.0 }
}

$badNames = @('clang','hipcc','ninja','cmake','ld.lld','lld-link','clang++','hipcc.bat')
function Get-BusyProcs {
    $p = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue
    return @($p | Where-Object {
        $n = $_.Name.ToLower()
        ($badNames | Where-Object { $n -like "*$_*" }) -ne $null
    })
}

$t0 = Get-Date
$consec = 0
if ($SkipCpuGate) {
    Write-Output "GATE: CPU gate skipped (VRAM-only measurement, validated by the in-run store-bandwidth reference)"
    $consec = $Probes
}
while ($consec -lt $Probes) {
    if (((Get-Date) - $t0).TotalSeconds -gt $WaitMaxSec) { Write-Output "GATE: gave up (busy for $WaitMaxSec s)"; exit 3 }
    $busy = Get-BusyProcs
    $load = Get-CpuLoad
    if ($busy.Count -gt 0) {
        $consec = 0
        Write-Output ("GATE: {0} build procs ({1}) cpu={2:N0}% -- wait" -f $busy.Count, (($busy | Select-Object -First 3 | ForEach-Object { $_.Name }) -join ','), $load)
    } elseif ($load -gt $CpuMax) {
        $consec = 0
        Write-Output ("GATE: cpu={0:N0}% > {1}% -- wait" -f $load, $CpuMax)
    } else {
        $consec++
        Write-Output ("GATE: clean {0}/{1} cpu={2:N0}%" -f $consec, $Probes, $load)
    }
    if ($consec -lt $Probes) { Start-Sleep -Milliseconds $IntervalMs }
}

# take the lock: CreateNew is atomic on NTFS, so two of my own jobs (or two agents
# starting at the same instant) cannot both win.  A fresh foreign lock is never stolen.
$got = $false
for ($i = 0; $i -lt 180; $i++) {
    $mine = ("{0} {1} {2}" -f $Owner, (Get-Date).ToString('HH:mm:ss'), $TtlMin)
    try {
        $fs = [System.IO.File]::Open($Lock, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write)
        $b = [System.Text.Encoding]::ASCII.GetBytes($mine)
        $fs.Write($b, 0, $b.Length); $fs.Close()
        $got = $true; break
    } catch {
        # exists (or a racing create): inspect
    }
    if (Test-Path $Lock) {
        $line = (Get-Content $Lock -Raw).Trim()
        $parts = $line -split '\s+'
        $stale = $false
        if ($parts.Count -ge 3) {
            try {
                $tm = [datetime]::ParseExact($parts[1], 'HH:mm:ss', $null)
                $now = Get-Date
                $tm = $now.Date.Add($tm.TimeOfDay)
                if ($tm -gt $now) { $tm = $tm.AddDays(-1) }
                if (($now - $tm).TotalMinutes -gt [double]$parts[2]) { $stale = $true }
            } catch { $stale = $false }
        }
        if ($stale) {
            Write-Output "lock stale ($line) -- taking it"
            try { Remove-Item $Lock -ErrorAction Stop } catch { }
            continue
        }
        Write-Output "lock held by: $line -- wait"
    }
    Start-Sleep -Seconds 15
}
if (-not $got) { Write-Output "GATE: lock never freed, giving up without measuring"; exit 3 }
Write-Output "LOCK: $mine"
$code = 0
try {
    if ($ScriptFile -ne "") {
        Write-Output "SCRIPT: $ScriptFile"
        & $ScriptFile 2>&1 | ForEach-Object { $_.ToString() } | Tee-Object -FilePath "$Tag.log"
    } else {
        Write-Output "CMD: $Command"
        $out = Invoke-Expression $Command 2>&1 | ForEach-Object { $_.ToString() }
        $out | Tee-Object -FilePath "$Tag.log"
    }
    $code = $LASTEXITCODE
    Write-Output "EXIT: $code"
} finally {
    if (Test-Path $Lock) {
        $c = Get-Content $Lock -Raw
        if ($c -match $Owner) { Remove-Item $Lock; Write-Output "LOCK: released" }
        else { Write-Output "LOCK: not mine any more ($c)" }
    }
    Write-Output ("WALL: {0:N1} s" -f ((Get-Date) - $t0).TotalSeconds)
}
exit $code
