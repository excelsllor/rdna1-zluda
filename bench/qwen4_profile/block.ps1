# block.ps1 -- one GPU lock block for the Qwen4-35B-A3B profile.
#
# Does, in this order:
#   1. acquires D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock (waits 60 s and retries if fresh and foreign,
#      overwrites and notes it if stale past its own TTL),
#   2. starts a sampler (every -SampleSeconds) recording: GPU adapter Dedicated Usage (VRAM),
#      GPU adapter Shared Usage (WDDM spill into system RAM = the "silent pagefile fall"),
#      free RAM, pagefile usage, and the target process working set,
#   3. runs the requested exe, echoing every stdout/stderr line to the console and to a UTF-8 log,
#   4. stops the sampler, prints the observed peaks, releases the lock in a finally block.
#
# Notes:
#   * -ArgLine is split on whitespace; a token containing a space is written with '~' instead,
#     which is converted back to ' ' (used for the llm prompt).
#   * PATH is forced to start with rocblas.stock + rocm-sdk\bin + the build's bin, else 0xC0000135.
param(
    [string]$Tag,
    [string]$Exe,
    [string]$ArgLine = '',
    [int]$LeaseMinutes = 12,
    [int]$SampleSeconds = 15,
    [string]$SamplerProcess = 'llama-bench',
    [int]$WaitMinutes = 40,
    [string]$PreArgLine = '',
    [string]$PreExe = '',
    [int]$PollSeconds = 60,
    [switch]$NoCpuGate
)
$ErrorActionPreference = 'Continue'
$root = 'D:\Ai_Progs\Zluda\bench\qwen4_profile'
$lock = 'D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock'
$owner = 'qwen4-profile'
$log = Join-Path $root ("logs\{0}.log" -f $Tag)
$csv = Join-Path $root ("logs\{0}.sampler.csv" -f $Tag)
New-Item -ItemType Directory -Force -Path (Join-Path $root 'logs') | Out-Null

function Say($m) { $line = "[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $m; Write-Host $line; return $line }

# ---------------- CPU quiet gate (BEFORE the lock: never hold the card while waiting) --------
# The GPU lock does not cover CPU: other agents compile freely (GPU_PROTOCOL "Builds").
# A build on these 8 cores turned pp128 into 11 tok/s vs the 236 tok/s reference (measured
# 14:42 today), so a window is only usable if the box is CPU-quiet. Require 4 quiet samples.
function Cpu-Load { [int](Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average }
function Builders {
    @(Get-Process -ErrorAction SilentlyContinue | Where-Object {
        $_.ProcessName -match '^(clang|hipcc|clang\+\+|ninja|cmake|ld\.lld|clang-linker-wrapper|lld-link)$'
    }).Count
}
$gateLog = ''
if (-not $NoCpuGate) {
    $deadline = (Get-Date).AddMinutes($WaitMinutes)
    $quiet = 0
    while ((Get-Date) -lt $deadline) {
        $load = Cpu-Load; $nb = Builders
        if ($load -lt 20 -and $nb -eq 0) { $quiet++ } else { $quiet = 0 }
        Write-Host ("[{0}] cpu gate: load {1}% builders {2} quiet {3}/4" -f (Get-Date -Format 'HH:mm:ss'), $load, $nb, $quiet)
        if ($quiet -ge 4) { break }
        Start-Sleep -Seconds 5
    }
    if ($quiet -lt 4) {
        Write-Host 'CPU GATE TIMEOUT -- NOT MEASURED (box busy, numbers would be invalid)'
        exit 7
    }
    $gateLog = "CPU quiet: load $((Cpu-Load))%, 0 builders"
}

# ---------------- lock ----------------
function Lock-State() {
    if (-not (Test-Path $lock)) { return 'FREE' }
    return ((Get-Content $lock -TotalCount 1) -replace '\s+$', '')
}
function Lock-IsStale($line) {
    # "<owner> <HH:mm:ss> <ttl_minutes>"
    $p = $line -split '\s+'
    if ($p.Count -lt 3) { return $true }
    try { $t = [datetime]::ParseExact($p[1], 'HH:mm:ss', $null) } catch { return $true }
    $ttl = 0; if (-not [int]::TryParse($p[2], [ref]$ttl)) { $ttl = 12 }
    $age = ((Get-Date) - $t).TotalMinutes
    if ($age -lt -1) { $age += 1440 }   # crossed midnight
    return ($age -gt $ttl)
}

$note = ''
$mine = "$owner $((Get-Date).ToString('HH:mm:ss')) $LeaseMinutes"
$acquired = $false
for ($i = 0; $i -lt 150; $i++) {
    if (-not (Test-Path $lock)) {
        [System.IO.File]::WriteAllText($lock, $mine)
        $acquired = $true; break
    }
    $line = Lock-State
    if (Lock-IsStale $line) {
        $note = "STALE-CLAIMED (was: $line)"
        $mine = "$owner $((Get-Date).ToString('HH:mm:ss')) $LeaseMinutes"
        [System.IO.File]::WriteAllText($lock, $mine)
        $acquired = $true; break
    }
    Write-Host ("[{0}] lock busy ({1}) -- wait {2} s" -f (Get-Date -Format 'HH:mm:ss'), $line, $PollSeconds)
    Start-Sleep -Seconds $PollSeconds
}
if (-not $acquired) { Write-Host 'ABORT: could not acquire the GPU lock'; exit 9 }

$header = @()
$header += (Say ("LOCK ACQUIRED: '{0}' {1}" -f $mine, $note))
$header += (Say ("CPU GATE: {0}" -f $gateLog))

$header += (Say ("EXE: {0}" -f $Exe))
$header += (Say ("ARGS: {0}" -f $ArgLine))
if ($PreArgLine.Trim().Length -gt 0) {
    if ($PreExe -ne '') { $header += (Say ("WARMUP EXE: {0}" -f $PreExe)) }
    $header += (Say ("WARMUP ARGS (discarded): {0}" -f $PreArgLine))
}
$header += (Say ("gpu.lock now: {0}" -f (Lock-State)))
$os0 = Get-CimInstance Win32_OperatingSystem
$pf0 = (Get-CimInstance Win32_PageFileUsage | Measure-Object CurrentUsage -Sum).Sum
$header += (Say ("before: freeRAM {0:N1} GiB / {1:N1} GiB ; pagefile used {2} MB" -f ($os0.FreePhysicalMemory / 1MB), ($os0.TotalVisibleMemorySize / 1MB), $pf0))

$env:PATH = 'D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\llama.cpp\build-scratch\bin;' + $env:PATH

# ---------------- sampler ----------------
"time,dedicated_MiB,shared_MiB,free_RAM_MiB,pagefile_MB,proc_WS_MiB,cpu_pct" | Set-Content -Path $csv
$job = Start-Job -ArgumentList $csv, $SampleSeconds, $SamplerProcess -ScriptBlock {
    param($csv, $sec, $pat)
    while ($true) {
        $t = Get-Date -Format 'HH:mm:ss'
        $ded = $null; $shr = $null
        try {
            $g = Get-Counter -Counter @('\GPU Adapter Memory(*)\Dedicated Usage', '\GPU Adapter Memory(*)\Shared Usage') -ErrorAction Stop
            $ded = ($g.CounterSamples | Where-Object { $_.Path -like '*dedicated*' } | Measure-Object CookedValue -Sum).Sum
            $shr = ($g.CounterSamples | Where-Object { $_.Path -like '*shared*' } | Measure-Object CookedValue -Sum).Sum
        } catch { }
        $free = (Get-CimInstance Win32_OperatingSystem -Property FreePhysicalMemory -ErrorAction SilentlyContinue).FreePhysicalMemory
        $pf = ((Get-CimInstance Win32_PageFileUsage -Property CurrentUsage -ErrorAction SilentlyContinue) | Measure-Object CurrentUsage -Sum).Sum
        $ws = ((Get-Process -Name $pat -ErrorAction SilentlyContinue) | Measure-Object WorkingSet64 -Sum).Sum
        $cpu = [int](Get-CimInstance Win32_Processor -ErrorAction SilentlyContinue | Measure-Object LoadPercentage -Average).Average
        $a = @($t,
            $(if ($null -ne $ded) { [math]::Round($ded / 1MB) } else { '' }),
            $(if ($null -ne $shr) { [math]::Round($shr / 1MB) } else { '' }),
            [math]::Round($free / 1KB),
            $pf,
            [math]::Round($ws / 1MB),
            $cpu)
        ($a -join ',') | Add-Content -Path $csv
        Start-Sleep -Seconds $sec
    }
}

# ---------------- run ----------------
$swr = New-Object System.IO.StreamWriter($log, $false, (New-Object System.Text.UTF8Encoding($false)))
$swr.AutoFlush = $true
foreach ($h in $header) { $swr.WriteLine($h) }
$rc = $null
$t0 = Get-Date
try {
    # Warm-up invocation (optional): same model/offload, one rep. With -lm mmap the first pass
    # after a cold load faults 22 GiB from the SSD (~100 s at 220 MB/s), so a single cold rep
    # reports the disk, not the card. Measured numbers come from the second invocation.
    if ($PreArgLine.Trim().Length -gt 0) {
        $pargv = ($PreArgLine -split '\s+' | Where-Object { $_ -ne '' } | ForEach-Object { $_.Replace('~', ' ') })
        # NB: always parenthesise "-f a, b" inside a method call -- the comma otherwise splits the
        # METHOD argument list, -f receives one argument and throws "index out of range".
        $swr.WriteLine(("[{0}] WARMUP START (discarded): {1}" -f (Get-Date -Format 'HH:mm:ss'), $PreArgLine))
        $pxe = if ($PreExe -ne '') { $PreExe } else { $Exe }
        & $pxe @pargv 2>&1 | ForEach-Object {
            $l = $_.ToString()
            Write-Host $l
            $swr.WriteLine($l)
        }
        $wrc = if ($null -eq $LASTEXITCODE) { 'n/a' } else { [string]$LASTEXITCODE }
        $swr.WriteLine(("[{0}] WARMUP END rc={1}" -f (Get-Date -Format 'HH:mm:ss'), $wrc))
        $t0 = Get-Date
    }
    $argv = @()
    if ($ArgLine.Trim().Length -gt 0) { $argv = ($ArgLine -split '\s+' | Where-Object { $_ -ne '' } | ForEach-Object { $_.Replace('~', ' ') }) }
    $swr.WriteLine(("[{0}] RUN START" -f (Get-Date -Format 'HH:mm:ss')))
    & $Exe @argv 2>&1 | ForEach-Object {
        $l = $_.ToString()
        Write-Host $l
        $swr.WriteLine($l)
    }
    $rc = $LASTEXITCODE
} catch {
    $swr.WriteLine(("[{0}] EXCEPTION: {1}" -f (Get-Date -Format 'HH:mm:ss'), $_.ToString()))
} finally {
    $el = ((Get-Date) - $t0).TotalSeconds
    $rcs = if ($null -eq $rc) { 'n/a' } else { [string]$rc }
    $swr.WriteLine(("[{0}] RUN END rc={1} elapsed={2:N1}s" -f (Get-Date -Format 'HH:mm:ss'), $rcs, $el))
    Stop-Job $job -ErrorAction SilentlyContinue
    Remove-Job $job -Force -ErrorAction SilentlyContinue

    $rows = @(Import-Csv $csv -ErrorAction SilentlyContinue)
    if ($rows.Count) {
        $d = $rows | Where-Object { $_.dedicated_MiB -ne '' } | ForEach-Object { [double]$_.dedicated_MiB }
        $s = $rows | Where-Object { $_.shared_MiB -ne '' } | ForEach-Object { [double]$_.shared_MiB }
        $w = $rows | ForEach-Object { [double]$_.proc_WS_MiB }
        $fr = $rows | ForEach-Object { [double]$_.free_RAM_MiB }
        $pfm = $rows | ForEach-Object { [double]$_.pagefile_MB }
        $cpu = $rows | Where-Object { $_.cpu_pct -ne '' } | ForEach-Object { [double]$_.cpu_pct }
        $sum = "OBSERVED peak: VRAM dedicated {0:N0} MiB, WDDM shared(spill) {1:N0} MiB, proc WS {2:N0} MiB, min free RAM {3:N0} MiB, max pagefile {4:N0} MB, max CPU {5:N0}% ({6} samples)" -f `
            (($d | Measure-Object -Maximum).Maximum), (($s | Measure-Object -Maximum).Maximum), (($w | Measure-Object -Maximum).Maximum), `
            (($fr | Measure-Object -Minimum).Minimum), (($pfm | Measure-Object -Maximum).Maximum), (($cpu | Measure-Object -Maximum).Maximum), $rows.Count
        $swr.WriteLine($sum); Write-Host $sum
    }
    $os1 = Get-CimInstance Win32_OperatingSystem
    $pf1 = (Get-CimInstance Win32_PageFileUsage | Measure-Object CurrentUsage -Sum).Sum
    $tail = "after: freeRAM {0:N1} GiB ; pagefile used {1} MB (delta {2} MB)" -f ($os1.FreePhysicalMemory / 1MB), $pf1, ($pf1 - $pf0)
    $swr.WriteLine($tail); Write-Host $tail
    # release only if the lock is still ours
    if ((Test-Path $lock) -and ((Get-Content $lock -TotalCount 1) -eq $mine)) {
        Remove-Item $lock -Force
        $rel = Say 'LOCK RELEASED'
    } else {
        $rel = Say ("LOCK NOT RELEASED (content changed: {0})" -f (Lock-State))
    }
    $swr.WriteLine($rel)
    $swr.Close()
}


