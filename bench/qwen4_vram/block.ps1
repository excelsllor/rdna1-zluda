# block.ps1 -- one GPU lock block for the Qwen4-35B-A3B -ncmoe / -fa sweep.
# Adapted from bench\qwen4_profile\block.ps1 (same discipline, new owner/log dir, 3 s sampler,
# per-line wall-clock timestamps so sampler rows can be attributed to individual configs when
# several llama-bench configs run inside one process/window).
#
# Order: CPU-quiet gate (outside the lock) -> lock -> sampler -> optional warm-up invocation
#        -> measured invocation -> peaks -> release.
param(
    [string]$Tag,
    [string]$Exe,
    [string]$ArgLine = '',
    [int]$LeaseMinutes = 12,
    [int]$SampleSeconds = 3,
    [string]$SamplerProcess = 'llama-bench',
    [int]$WaitMinutes = 40,
    [int]$LockWaitMinutes = 45,
    [string]$PreArgLine = '',
    [string]$PreExe = '',
    [string[]]$RunList = @(),
    [int]$BaselineSeconds = 0,
    [int]$PollSeconds = 20,
    [switch]$NoCpuGate
)
$ErrorActionPreference = 'Continue'
$root   = 'D:\Ai_Progs\Zluda\bench\qwen4_vram'
$lock   = 'D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock'
$owner  = 'qwen4-vram'
$log    = Join-Path $root ("logs\{0}.log" -f $Tag)
$csv    = Join-Path $root ("logs\{0}.sampler.csv" -f $Tag)
New-Item -ItemType Directory -Force -Path (Join-Path $root 'logs') | Out-Null

function Say($m) { $line = "[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $m; Write-Host $line; return $line }
function Ts($m)  { "[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $m }

# ---------------- CPU quiet gate (BEFORE the lock) ---------------------------------------
# WMI LoadPercentage proved too noisy on this box (GUI + animated wallpaper pull 30-60% in
# single samples while the real background load is ~1 core). The gate therefore measures the
# true background: sum of per-process CPU-time deltas over a window, as a % of all logical CPUs.
$NPROC = [Environment]::ProcessorCount
function Cpu-Snap { $h = @{}; foreach ($p in Get-Process -ErrorAction SilentlyContinue) { if ($null -ne $p.CPU) { $h[$p.Id] = $p.CPU } }; return $h }
function Cpu-Busy([int]$sec) {
    $a = Cpu-Snap; Start-Sleep -Seconds $sec; $b = Cpu-Snap
    $tot = 0.0
    foreach ($k in $b.Keys) { if ($a.ContainsKey($k)) { $d = $b[$k] - $a[$k]; if ($d -gt 0) { $tot += $d } } }
    return [pscustomobject]@{ pct = (100 * $tot / ($sec * $NPROC)); cores = ($tot / $sec) }
}
function Builders {
    @(Get-Process -ErrorAction SilentlyContinue | Where-Object {
        $_.ProcessName -match '^(clang|hipcc|clang\+\+|clang-cl|ninja|cmake|ld\.lld|clang-linker-wrapper|lld-link|cl|link|msbuild|MSBuild|llvm-ar|llvm-lib|llvm-rc|rc|ml|ml64)$'
    }).Count
}
$gateLog = ''
if (-not $NoCpuGate) {
    $deadline = (Get-Date).AddMinutes($WaitMinutes)
    $quiet = 0
    while ((Get-Date) -lt $deadline) {
        $nb = Builders
        $busy = if ($nb -eq 0) { Cpu-Busy 4 } else { [pscustomobject]@{ pct = 999.0; cores = 999.0 } }
        if ($busy.pct -lt 15 -and $nb -eq 0) { $quiet++ } else { $quiet = 0 }
        Write-Host ("[{0}] cpu gate: background {1:N1}% ({2:N2} cores) builders {3} quiet {4}/3" -f (Get-Date -Format 'HH:mm:ss'), $busy.pct, $busy.cores, $nb, $quiet)
        if ($quiet -ge 3) { break }
        Start-Sleep -Seconds 3
    }
    if ($quiet -lt 3) {
        Write-Host 'CPU GATE TIMEOUT -- NOT MEASURED (box busy, numbers would be invalid)'
        exit 7
    }
    $gateLog = ("CPU quiet: background {0:N1}% of {1} logical CPUs, 0 builders" -f $busy.pct, $NPROC)
}

# ---------------- lock ----------------
function Lock-State() {
    if (-not (Test-Path $lock)) { return 'FREE' }
    return ((Get-Content $lock -TotalCount 1) -replace '\s+$', '')
}
function Lock-IsStale($line) {
    $p = $line -split '\s+'
    if ($p.Count -lt 3) { return $true }
    try { $t = [datetime]::ParseExact($p[1], 'HH:mm:ss', $null) } catch { return $true }
    $ttl = 0; if (-not [int]::TryParse($p[2], [ref]$ttl)) { $ttl = 12 }
    $age = ((Get-Date) - $t).TotalMinutes
    if ($age -lt -1) { $age += 1440 }
    return ($age -gt $ttl)
}
function ForeignGpuProcs {
    @(Get-Process -ErrorAction SilentlyContinue | Where-Object {
        $_.ProcessName -match '^(llama-bench|llama-perplexity|llama-completion|llama-server|llama-batched-bench|llama-cli|test-backend-ops|test-backend-sched|llama-passkey|llama-simple)$'
    }).Count
}
function Lock-Release {
    if ((Test-Path $lock) -and ((Get-Content $lock -TotalCount 1) -eq $mine)) { Remove-Item $lock -Force }
}
$note = ''
$mine = "$owner $((Get-Date).ToString('HH:mm:ss')) $LeaseMinutes"
$acquired = $false
# Acquire, validate, and give the card back if the window is not actually usable. On this box
# leases rotate between agents within a couple of seconds, so the poll is 20 s; a 60 s poll
# never catches the gap and the block starves for hours (the profile agent's experience).
$deadline = (Get-Date).AddMinutes($LockWaitMinutes)
while ((Get-Date) -lt $deadline) {
    $mine = "$owner $((Get-Date).ToString('HH:mm:ss')) $LeaseMinutes"
    $try = $false
    if (-not (Test-Path $lock)) { $try = $true }
    else {
        $line = Lock-State
        if (Lock-IsStale $line) { $note = "STALE-CLAIMED (was: $line)"; $try = $true }
    }
    if ($try) {
        # claim, then read back: two agents polling the same gap must not both believe they won
        [System.IO.File]::WriteAllText($lock, $mine)
        Start-Sleep -Milliseconds 400
        if ((Lock-State) -eq $mine) { $acquired = $true }
        else { Write-Host ("[{0}] lost lock race to {1}" -f (Get-Date -Format 'HH:mm:ss'), (Lock-State)) }
    }
    if (-not $acquired) {
        Write-Host ("[{0}] lock busy ({1}) -- wait {2} s" -f (Get-Date -Format 'HH:mm:ss'), (Lock-State), $PollSeconds)
        Start-Sleep -Seconds $PollSeconds
        continue
    }
    # we hold it: is the window real?
    $why = @()
    if (-not $NoCpuGate) {
        $re = Cpu-Busy 4; $renb = Builders
        if ($re.pct -ge 20) { $why += ("background CPU {0:N1}%" -f $re.pct) }
        if ($renb -ne 0)   { $why += "$renb builder processes" }
    }
    $fg = ForeignGpuProcs
    if ($fg -ne 0) { $why += "$fg foreign GPU process(es) still running" }
    if ($why.Count -eq 0) { break }
    Write-Host ("[{0}] WINDOW REJECTED ({1}) -- releasing, retry" -f (Get-Date -Format 'HH:mm:ss'), ($why -join '; '))
    Lock-Release
    $acquired = $false
    Start-Sleep -Seconds 15
}
if (-not $acquired) { Write-Host 'ABORT: could not acquire a usable GPU-lock window'; exit 9 }
$gateLog += ("; re-check at lock: {0:N1}% background, {1} foreign GPU procs" -f $re.pct, $fg)

$header = @()
$header += (Say ("LOCK ACQUIRED: '{0}' {1}" -f $mine, $note))
$header += (Say ("CPU GATE: {0}" -f $gateLog))
$header += (Say ("EXE: {0}" -f $Exe))
$header += (Say ("ARGS: {0}" -f $ArgLine))
if ($PreArgLine.Trim().Length -gt 0) {
    if ($PreExe -ne '') { $header += (Say ("WARMUP EXE: {0}" -f $PreExe)) }
    $header += (Say ("WARMUP ARGS (discarded): {0}" -f $PreArgLine))
}
$os0 = Get-CimInstance Win32_OperatingSystem
$pf0 = (Get-CimInstance Win32_PageFileUsage | Measure-Object CurrentUsage -Sum).Sum
$header += (Say ("before: freeRAM {0:N1} GiB / {1:N1} GiB ; pagefile used {2} MB" -f ($os0.FreePhysicalMemory / 1MB), ($os0.TotalVisibleMemorySize / 1MB), $pf0))

$env:PATH = 'D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\llama.cpp\build-scratch\bin;' + $env:PATH
if (-not $env:ROCBLAS_TENSILE_LIBPATH) { $env:ROCBLAS_TENSILE_LIBPATH = 'F:\rocm\tensile-tuned' }
$header += (Say ("ENV: ROCBLAS_TENSILE_LIBPATH={0} (tuned pack: {1})" -f $env:ROCBLAS_TENSILE_LIBPATH, (Test-Path $env:ROCBLAS_TENSILE_LIBPATH)))

# ---------------- sampler ----------------
# Columns: clock, GPU dedicated MiB, GPU shared MiB (= WDDM spill into system RAM), free RAM,
# pagefile MB, target-process working set MiB, system CPU % (includes our own benchmark),
# OTHER % = CPU used by everything except the benchmark process and the sampler itself, as a
#           share of all logical CPUs. OTHER is the interference signal: llama-bench pins all
#           cores on its own, so system CPU cannot tell a clean window from a busy one.
"time,dedicated_MiB,shared_MiB,free_RAM_MiB,pagefile_MB,proc_WS_MiB,cpu_pct,other_cpu_pct" | Set-Content -Path $csv
$job = Start-Job -ArgumentList $csv, $SampleSeconds, $SamplerProcess, $NPROC -ScriptBlock {
    param($csv, $sec, $pat, $nproc)
    function Snap {
        $h = @{}
        foreach ($p in Get-Process -ErrorAction SilentlyContinue) {
            $c = 0.0
            try { $c = $p.CPU } catch { }
            if ($null -ne $c) { $h[$p.Id] = [pscustomobject]@{ n = $p.ProcessName; c = $c } }
        }
        return $h
    }
    $selfId = $PID
    $prev = Snap
    while ($true) {
        Start-Sleep -Seconds $sec
        $cur = Snap
        $tot = 0.0; $bench = 0.0; $self = 0.0
        foreach ($k in $cur.Keys) {
            if ($prev.ContainsKey($k)) {
                $d = $cur[$k].c - $prev[$k].c
                if ($d -gt 0) {
                    $tot += $d
                    if ($cur[$k].n -like "$pat*") { $bench += $d }
                    if ($k -eq $selfId) { $self += $d }
                }
            }
        }
        $other = 100 * ($tot - $bench - $self) / ($sec * $nproc)
        if ($other -lt 0) { $other = 0 }
        $prev = $cur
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
            $cpu,
            [math]::Round($other, 1))
        ($a -join ',') | Add-Content -Path $csv
    }
}

# ---------------- run ----------------
$swr = New-Object System.IO.StreamWriter($log, $false, (New-Object System.Text.UTF8Encoding($false)))
$swr.AutoFlush = $true
foreach ($h in $header) { $swr.WriteLine($h) }
$rc = $null
$t0 = Get-Date
try {
    if ($BaselineSeconds -gt 0) {
        # sampler is already running: these rows are the desktop-only baseline for THIS window
        $swr.WriteLine((Ts ("BASELINE WINDOW {0}s (no model loaded)" -f $BaselineSeconds)))
        Start-Sleep -Seconds $BaselineSeconds
        $swr.WriteLine((Ts 'BASELINE END'))
        $t0 = Get-Date
    }
    if ($PreArgLine.Trim().Length -gt 0) {
        $pargv = ($PreArgLine -split '\s+' | Where-Object { $_ -ne '' } | ForEach-Object { $_.Replace('~', ' ') })
        $swr.WriteLine((Ts 'WARMUP START (discarded)'))
        $pxe = if ($PreExe -ne '') { $PreExe } else { $Exe }
        & $pxe @pargv 2>&1 | ForEach-Object {
            $l = $_.ToString(); $s = Ts $l
            Write-Host $s; $swr.WriteLine($s)
        }
        $wrc = if ($null -eq $LASTEXITCODE) { 'n/a' } else { [string]$LASTEXITCODE }
        $swr.WriteLine((Ts ("WARMUP END rc={0}" -f $wrc)))
        $t0 = Get-Date
    }
    $argv = @()
    if ($ArgLine.Trim().Length -gt 0) { $argv = ($ArgLine -split '\s+' | Where-Object { $_ -ne '' } | ForEach-Object { $_.Replace('~', ' ') }) }
    if ($RunList.Count -gt 0) {
        # several independent invocations inside one lease: each entry is "<tag>::<argline>"
        $i = 0
        foreach ($item in $RunList) {
            $i++
            $parts = $item -split '::', 2
            $rtag  = $parts[0]
            $rargs = @()
            if ($parts.Count -gt 1 -and $parts[1].Trim().Length -gt 0) {
                $rargs = ($parts[1] -split '\s+' | Where-Object { $_ -ne '' } | ForEach-Object { $_.Replace('~', ' ') })
            }
            $swr.WriteLine((Ts ("RUN START {0}/{1} [{2}]" -f $i, $RunList.Count, $rtag)))
            & $Exe @rargs 2>&1 | ForEach-Object {
                $l = $_.ToString(); $s = Ts $l
                Write-Host $s; $swr.WriteLine($s)
            }
            $swr.WriteLine((Ts ("RUN END   {0}/{1} [{2}] rc={3}" -f $i, $RunList.Count, $rtag, $LASTEXITCODE)))
        }
        $rc = 0
    } else {
        $swr.WriteLine((Ts 'RUN START'))
        & $Exe @argv 2>&1 | ForEach-Object {
            $l = $_.ToString(); $s = Ts $l
            Write-Host $s; $swr.WriteLine($s)
        }
        $rc = $LASTEXITCODE
    }
} catch {
    $swr.WriteLine((Ts ("EXCEPTION: {0}" -f $_.ToString())))
} finally {
    $el = ((Get-Date) - $t0).TotalSeconds
    $rcs = if ($null -eq $rc) { 'n/a' } else { [string]$rc }
    $swr.WriteLine((Ts ("RUN END rc={0} elapsed={1:N1}s" -f $rcs, $el)))
    Stop-Job $job -ErrorAction SilentlyContinue
    Remove-Job $job -Force -ErrorAction SilentlyContinue

    $rows = @(Import-Csv $csv -ErrorAction SilentlyContinue)
    if ($rows.Count) {
        $d  = $rows | Where-Object { $_.dedicated_MiB -ne '' } | ForEach-Object { [double]$_.dedicated_MiB }
        $s  = $rows | Where-Object { $_.shared_MiB -ne '' }    | ForEach-Object { [double]$_.shared_MiB }
        $w  = $rows | ForEach-Object { [double]$_.proc_WS_MiB }
        $fr = $rows | ForEach-Object { [double]$_.free_RAM_MiB }
        $pfm= $rows | ForEach-Object { [double]$_.pagefile_MB }
        $cpu= $rows | Where-Object { $_.cpu_pct -ne '' }      | ForEach-Object { [double]$_.cpu_pct }
        $oth= $rows | Where-Object { $_.other_cpu_pct -ne '' }| ForEach-Object { [double]$_.other_cpu_pct }
        $sum = "OBSERVED peak: VRAM dedicated {0:N0} MiB, WDDM shared(spill) {1:N0} MiB, proc WS {2:N0} MiB, min free RAM {3:N0} MiB, max pagefile {4:N0} MB, max CPU {5:N0}%, background CPU max {6:N1}% / mean {7:N1}% ({8} samples)" -f `
            (($d | Measure-Object -Maximum).Maximum), (($s | Measure-Object -Maximum).Maximum), (($w | Measure-Object -Maximum).Maximum), `
            (($fr | Measure-Object -Minimum).Minimum), (($pfm | Measure-Object -Maximum).Maximum), (($cpu | Measure-Object -Maximum).Maximum), `
            (($oth | Measure-Object -Maximum).Maximum), (($oth | Measure-Object -Average).Average), $rows.Count
        $swr.WriteLine((Ts $sum)); Write-Host $sum
        # per-sample table for attribution when several configs share the window
        $swr.WriteLine('--- sampler rows ---')
        foreach ($r in $rows) { $swr.WriteLine(("{0},{1},{2},{3},{4},{5},{6}" -f $r.time,$r.dedicated_MiB,$r.shared_MiB,$r.free_RAM_MiB,$r.pagefile_MB,$r.proc_WS_MiB,$r.cpu_pct)) }
    }
    $os1 = Get-CimInstance Win32_OperatingSystem
    $pf1 = (Get-CimInstance Win32_PageFileUsage | Measure-Object CurrentUsage -Sum).Sum
    $tail = "after: freeRAM {0:N1} GiB ; pagefile used {1} MB (delta {2} MB)" -f ($os1.FreePhysicalMemory / 1MB), $pf1, ($pf1 - $pf0)
    $swr.WriteLine((Ts $tail)); Write-Host $tail
    if ((Test-Path $lock) -and ((Get-Content $lock -TotalCount 1) -eq $mine)) {
        Remove-Item $lock -Force
        $rel = Say 'LOCK RELEASED'
    } else {
        $rel = Say ("LOCK NOT RELEASED (content changed: {0})" -f (Lock-State))
    }
    $swr.WriteLine($rel)
    $swr.Close()
}
