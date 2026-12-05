# block.ps1 -- one GPU lock block for the Qwen4-35B-A3B MTP experiment (owner: qwen4-mtp).
#
# Adapted from bench\qwen4_ncmoe\block.ps1 (same CPU gate, same lock discipline, same 3 s
# sampler), with two changes needed for this task:
#   1. one block runs a *sequence* of invocations driven by a JSON file, so an A-B-A can sit
#      inside a single lock window (the binaries themselves cannot do A-B-A in one process),
#   2. stdout and stderr are redirected to separate files per run, so generated text can be
#      compared token-for-token across binaries while the log lines still land in the block log.
# Live liveness poll: every 10 s the process CPU time and VRAM are sampled; a run that burns no
# CPU for 90 s is flagged (TDR / hang) instead of silently eating the lease.
param(
    [Parameter(Mandatory=$true)][string]$Tag,
    [Parameter(Mandatory=$true)][string]$RunsFile,
    [string]$WarmRunsFile = '',
    [int]$LeaseMinutes = 12,
    [int]$SampleSeconds = 3,
    [int]$WaitMinutes = 40,
    [int]$LockWaitMinutes = 45,
    [int]$PollSeconds = 20,
    [switch]$NoCpuGate
)
$ErrorActionPreference = 'Continue'
$root   = 'D:\Ai_Progs\Zluda\bench\qwen4_mtp'
$lock   = 'D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock'
$owner  = 'qwen4-mtp'
$log    = Join-Path $root ("logs\{0}.log" -f $Tag)
$csv    = Join-Path $root ("logs\{0}.sampler.csv" -f $Tag)
$outdir = Join-Path $root ("logs\{0}" -f $Tag)
New-Item -ItemType Directory -Force -Path (Join-Path $root 'logs') | Out-Null
New-Item -ItemType Directory -Force -Path $outdir | Out-Null

function Ts($m) { "[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $m }
$script:lines = New-Object System.Collections.ArrayList
function Say($m) { $l = Ts $m; Write-Host $l; [void]$script:lines.Add($l); return $l }

# ---------------- CPU quiet gate (BEFORE the lock) ---------------------------------------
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
    if ($quiet -lt 3) { Write-Host 'CPU GATE TIMEOUT -- NOT MEASURED'; exit 7 }
    $gateLog = ("CPU quiet: background {0:N1}% of {1} logical CPUs, 0 builders" -f $busy.pct, $NPROC)
}

# ---------------- lock ----------------
function Lock-State() { if (-not (Test-Path $lock)) { return 'FREE' }; return ((Get-Content $lock -TotalCount 1) -replace '\s+$', '') }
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
        $_.ProcessName -match '^(llama-bench|llama-perplexity|llama-completion|llama-server|llama-batched-bench|llama-cli|llama-speculative|llama-speculative-simple|test-backend-ops|test-backend-sched|llama-passkey|llama-simple)$'
    }).Count
}
function Lock-Release { if ((Test-Path $lock) -and ((Get-Content $lock -TotalCount 1) -eq $mine)) { Remove-Item $lock -Force } }
$note = ''
$mine = "$owner $((Get-Date).ToString('HH:mm:ss')) $LeaseMinutes"
$acquired = $false
$deadline = (Get-Date).AddMinutes($LockWaitMinutes)
while ((Get-Date) -lt $deadline) {
    $mine = "$owner $((Get-Date).ToString('HH:mm:ss')) $LeaseMinutes"
    $try = $false
    if (-not (Test-Path $lock)) { $try = $true }
    else { $line = Lock-State; if (Lock-IsStale $line) { $note = "STALE-CLAIMED (was: $line)"; $try = $true } }
    if ($try) {
        [System.IO.File]::WriteAllText($lock, $mine)
        Start-Sleep -Milliseconds 400
        if ((Lock-State) -eq $mine) { $acquired = $true } else { Write-Host ("[{0}] lost lock race to {1}" -f (Get-Date -Format 'HH:mm:ss'), (Lock-State)) }
    }
    if (-not $acquired) {
        Write-Host ("[{0}] lock busy ({1}) -- wait {2} s" -f (Get-Date -Format 'HH:mm:ss'), (Lock-State), $PollSeconds)
        Start-Sleep -Seconds $PollSeconds
        continue
    }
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

$say1 = Say ("LOCK ACQUIRED: '{0}' {1}" -f $mine, $note)
$say2 = Say ("CPU GATE: {0}" -f $gateLog)

# ---------------- environment ----------------
$env:PATH = 'D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\llama.cpp\build-scratch\bin;' + $env:PATH
$env:ROCBLAS_TENSILE_LIBPATH = 'F:\rocm\tensile-tuned'
[void](Say ("ENV: PATH starts rocblas.stock; ROCBLAS_TENSILE_LIBPATH={0} (set={1})" -f $env:ROCBLAS_TENSILE_LIBPATH, (Test-Path $env:ROCBLAS_TENSILE_LIBPATH)))

$os0 = Get-CimInstance Win32_OperatingSystem
$pf0 = (Get-CimInstance Win32_PageFileUsage | Measure-Object CurrentUsage -Sum).Sum
[void](Say ("before: freeRAM {0:N1} GiB / {1:N1} GiB ; pagefile used {2} MB" -f ($os0.FreePhysicalMemory / 1MB), ($os0.TotalVisibleMemorySize / 1MB), $pf0))

# ---------------- sampler ----------------
"time,dedicated_MiB,shared_MiB,free_RAM_MiB,pagefile_MB,proc_WS_MiB,cpu_pct,other_cpu_pct" | Set-Content -Path $csv
$job = Start-Job -ArgumentList $csv, $SampleSeconds, $NPROC -ScriptBlock {
    param($csv, $sec, $nproc)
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
                    if ($cur[$k].n -like 'llama-*') { $bench += $d }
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
        $ws = ((Get-Process -Name 'llama-speculative-simple','llama-completion','llama-speculative' -ErrorAction SilentlyContinue) | Measure-Object WorkingSet64 -Sum).Sum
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

# ---------------- run sequence ----------------
# note: ConvertFrom-Json emits the whole JSON array as ONE object, so never wrap it in @(pipeline):
# collect the elements explicitly, otherwise $r.tag is the array of all tags.
$runs = @()
foreach ($x in (Get-Content $RunsFile -Raw | ConvertFrom-Json)) { $runs += $x }
$warm = @()
if ($WarmRunsFile -ne '') { foreach ($x in (Get-Content $WarmRunsFile -Raw | ConvertFrom-Json)) { $warm += $x } }
[void](Say ("RUNS: {0} measured, {1} discarded warm-up" -f $runs.Count, $warm.Count))

function Invoke-Run($r, [bool]$discard) {
    $argv = @()
    if ($r.args.Trim().Length -gt 0) { $argv = ($r.args -split '\s+' | Where-Object { $_ -ne '' } | ForEach-Object { $_.Replace('~', ' ') }) }
    $tag = [string]$r.tag
    $out = Join-Path $outdir ("{0}.stdout.txt" -f $tag)
    $err = Join-Path $outdir ("{0}.stderr.txt" -f $tag)
    [void](Say ("RUN START tag={0}{1}" -f $tag, $(if ($discard) { ' (DISCARDED WARM-UP)' } else { '' })))
    [void](Say ("  EXE: {0}" -f $r.exe))
    [void](Say ("  ARGS: {0}" -f $r.args))
    $t0 = Get-Date
    $p = Start-Process -FilePath $r.exe -ArgumentList $argv -NoNewWindow -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
    $lastCpu = $null; $lastChange = Get-Date
    while (-not $p.HasExited) {
        Start-Sleep -Seconds 10
        $p.Refresh()
        $cpu = 0.0
        try { $cpu = $p.TotalProcessorTime.TotalSeconds } catch { }
        $ded = ''
        try { $g = Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction Stop; $ded = [math]::Round((($g.CounterSamples | Measure-Object CookedValue -Sum).Sum) / 1MB) } catch { }
        if ($null -eq $lastCpu) { $lastCpu = $cpu } elseif ([math]::Abs($cpu - $lastCpu) -gt 0.5) { $lastCpu = $cpu; $lastChange = Get-Date }
        $stall = ((Get-Date) - $lastChange).TotalSeconds
        Write-Host ("[{0}]   .. {1} elapsed {2:N0}s cpu {3:N1}s dedicated {4} MiB stall {5:N0}s" -f (Get-Date -Format 'HH:mm:ss'), $tag, ((Get-Date) - $t0).TotalSeconds, $cpu, $ded, $stall)
        if ($stall -gt 90) { Write-Host ("[{0}]   !! STALL >90 s in {1} -- possible TDR/hang" -f (Get-Date -Format 'HH:mm:ss'), $tag) }
    }
    $rc = $p.ExitCode
    if ($null -eq $rc) { $rc = 'n/a' }
    $el = ((Get-Date) - $t0).TotalSeconds
    [void](Say ("RUN END tag={0} rc={1} elapsed={2:N1}s{3}" -f $tag, $rc, $el, $(if ($discard) { ' (discarded)' } else { '' })))
    # tail the log lines into the block log (stdout = generated text, stderr = LOG_INF/timings)
    foreach ($pf in @(@($err, 'ERR'), @($out, 'OUT'))) {
        $f = [string]$pf[0]; $lbl = [string]$pf[1]
        if (Test-Path $f) {
            foreach ($l in @(Get-Content $f -Tail 40)) {
                if ($l.Trim().Length -gt 0) { [void]$script:lines.Add((Ts ("  {0}| {1}" -f $lbl, $l))) }
            }
        }
    }
    return [pscustomobject]@{ tag = $tag; rc = $rc; elapsed = $el; start = $t0; end = (Get-Date); discard = $discard }
}

$results = @()
try {
    foreach ($w in $warm) { $results += Invoke-Run $w $true }
    foreach ($r in $runs) { $results += Invoke-Run $r $false }
} catch {
    [void](Say ("EXCEPTION: {0}" -f $_.ToString()))
} finally {
    $os1 = Get-CimInstance Win32_OperatingSystem
    $pf1 = (Get-CimInstance Win32_PageFileUsage | Measure-Object CurrentUsage -Sum).Sum
    [void](Say ("after: freeRAM {0:N1} GiB ; pagefile used {1} MB (delta {2} MB)" -f ($os1.FreePhysicalMemory / 1MB), $pf1, ($pf1 - $pf0)))

    Start-Sleep -Seconds 4
    Stop-Job $job -ErrorAction SilentlyContinue
    Remove-Job $job -Force -ErrorAction SilentlyContinue

    $rows = @(Import-Csv $csv -ErrorAction SilentlyContinue)
    if ($rows.Count) {
        $d  = $rows | Where-Object { $_.dedicated_MiB -ne '' } | ForEach-Object { [double]$_.dedicated_MiB }
        $s  = $rows | Where-Object { $_.shared_MiB -ne '' }    | ForEach-Object { [double]$_.shared_MiB }
        $w  = $rows | ForEach-Object { [double]$_.proc_WS_MiB }
        $fr = $rows | ForEach-Object { [double]$_.free_RAM_MiB }
        $pfm= $rows | ForEach-Object { [double]$_.pagefile_MB }
        $oth= $rows | Where-Object { $_.other_cpu_pct -ne '' }| ForEach-Object { [double]$_.other_cpu_pct }
        $sum = "OBSERVED peak (whole block): VRAM dedicated {0:N0} MiB, WDDM shared(spill) {1:N0} MiB, proc WS {2:N0} MiB, min free RAM {3:N0} MiB, max pagefile {4:N0} MB, background CPU max {5:N1}% / mean {6:N1}% ({7} samples)" -f `
            (($d | Measure-Object -Maximum).Maximum), (($s | Measure-Object -Maximum).Maximum), (($w | Measure-Object -Maximum).Maximum), `
            (($fr | Measure-Object -Minimum).Minimum), (($pfm | Measure-Object -Maximum).Maximum), `
            (($oth | Measure-Object -Maximum).Maximum), (($oth | Measure-Object -Average).Average), $rows.Count
        [void](Say $sum)
        # per-run windows
        foreach ($r in $results) {
            $a = $r.start.ToString('HH:mm:ss'); $b = $r.end.ToString('HH:mm:ss')
            $win = @($rows | Where-Object { $_.time -ge $a -and $_.time -le $b -and $_.dedicated_MiB -ne '' })
            if ($win.Count) {
                $pd = ($win | ForEach-Object { [double]$_.dedicated_MiB } | Measure-Object -Maximum).Maximum
                $ps = (($win | Where-Object { $_.shared_MiB -ne '' } | ForEach-Object { [double]$_.shared_MiB } | Measure-Object -Maximum).Maximum)
                [void](Say ("RUN VRAM tag={0}{1}: dedicated peak {2:N0} MiB, shared peak {3:N0} MiB, {4} samples [{5}-{6}]" -f $r.tag, $(if ($r.discard) { ' [warm]' } else { '' }), $pd, $ps, $win.Count, $a, $b))
            }
        }
        # TDR events during the block
        try {
            $ev = @(Get-WinEvent -FilterHashtable @{ LogName = 'System'; ProviderName = 'Display'; StartTime = $rows[0].time } -ErrorAction SilentlyContinue)
            [void](Say ("TDR/Display events during block: {0}" -f $ev.Count))
        } catch { [void](Say 'TDR/Display events during block: 0 (none logged)') }
    }
    if ((Test-Path $lock) -and ((Get-Content $lock -TotalCount 1) -eq $mine)) { Remove-Item $lock -Force; [void](Say 'LOCK RELEASED') }
    else { [void](Say ("LOCK NOT RELEASED (content changed: {0})" -f (Lock-State))) }
    $script:lines | Set-Content -Path $log -Encoding utf8
}
