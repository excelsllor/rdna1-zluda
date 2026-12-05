# block.ps1 -- one GPU lock block for the Qwen4 long-context / KV-quant study.
#
# Adapted from bench\qwen4_ncmoe\block.ps1 (same lock discipline, CPU gate, 3 s sampler), but
# it runs a PLAN (a list of runs) inside one lease instead of a single command, because the
# question needs many short loads (one context size / KV type each) and a 12-minute lease is
# the unit of time we are allowed to hold.
#
# Order: CPU-quiet gate (outside the lock) -> lock (+write-verify) -> post-lock re-check
#        -> sampler -> runs -> per-run peaks -> release.
#
# Plan format -- a .ps1 file that dot-sources to an array:
#   @(
#     @{ name='c2048'; exe='llama-completion.exe'; args='-m ... -c 2048 -n 32'; env=@{ 'LLAMA_ATTN_ROT_DISABLE'='1' }; timeout=300 },
#     ...
#   )
param(
    [string]$Tag,
    [string]$Plan,
    [int]$LeaseMinutes = 12,
    [int]$SampleSeconds = 3,
    [int]$WaitMinutes = 40,
    [int]$LockWaitMinutes = 60,
    [int]$PollSeconds = 15,
    [int]$DefaultTimeout = 420,
    [switch]$NoCpuGate
)
$ErrorActionPreference = 'Continue'
$root    = 'D:\Ai_Progs\Zluda\bench\qwen4_longctx'
$lock    = 'D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock'
$owner   = 'qwen4-longctx'
$log     = Join-Path $root ("logs\{0}.log" -f $Tag)
$csv     = Join-Path $root ("logs\{0}.sampler.csv" -f $Tag)
$runsCsv = Join-Path $root ("logs\{0}.runs.csv" -f $Tag)
New-Item -ItemType Directory -Force -Path (Join-Path $root 'logs') | Out-Null

# rocBLAS: the tuned gfx1010 Tensile pack is NOT what the stock DLL loads by default (3.2x GEMM).
$env:ROCBLAS_TENSILE_LIBPATH = 'F:\rocm\tensile-tuned'
$env:PATH = 'D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\llama.cpp\build-scratch\bin;' + $env:PATH

$swr = New-Object System.IO.StreamWriter($log, $false, (New-Object System.Text.UTF8Encoding($false)))
$swr.AutoFlush = $true
function Say($m)  { $line = "[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $m; Write-Host $line; $swr.WriteLine($line); return $line }
function Ts($m)   { "[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $m }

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
    $quiet = 0; $busy = $null
    while ((Get-Date) -lt $deadline) {
        $nb = Builders
        $busy = if ($nb -eq 0) { Cpu-Busy 4 } else { [pscustomobject]@{ pct = 999.0; cores = 999.0 } }
        if ($busy.pct -lt 15 -and $nb -eq 0) { $quiet++ } else { $quiet = 0 }
        Write-Host ("[{0}] cpu gate: background {1:N1}% ({2:N2} cores) builders {3} quiet {4}/3" -f (Get-Date -Format 'HH:mm:ss'), $busy.pct, $busy.cores, $nb, $quiet)
        if ($quiet -ge 3) { break }
        Start-Sleep -Seconds 3
    }
    if ($quiet -lt 3) { Say 'CPU GATE TIMEOUT -- NOT MEASURED (box busy)'; $swr.Close(); exit 7 }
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
        $_.ProcessName -match '^(llama-bench|llama-perplexity|llama-completion|llama-server|llama-batched-bench|llama-cli|test-backend-ops|test-backend-sched|llama-passkey|llama-simple)$'
    }).Count
}
$note = ''
$acquired = $false
$mine = ''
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
    if ((Test-Path $lock) -and ((Get-Content $lock -TotalCount 1) -eq $mine)) { Remove-Item $lock -Force }
    $acquired = $false
    Start-Sleep -Seconds 15
}
if (-not $acquired) { Say 'ABORT: could not acquire a usable GPU-lock window'; $swr.Close(); exit 9 }

# Hard block deadline: we may never hold the lock longer than the lease. Every run is clamped to
# the time left, and if there is no room for another run the block ends and releases.
$blockDeadline = (Get-Date).AddMinutes($LeaseMinutes).AddSeconds(-20)
Say ("BLOCK DEADLINE {0} (lease {1} min)" -f $blockDeadline.ToString('HH:mm:ss'), $LeaseMinutes)
Say ("LOCK ACQUIRED: '{0}' {1}" -f $mine, $note)
if (-not $NoCpuGate) { Say ("CPU GATE: {0}; re-check at lock: {1:N1}% background, {2} foreign GPU procs" -f $gateLog, $re.pct, $fg) }
Say ("TENSILE: ROCBLAS_TENSILE_LIBPATH={0} (exists={1})" -f $env:ROCBLAS_TENSILE_LIBPATH, (Test-Path $env:ROCBLAS_TENSILE_LIBPATH))
foreach ($e in 'llama-bench.exe','llama-completion.exe','llama-perplexity.exe') {
    $p = Join-Path 'D:\Ai_Progs\llama.cpp\build-scratch\bin' $e
    if (Test-Path $p) { $h = (Get-FileHash $p -Algorithm SHA256).Hash.Substring(0,16); $fi = Get-Item $p
        Say ("BIN {0} sha256={1} size={2} mtime={3:yyyy-MM-dd HH:mm:ss}" -f $e, $h, $fi.Length, $fi.LastWriteTime) }
}
$os0 = Get-CimInstance Win32_OperatingSystem
Say ("before: freeRAM {0:N1} GiB / {1:N1} GiB" -f ($os0.FreePhysicalMemory / 1MB), ($os0.TotalVisibleMemorySize / 1MB))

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
                    if ($cur[$k].n -match '^llama-') { $bench += $d }
                    if ($k -eq $selfId) { $self += $d }
                }
            }
        }
        $other = 100 * ($tot - $bench - $self) / ($sec * $nproc)
        if ($other -lt 0) { $other = 0 }
        $prev = $cur
        $t = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
        $ded = $null; $shr = $null
        try {
            $g = Get-Counter -Counter @('\GPU Adapter Memory(*)\Dedicated Usage', '\GPU Adapter Memory(*)\Shared Usage') -ErrorAction Stop
            $ded = ($g.CounterSamples | Where-Object { $_.Path -like '*dedicated*' } | Measure-Object CookedValue -Sum).Sum
            $shr = ($g.CounterSamples | Where-Object { $_.Path -like '*shared*' } | Measure-Object CookedValue -Sum).Sum
        } catch { }
        $free = (Get-CimInstance Win32_OperatingSystem -Property FreePhysicalMemory -ErrorAction SilentlyContinue).FreePhysicalMemory
        $pf = ((Get-CimInstance Win32_PageFileUsage -Property CurrentUsage -ErrorAction SilentlyContinue) | Measure-Object CurrentUsage -Sum).Sum
        $ws = ((Get-Process -Name 'llama-completion','llama-bench','llama-perplexity' -ErrorAction SilentlyContinue) | Measure-Object WorkingSet64 -Sum).Sum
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

# ---------------- runs ----------------
$planRuns = & $Plan
Say ("PLAN: {0} runs from {1}" -f @($planRuns).Count, $Plan)
"tag,name,exe,args,env,start,end,rc" | Set-Content -Path $runsCsv

# settle the sampler on an idle card, so the desktop baseline is in the file
Start-Sleep -Seconds 6

$killed = @()
$skipped = @()
try {
    foreach ($r in $planRuns) {
        $name = $r.name
        $exe  = $r.exe
        $argl = $r.args
        $to   = if ($r.ContainsKey('timeout') -and $r.timeout -gt 0) { $r.timeout } else { $DefaultTimeout }
        $left = ($blockDeadline - (Get-Date)).TotalSeconds
        if ($left -lt 45) {
            Say ("=== RUN {0} SKIPPED (block deadline: {1:N0}s left)" -f $name, $left)
            $skipped += $name
            continue
        }
        if ($to -gt $left - 15) { $to = [int]($left - 15) }
        # env: always clear the rotation switch, then apply this run's
        Remove-Item Env:LLAMA_ATTN_ROT_DISABLE -ErrorAction SilentlyContinue
        $envstr = ''
        if ($r.ContainsKey('env')) {
            foreach ($k in $r.env.Keys) { Set-Item -Path ("Env:" + $k) -Value ([string]$r.env[$k]); $envstr += ("$k=$($r.env[$k]);") }
        }
        $argv = @()
        if ($argl.Trim().Length -gt 0) { $argv = ($argl -split '\s+' | Where-Object { $_ -ne '' } | ForEach-Object { $_.Replace('~', ' ') }) }
        $rawOut = Join-Path $root ("logs\{0}__{1}.out" -f $Tag, $name)
        $rawErr = Join-Path $root ("logs\{0}__{1}.err" -f $Tag, $name)
        $t0 = Get-Date
        Say ("=== RUN {0} START {1} env[{2}] to={3}s" -f $name, $exe, $envstr, $to)
        Say ("    ARGS: {0}" -f $argl)
        $p = $null; $rc = 'n/a'
        try {
            $p = Start-Process -FilePath $exe -ArgumentList $argv -RedirectStandardOutput $rawOut -RedirectStandardError $rawErr -NoNewWindow -PassThru
            if (-not $p.WaitForExit($to * 1000)) {
                Say ("    RUN {0} TIMEOUT after {1}s -- killing (hang/TDR candidate)" -f $name, $to)
                try { $p.Kill() } catch { }
                Start-Sleep -Milliseconds 1500
                $rc = 'TIMEOUT'
                $killed += $name
            } else { try { $p.WaitForExit(); $rc = [string]$p.ExitCode } catch { $rc = 'done-norc' } }
        } catch {
            Say ("    RUN {0} EXCEPTION: {1}" -f $name, $_.ToString())
            $rc = 'EXC'
        }
        # stream both raw files into the timestamped log (post-hoc, order preserved per stream)
        foreach ($f in @($rawOut, $rawErr)) {
            if (Test-Path $f) {
                foreach ($l in [System.IO.File]::ReadLines($f)) { $swr.WriteLine(("[{0}] {1} | {2}" -f (Get-Date -Format 'HH:mm:ss'), $name, $l)) ; Write-Host ("  {0} | {1}" -f $name, $l) }
            }
        }
        $t1 = Get-Date
        Say ("=== RUN {0} END rc={1} elapsed={2:N1}s" -f $name, $rc, ($t1 - $t0).TotalSeconds)
        $escc = ($envstr -replace '"', "'")
        $aesc = ($argl   -replace '"', "'")
        ('{0},"{1}",{2},"{3}","{4}",{5},{6},{7}' -f $Tag, $name, $exe, $aesc, $escc, $t0.ToString('yyyy-MM-dd HH:mm:ss'), $t1.ToString('yyyy-MM-dd HH:mm:ss'), $rc) | Add-Content -Path $runsCsv
    }
} finally {
    try { Stop-Job $job -ErrorAction SilentlyContinue; Remove-Job $job -Force -ErrorAction SilentlyContinue } catch { }
    Start-Sleep -Seconds 2
    # Lock release must never be blocked by a reporting error: everything before it is guarded.
    try {
        $rows = @(Import-Csv $csv -ErrorAction SilentlyContinue)
        $dv = @($rows | Where-Object { $_.dedicated_MiB -ne '' } | ForEach-Object { [double]$_.dedicated_MiB })
        $sv = @($rows | Where-Object { $_.shared_MiB -ne '' }    | ForEach-Object { [double]$_.shared_MiB })
        $fv = @($rows | ForEach-Object { [double]$_.free_RAM_MiB })
        if ($rows.Count) {
            Say ("OBSERVED block peak: dedicated {0:N0} MiB, shared(spill) {1:N0} MiB, min free RAM {2:N0} MiB, {3} samples" -f `
                (($dv | Measure-Object -Maximum).Maximum), (($sv | Measure-Object -Maximum).Maximum), `
                (($fv | Measure-Object -Minimum).Minimum), $rows.Count)
        }
    } catch { Say ("peak summary failed: {0}" -f $_.ToString()) }
    try { $os1 = Get-CimInstance Win32_OperatingSystem
          Say ("after: freeRAM {0:N1} GiB" -f ($os1.FreePhysicalMemory / 1MB)) } catch { }
    if ($killed.Count) { Say ("KILLED/TIMEOUT runs: {0}" -f ($killed -join ',')) }
    if ($skipped.Count) { Say ("SKIPPED runs: {0}" -f ($skipped -join ',')) }
    foreach ($e in 'llama-bench.exe','llama-completion.exe','llama-perplexity.exe') {
        try {
            $p = Join-Path 'D:\Ai_Progs\llama.cpp\build-scratch\bin' $e
            if (Test-Path $p) { $h = (Get-FileHash $p -Algorithm SHA256).Hash.Substring(0,16); $fi = Get-Item $p
                Say ("BIN-END {0} sha256={1} size={2} mtime={3:yyyy-MM-dd HH:mm:ss}" -f $e, $h, $fi.Length, $fi.LastWriteTime) }
        } catch { }
    }
    try {
        if ((Test-Path $lock) -and ((Get-Content $lock -TotalCount 1) -eq $mine)) { Remove-Item $lock -Force; Say 'LOCK RELEASED' }
        else { Say ("LOCK NOT RELEASED (content changed: {0})" -f (Lock-State)) }
    } catch { Write-Host 'LOCK RELEASE FAILED' }
    $swr.Close()
}
