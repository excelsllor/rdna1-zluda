# lib.ps1 -- shared lock / CPU-gate / sampler / HTTP helpers for the qwen4 engine comparison.
# Owner: qwen4-engines.  Protocol: .rocmlibs\GPU_PROTOCOL.md (12-min lease, no renewal in place,
# release after each block).  Adapted from bench\qwen4_mtp\block.ps1 (same gate, same sampler).

$script:LOCK   = 'D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock'
$script:OWNER  = 'qwen4-engines'
$script:NPROC  = [Environment]::ProcessorCount

function Ts($m) { "[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $m }

function Cpu-Snap { $h = @{}; foreach ($p in Get-Process -ErrorAction SilentlyContinue) { if ($null -ne $p.CPU) { $h[$p.Id] = $p.CPU } }; return $h }
function Cpu-Busy([int]$sec) {
    $a = Cpu-Snap; Start-Sleep -Seconds $sec; $b = Cpu-Snap
    $tot = 0.0
    foreach ($k in $b.Keys) { if ($a.ContainsKey($k)) { $d = $b[$k] - $a[$k]; if ($d -gt 0) { $tot += $d } } }
    return [pscustomobject]@{ pct = (100 * $tot / ($sec * $script:NPROC)); cores = ($tot / $sec) }
}
function Builders {
    @(Get-Process -ErrorAction SilentlyContinue | Where-Object {
        $_.ProcessName -match '^(clang|hipcc|clang\+\+|clang-cl|ninja|cmake|ld\.lld|clang-linker-wrapper|lld-link|cl|link|msbuild|MSBuild|llvm-ar|llvm-lib|llvm-rc|rc|ml|ml64)$'
    }).Count
}
# foreign GPU processes: any benchmark / engine binary that is not ours
function ForeignGpuProcs([string[]]$mine = @()) {
    @(Get-Process -ErrorAction SilentlyContinue | Where-Object {
        $_.ProcessName -match '^(llama-bench|llama-perplexity|llama-completion|llama-server|llama-batched-bench|llama-cli|llama-speculative|llama-speculative-simple|test-backend-ops|test-backend-sched|strata-poly|qwen38|colibri|coli|deepseek_v4)$' -and ($mine -notcontains $_.Id)
    }).Count
}

function Lock-State { if (-not (Test-Path $script:LOCK)) { return 'FREE' }; return ((Get-Content $script:LOCK -TotalCount 1) -replace '\s+$', '') }
function Lock-IsStale($line) {
    # 2026-12-13: LOCK-RULES.md's long-block line is "<owner> long <HH:mm:ss> <ttl>", so the time
    # field is not always $p[1].  Without this, every long block read as stale and any agent using
    # this function would clobber a live lease -- exactly the failure LOCK-RULES.md exists to stop.
    $p = @($line -split '\s+' | Where-Object { $_ -ne '' })
    if ($p.Count -lt 3) { return $true }
    $i = 1
    if ($p.Count -ge 4 -and $p[1] -eq 'long') { $i = 2 }
    try { $t = [datetime]::ParseExact($p[$i], 'HH:mm:ss', $null) } catch { return $true }
    if ($p.Count -le ($i + 1)) { return $true }
    $ttl = 0; if (-not [int]::TryParse($p[$i + 1], [ref]$ttl)) { $ttl = 12 }
    $age = ((Get-Date) - $t).TotalMinutes
    if ($age -lt -1) { $age += 1440 }
    return ($age -gt $ttl)
}
function Lock-Release([string]$mine) {
    if ((Test-Path $script:LOCK) -and ((Get-Content $script:LOCK -TotalCount 1) -eq $mine)) { Remove-Item $script:LOCK -Force; return $true }
    return $false
}

# CPU gate: four consecutive 2-s probes under $MaxPct, no builders.
function Wait-CpuGate([int]$MaxPct = 20, [int]$MinConsecutive = 4, [int]$WaitMinutes = 25) {
    $deadline = (Get-Date).AddMinutes($WaitMinutes)
    $quiet = 0; $hist = @()
    while ((Get-Date) -lt $deadline) {
        $nb = Builders
        $busy = if ($nb -eq 0) { Cpu-Busy 2 } else { [pscustomobject]@{ pct = 999.0; cores = 999.0 } }
        $ok = ($busy.pct -lt $MaxPct -and $nb -eq 0)
        if ($ok) { $quiet++ } else { $quiet = 0 }
        $hist += [math]::Round($busy.pct, 1)
        Write-Host (Ts ("cpu gate: {0:N1}% of {1} logical cpus, builders {2}, {3}/{4} consecutive" -f $busy.pct, $script:NPROC, $nb, $quiet, $MinConsecutive))
        if ($quiet -ge $MinConsecutive) { return [pscustomobject]@{ ok = $true; pct = $busy.pct; hist = $hist } }
        Start-Sleep -Seconds 2
    }
    return [pscustomobject]@{ ok = $false; pct = $null; hist = $hist }
}

function Acquire-Lock([int]$LeaseMinutes = 12, [int]$WaitMinutes = 40, [int]$PollSeconds = 20, [string]$Owner = '', [switch]$SkipRecheck, [switch]$LongLine) {
    # owner name defaults to the shared one so existing callers keep their behaviour; callers
    # that want attribution pass -Owner. Creation is atomic (CreateNew), so a lock that appears
    # between the check and the write is never clobbered -- LOCK-RULES.md rule 2.
    if ($Owner -eq '') { $Owner = $script:OWNER }
    $mine = ''; $note = ''
    $deadline = (Get-Date).AddMinutes($WaitMinutes)
    while ((Get-Date) -lt $deadline) {
        $mine = if ($LongLine) { "$Owner long $((Get-Date).ToString('HH:mm:ss')) $LeaseMinutes" } else { "$Owner $((Get-Date).ToString('HH:mm:ss')) $LeaseMinutes" }
        $created = $false
        try {
            $fs = [System.IO.File]::Open($script:LOCK, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
            $b = [System.Text.Encoding]::ASCII.GetBytes($mine)
            $fs.Write($b, 0, $b.Length); $fs.Close()
            $created = $true
        } catch {
            # file exists -- only a stale lock may be taken, and never one that is live
            $line = Lock-State
            if (Lock-IsStale $line) {
                $note = "STALE-CLAIMED (was: $line)"
                try {
                    [System.IO.File]::WriteAllText($script:LOCK, $mine)
                    $created = $true
                } catch { $created = $false }
            }
        }
        if ($created) {
            Start-Sleep -Milliseconds 300
            if ((Lock-State) -eq $mine) { return [pscustomobject]@{ ok = $true; line = $mine; note = $note } }
            Write-Host (Ts ("lost lock race to {0}" -f (Lock-State)))
        }
        Write-Host (Ts ("lock busy ({0}) -- wait {1} s" -f (Lock-State), $PollSeconds))
        Start-Sleep -Seconds $PollSeconds
    }
    return [pscustomobject]@{ ok = $false; line = ''; note = $note }
}

# ---------------- sampler (3 s) ----------------
function Start-Sampler([string]$Csv, [int]$SampleSeconds = 3, [string]$ProcNamePattern = 'llama-server') {
    $job = Start-Job -ArgumentList $Csv, $SampleSeconds, $script:NPROC, $ProcNamePattern -ScriptBlock {
        param($csv, $sec, $nproc, $pat)
        "time,dedicated_MiB,shared_MiB,free_RAM_MiB,pagefile_MB,proc_WS_MiB,cpu_pct,other_cpu_pct" | Set-Content -Path $csv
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
                        if ($cur[$k].n -match $pat) { $bench += $d }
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
            $ws = ((Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match $pat }) | Measure-Object WorkingSet64 -Sum).Sum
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
    return $job
}

function Sampler-Summary([string]$Csv, $t0, $t1) {
    $rows = @(Import-Csv $Csv -ErrorAction SilentlyContinue)
    if (-not $rows.Count) { return $null }
    $win = @($rows | Where-Object { $_.time -ge $t0 -and $_.time -le $t1 })
    if (-not $win.Count) { $win = $rows }
    $d = @($win | Where-Object { $_.dedicated_MiB -ne '' } | ForEach-Object { [double]$_.dedicated_MiB })
    $s = @($win | Where-Object { $_.shared_MiB -ne '' } | ForEach-Object { [double]$_.shared_MiB })
    $o = @($win | Where-Object { $_.other_cpu_pct -ne '' } | ForEach-Object { [double]$_.other_cpu_pct })
    return [pscustomobject]@{
        n = $win.Count
        ded_peak = $(if ($d.Count) { ($d | Measure-Object -Maximum).Maximum } else { $null })
        shr_peak = $(if ($s.Count) { ($s | Measure-Object -Maximum).Maximum } else { $null })
        bg_max = $(if ($o.Count) { ($o | Measure-Object -Maximum).Maximum } else { $null })
        bg_mean = $(if ($o.Count) { ($o | Measure-Object -Average).Average } else { $null })
    }
}

# ---------------- HTTP ----------------
# Windows PowerShell 5.1: System.Net.Http is not loaded in a bare host, so stream with
# HttpWebRequest, which needs no extra assembly and supports ResponseHeadersRead behaviour.
function New-JsonRequest([string]$Url, [string]$Body) {
    $req = [System.Net.HttpWebRequest]::Create($Url)
    $req.Method = 'POST'
    $req.ContentType = 'application/json'
    $req.Accept = 'text/event-stream'
    $req.Timeout = 2700000
    $req.ReadWriteTimeout = 2700000
    $req.KeepAlive = $false
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($Body)
    $req.ContentLength = $bytes.Length
    $rs = $req.GetRequestStream()
    $rs.Write($bytes, 0, $bytes.Length)
    $rs.Close()
    return $req
}
function Wait-Health([string]$Base, [int]$TimeoutSec = 900, $Proc = $null) {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    while ($sw.Elapsed.TotalSeconds -lt $TimeoutSec) {
        if ($Proc -ne $null) { try { $Proc.Refresh(); if ($Proc.HasExited) { return $null } } catch { } }
        try {
            $r = Invoke-WebRequest -Uri "$Base/health" -UseBasicParsing -TimeoutSec 3 -ErrorAction Stop
            if ($r.StatusCode -eq 200) { return $sw.Elapsed.TotalSeconds }
        } catch {
            # llama-server answers /health with 503 while loading
            if ($_.Exception.Response -ne $null -and [int]$_.Exception.Response.StatusCode -eq 503) { }
        }
        Start-Sleep -Milliseconds 500
    }
    return $null
}

# Stream one /completion request; return per-token arrival times and the engine's own timings.
function Invoke-Completion([string]$Base, [string]$Prompt, [int]$NPredict, [string]$OutRaw) {
    try {
        return (Invoke-CompletionStream -Base $Base -Prompt $Prompt -NPredict $NPredict -OutRaw $OutRaw)
    } catch {
        Write-Host (Ts ("  streaming request failed ({0}); retrying non-streaming" -f $_.Exception.Message))
        return (Invoke-CompletionPlain -Base $Base -Prompt $Prompt -NPredict $NPredict -OutRaw $OutRaw)
    }
}

function Invoke-CompletionPlain([string]$Base, [string]$Prompt, [int]$NPredict, [string]$OutRaw) {
    $body = @{
        prompt = $Prompt; n_predict = $NPredict; temperature = 0.0; top_k = 1; top_p = 1.0;
        seed = 1234; cache_prompt = $false; stream = $false; n_keep = 0
    } | ConvertTo-Json -Compress -Depth 5
    $req = New-JsonRequest -Url "$Base/completion" -Body $body
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $resp = $req.GetResponse()
    $sr = New-Object System.IO.StreamReader($resp.GetResponseStream())
    $txt = $sr.ReadToEnd()
    $total = $sw.Elapsed.TotalMilliseconds
    $sr.Dispose(); $resp.Close()
    if ($OutRaw -ne '') { $txt | Set-Content -Path $OutRaw -Encoding utf8 }
    $j = $txt | ConvertFrom-Json
    $tm = New-Object System.Collections.ArrayList
    if ($null -ne $j.timings) { [void]$tm.Add($j.timings) }
    return [pscustomobject]@{
        n_chunks = $j.tokens_predicted
        arrivals = @()
        timings = $tm
        text = $j.content
        ttft_ms = $(if ($null -ne $j.timings) { $j.timings.prompt_ms } else { $null })
        total_ms = $total
    }
}

function Invoke-CompletionStream([string]$Base, [string]$Prompt, [int]$NPredict, [string]$OutRaw) {
    $body = @{
        prompt = $Prompt; n_predict = $NPredict; temperature = 0.0; top_k = 1; top_p = 1.0;
        seed = 1234; cache_prompt = $false; stream = $true; timings_per_token = $true; n_keep = 0
    } | ConvertTo-Json -Compress -Depth 5
    $req = New-JsonRequest -Url "$Base/completion" -Body $body
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $resp = $req.GetResponse()
    $stream = $resp.GetResponseStream()
    $reader = New-Object System.IO.StreamReader($stream)
    $arrivals = New-Object System.Collections.ArrayList   # elapsed ms at each content chunk
    $timings = New-Object System.Collections.ArrayList     # engine timings object per chunk
    $text = New-Object System.Text.StringBuilder
    $raw = New-Object System.Text.StringBuilder
    $ttft = $null
    while ($true) {
        $line = $reader.ReadLine()
        if ($null -eq $line) { break }
        [void]$raw.AppendLine($line)
        if (-not $line.StartsWith('data:')) { continue }
        $payload = $line.Substring(5).Trim()
        if ($payload -eq '[DONE]') { break }
        try { $j = $payload | ConvertFrom-Json } catch { continue }
        if ($null -ne $j.content -and $j.content.Length -gt 0) {
            [void]$text.Append($j.content)
            [void]$arrivals.Add($sw.Elapsed.TotalMilliseconds)
            if ($null -eq $ttft) { $ttft = $sw.Elapsed.TotalMilliseconds }
        }
        if ($null -ne $j.timings) { [void]$timings.Add($j.timings) }
        if ($j.stop -eq $true) { break }
    }
    $total = $sw.Elapsed.TotalMilliseconds
    $reader.Dispose(); $stream.Dispose(); $resp.Close()
    if ($OutRaw -ne '') { $raw.ToString() | Set-Content -Path $OutRaw -Encoding utf8 }
    return [pscustomobject]@{
        n_chunks = $arrivals.Count
        arrivals = $arrivals
        timings = $timings
        text = $text.ToString()
        ttft_ms = $ttft
        total_ms = $total
    }
}

function Get-TextHash([string]$s) {
    if ([string]::IsNullOrEmpty($s)) { return '' }
    $sha = [System.Security.Cryptography.SHA256]::Create()
    $h = $sha.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($s))
    return ([System.BitConverter]::ToString($h) -replace '-', '').Substring(0, 16)
}
