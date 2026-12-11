# run-colibri2.ps1 -- one atomic GPU lock block for colibri (qwen38 engine) on Qwen4-35B-A3B.
# `coli bench` refuses this family, so the unit is `coli serve` + one POST /v1/completions.
# The engine's own numbers come from GET /profile (per-turn: wall_s, prompt_tokens,
# completion_tokens, phase timings) plus GET /health "live" (read_s = engine's own time to the
# first token, i.e. prompt processing). Client-side SSE arrivals are only a cross-check.
# Protocol: .rocmlibs\GPU_PROTOCOL.md + LOCK-RULES.md. Atomic CreateNew lock, 12 min lease.
param(
    [Parameter(Mandatory=$true)][string]$Tag,
    [Parameter(Mandatory=$true)][string]$ModelDir,
    [int]$Ctx = 4096,
    [int]$MaxTokens = 128,
    [int]$LeaseMinutes = 12,
    [int]$WaitMinutes = 20,
    [string]$HostPool = 'auto',      # auto | 1 | 0  -> COLI_VK_HOST_POOL_IMPORT
    [string[]]$ServeExtra = @()
)
$ErrorActionPreference = 'Continue'
$root = 'D:\Ai_Progs\Zluda\bench\qwen4_engines'
$LOCK = 'D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock'
$OWNER = 'engines-external'
$NPROC = [Environment]::ProcessorCount
function Ts($m) { "[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $m }
$log  = Join-Path $root ("logs\{0}.log" -f $Tag)
$csv  = Join-Path $root ("logs\{0}.sampler.csv" -f $Tag)
$odir = Join-Path $root ("logs\{0}" -f $Tag)
New-Item -ItemType Directory -Force -Path (Join-Path $root 'logs'), $odir | Out-Null
Set-Content -Path $log -Value (Ts "block $Tag start") -Encoding utf8
function Say($m) { $l = Ts $m; Write-Host $l; Add-Content -Path $log -Value $l -Encoding utf8; return $l }

function Test-PortOpen([int]$Port) {
    $c = New-Object System.Net.Sockets.TcpClient
    try { $iar = $c.BeginConnect('127.0.0.1', $Port, $null, $null); if ($iar.AsyncWaitHandle.WaitOne(400)) { $c.EndConnect($iar); return $true }; return $false }
    catch { return $false } finally { $c.Close() }
}
function Stop-Colibri {
    Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
        $_.Name -match '^(qwen38|colibri|qwen36|glm53)\.exe$' -or ($_.Name -match '^python' -and $_.CommandLine -match 'coli\s+serve')
    } | ForEach-Object {
        try { Stop-Process -Id $_.ProcessId -Force -ErrorAction Stop; Write-Host (Ts ("  killed {0} pid {1}" -f $_.Name, $_.ProcessId)) } catch {}
    }
}
function Wait-Gone([int]$TimeoutSec = 90) {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    while ($sw.Elapsed.TotalSeconds -lt $TimeoutSec) {
        $n = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match '^(qwen38|colibri)$' }).Count
        if ($n -eq 0) { return $true }; Start-Sleep -Milliseconds 500
    }
    return $false
}

# ---- atomic lock -------------------------------------------------------------------------
$mine = "$OWNER $((Get-Date).ToString('HH:mm:ss')) $LeaseMinutes"
$note = ''
$deadline = (Get-Date).AddMinutes($WaitMinutes)
$got = $false
while ((Get-Date) -lt $deadline) {
    $mine = "$OWNER $((Get-Date).ToString('HH:mm:ss')) $LeaseMinutes"
    $try = $false
    if (-not (Test-Path $LOCK)) { $try = $true }
    else {
        $line = (Get-Content $LOCK -TotalCount 1)
        $p = $line -split '\s+'
        $stale = $true
        if ($p.Count -ge 3) {
            try {
                $t = [datetime]::ParseExact($p[1], 'HH:mm:ss', $null)
                $ttl = 12; [void][int]::TryParse($p[2], [ref]$ttl)
                $age = ((Get-Date) - $t).TotalMinutes
                if ($age -lt -1) { $age += 1440 }
                $stale = ($age -gt $ttl)
            } catch { $stale = $true }
        }
        if ($stale) { $note = "STALE-CLAIMED (was: $line)"; $try = $true }
    }
    if ($try) {
        try {
            $fs = [System.IO.File]::Open($LOCK, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
            $b = [System.Text.Encoding]::ASCII.GetBytes($mine)
            $fs.Write($b, 0, $b.Length); $fs.Flush(); $fs.Close()
            Start-Sleep -Milliseconds 300
            if ((Get-Content $LOCK -TotalCount 1) -eq $mine) { $got = $true } else { Write-Host (Ts "lost lock race") }
        } catch {
            if ($note -ne '') { Remove-Item $LOCK -Force -ErrorAction SilentlyContinue; continue }
        }
    }
    if ($got) { break }
    Write-Host (Ts ("lock busy ({0}) -- wait 15 s" -f (Get-Content $LOCK -TotalCount 1 -ErrorAction SilentlyContinue)))
    Start-Sleep -Seconds 15
}
if (-not $got) { Write-Host 'ABORT: no lock'; exit 9 }

$blockStart = Get-Date
$results = @()
$samplerJob = $null
$monitorJob = $null
try {
    [void](Say ("LOCK ACQUIRED: '{0}' {1}" -f $mine, $note))
    $os0 = Get-CimInstance Win32_OperatingSystem
    [void](Say ("before: freeRAM {0:N1} GiB / {1:N1} GiB, NPROC {2}" -f ($os0.FreePhysicalMemory/1MB), ($os0.TotalVisibleMemorySize/1MB), $NPROC))

    $samplerJob = Start-Job -ArgumentList $csv, $NPROC -ScriptBlock {
        param($csv, $nproc)
        "time,dedicated_MiB,shared_MiB,free_RAM_MiB,proc_WS_MiB,other_cpu_pct" | Set-Content -Path $csv
        function Snap { $h=@{}; foreach ($p in Get-Process -ErrorAction SilentlyContinue) { $c=$null; try { $c=$p.CPU } catch {}; if ($null -ne $c) { $h[$p.Id]=[pscustomobject]@{n=$p.ProcessName;c=$c} } }; return $h }
        $prev = Snap
        while ($true) {
            Start-Sleep -Seconds 3
            $cur = Snap; $tot=0.0; $bench=0.0
            foreach ($k in $cur.Keys) { if ($prev.ContainsKey($k)) { $d=$cur[$k].c-$prev[$k].c; if ($d -gt 0) { $tot+=$d; if ($cur[$k].n -match 'strata-poly|qwen38') { $bench+=$d } } } }
            $other = 100*($tot-$bench)/(3*$nproc); if ($other -lt 0) { $other=0 }
            $prev=$cur
            $ded=$null; $shr=$null
            try { $g = Get-Counter -Counter @('\GPU Adapter Memory(*)\Dedicated Usage','\GPU Adapter Memory(*)\Shared Usage') -ErrorAction Stop
                  $ded = ($g.CounterSamples | Where-Object { $_.Path -like '*dedicated*' } | Measure-Object CookedValue -Sum).Sum
                  $shr = ($g.CounterSamples | Where-Object { $_.Path -like '*shared*' } | Measure-Object CookedValue -Sum).Sum } catch {}
            $free = (Get-CimInstance Win32_OperatingSystem -Property FreePhysicalMemory -ErrorAction SilentlyContinue).FreePhysicalMemory
            $ws = ((Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match 'strata-poly|qwen38' }) | Measure-Object WorkingSet64 -Sum).Sum
            $a = @((Get-Date -Format 'HH:mm:ss'),
                   $(if ($null -ne $ded) { [math]::Round($ded/1MB) } else { '' }),
                   $(if ($null -ne $shr) { [math]::Round($shr/1MB) } else { '' }),
                   [math]::Round($free/1KB), [math]::Round($ws/1MB), [math]::Round($other,1))
            ($a -join ',') | Add-Content -Path $csv
        }
    }
    Start-Sleep -Seconds 2

    $PROMPT = [System.IO.File]::ReadAllText((Join-Path $root 'prompt.txt'))
    $port = 8700 + (Get-Random -Minimum 0 -Maximum 180)
    if (Test-PortOpen $port) { throw "port $port open before start -- refusing" }
    $serveLog = Join-Path $odir ("{0}.serve.log" -f $Tag)
    $serveErr = Join-Path $odir ("{0}.serve.err.log" -f $Tag)
    $healthCsv = Join-Path $odir ("{0}.live.csv" -f $Tag)

    $attempts = @()
    if ($HostPool -eq 'auto') { $attempts = @(@{hp='1';label='hostpool-default'}, @{hp='0';label='hostpool-import-off'}) }
    elseif ($HostPool -eq '0') { $attempts = @(@{hp='0';label='hostpool-import-off'}) }
    else { $attempts = @(@{hp='1';label='hostpool-default'}) }

    $ready = $false; $load = $null; $mid = $null; $usedHp = $null; $serveProc = $null
    foreach ($at in $attempts) {
        if (((Get-Date) - $blockStart).TotalMinutes -gt 6.0) { [void](Say 'BLOCK TIME LIMIT (6 min before load) -- stopping'); break }
        Stop-Colibri; [void](Wait-Gone 60); Start-Sleep -Seconds 2
        Set-Item -Path Env:COLI_VULKAN -Value '1'
        Set-Item -Path Env:COLI_PREFIX_STORE -Value '0'
        Set-Item -Path Env:COLI_VK_HOST_POOL_IMPORT -Value $at.hp
        $argv = @('D:\Ai_Progs\colibri\coli','serve','--model',$ModelDir,'--ctx',"$Ctx",'--port',"$port")
        if ($ServeExtra.Count) { $argv += $ServeExtra }
        [void](Say ("ATTEMPT {0}: COLI_VULKAN=1 COLI_PREFIX_STORE=0 COLI_VK_HOST_POOL_IMPORT={1}" -f $at.label, $at.hp))
        [void](Say ("  CMD: py -3 {0}  (cwd D:\Ai_Progs\colibri)" -f ($argv -join ' ')))
        $t0 = Get-Date
        $serveProc = Start-Process -FilePath 'py' -ArgumentList (@('-3') + $argv) -WorkingDirectory 'D:\Ai_Progs\colibri' -PassThru `
                      -RedirectStandardOutput $serveLog -RedirectStandardError $serveErr -WindowStyle Hidden
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        while ($sw.Elapsed.TotalSeconds -lt 900) {
            Start-Sleep -Milliseconds 500
            if ($serveProc.HasExited) { break }
            if (Test-PortOpen $port) {
                try { $r = Invoke-WebRequest -Uri "http://127.0.0.1:$port/v1/models" -UseBasicParsing -TimeoutSec 3 -ErrorAction Stop
                      if ($r.StatusCode -eq 200) {
                          $load = ((Get-Date) - $t0).TotalSeconds
                          $mid = (@(($r.Content | ConvertFrom-Json).data))[0].id
                          $ready = $true; $usedHp = $at.hp
                          break
                      } } catch { }
            }
        }
        if ($ready) { [void](Say ("  READY: load {0:N2} s, model id '{1}'" -f $load, $mid)); break }
        [void](Say ("  ATTEMPT FAILED after {0:N1} s (exit {1})" -f ((Get-Date)-$t0).TotalSeconds, $(if ($serveProc.HasExited) { $serveProc.ExitCode } else { 'still running' })))
        foreach ($f in @($serveErr, $serveLog)) {
            if (Test-Path $f) { foreach ($l in @(Get-Content $f -Tail 25 -ErrorAction SilentlyContinue)) { Add-Content -Path $log -Value (Ts ("  | " + $l)) -Encoding utf8 } }
        }
        Stop-Colibri; [void](Wait-Gone 60)
        Start-Sleep -Seconds 3
    }
    if (-not $ready) { [void](Say 'COLIBRI COULD NOT BE BROUGHT UP'); throw 'serve not ready' }

    # ---- live monitor: the engine's own read_s / tok_s during the turn ----
    if (Test-Path $healthCsv) { Remove-Item $healthCsv -Force }
    $monitorJob = Start-Job -ArgumentList $port, $healthCsv -ScriptBlock {
        param($port, $out)
        "t,state,elapsed_s,read_s,prompt_tokens,tokens,forwards,tok_s,tok_s_now" | Set-Content -Path $out
        while ($true) {
            try {
                $r = Invoke-WebRequest -Uri ("http://127.0.0.1:{0}/health" -f $port) -UseBasicParsing -TimeoutSec 3 -ErrorAction Stop
                $j = $r.Content | ConvertFrom-Json
                foreach ($lv in @($j.live)) {
                    @((Get-Date -Format 'HH:mm:ss.fff'), $lv.state, $lv.elapsed_s, $lv.read_s, $lv.prompt_tokens, $lv.tokens, $lv.forwards, $lv.tok_s, $lv.tok_s_now) -join ',' | Add-Content -Path $out
                }
            } catch { }
            Start-Sleep -Milliseconds 250
        }
    }
    Start-Sleep -Seconds 1

    # ---- one measured request ----
    $base = "http://127.0.0.1:$port"
    $body = @{ model = $mid; prompt = $PROMPT; max_tokens = $MaxTokens; temperature = 0.0; top_p = 1.0; stream = $true } | ConvertTo-Json -Compress -Depth 5
    $req = [System.Net.HttpWebRequest]::Create("$base/v1/completions")
    $req.Method = 'POST'; $req.ContentType = 'application/json'; $req.Accept = 'text/event-stream'
    $req.Timeout = 1800000; $req.ReadWriteTimeout = 1800000; $req.KeepAlive = $false
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($body)
    $req.ContentLength = $bytes.Length
    $rs = $req.GetRequestStream(); $rs.Write($bytes, 0, $bytes.Length); $rs.Close()
    [void](Say ("REQUEST: POST /v1/completions model='{0}' max_tokens={1} stream=true temp=0" -f $mid, $MaxTokens))
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $resp = $req.GetResponse()
    $sr = New-Object System.IO.StreamReader($resp.GetResponseStream())
    $arr = New-Object System.Collections.ArrayList
    $txt = New-Object System.Text.StringBuilder
    $raw = New-Object System.Text.StringBuilder
    $ttft = $null
    while ($true) {
        $line = $sr.ReadLine(); if ($null -eq $line) { break }
        [void]$raw.AppendLine($line)
        if (-not $line.StartsWith('data:')) { continue }
        $p = $line.Substring(5).Trim(); if ($p -eq '[DONE]') { break }
        try { $j = $p | ConvertFrom-Json } catch { continue }
        $c = $null
        if ($null -ne $j.choices -and $j.choices.Count -gt 0) { $c = $j.choices[0].text }
        if ($null -ne $c -and $c.Length -gt 0) { [void]$txt.Append($c); [void]$arr.Add($sw.Elapsed.TotalMilliseconds); if ($null -eq $ttft) { $ttft = $sw.Elapsed.TotalMilliseconds } }
    }
    $total = $sw.Elapsed.TotalMilliseconds
    $sr.Dispose(); $resp.Close()
    $raw.ToString() | Set-Content -Path (Join-Path $odir ("{0}.sse.txt" -f $Tag)) -Encoding utf8
    $t1 = Get-Date
    $wall = ((Get-Date) - $t0).TotalSeconds
    [void](Say ("  CLIENT: {0} content chunks, ttft {1:N0} ms, stream end {2:N0} ms, wall from process start {3:N1} s" -f $arr.Count, $ttft, $total, $wall))
    Start-Sleep -Seconds 1
    Stop-Job $monitorJob -ErrorAction SilentlyContinue; Remove-Job $monitorJob -Force -ErrorAction SilentlyContinue; $monitorJob = $null

    # ---- the engine's own turn record ----
    $prof = $null; $health = $null
    try { $prof = (Invoke-WebRequest -Uri "$base/profile" -UseBasicParsing -TimeoutSec 10).Content | ConvertFrom-Json } catch { }
    try { $health = (Invoke-WebRequest -Uri "$base/health" -UseBasicParsing -TimeoutSec 10).Content | ConvertFrom-Json } catch { }
    $turn = $null
    if ($prof -and @($prof.turns).Count) { $turn = @($prof.turns)[-1] }
    if ($turn) { [void](Say ("  ENGINE /profile turn: wall_s {0}, prompt_tokens {1}, completion_tokens {2}, forwards {3}, expert_disk_s {4}, expert_wait_s {5}, expert_matmul_s {6}, attention_s {7}, lm_head_s {8}" -f $turn.wall_s, $turn.prompt_tokens, $turn.completion_tokens, $turn.forwards, $turn.expert_disk_s, $turn.expert_wait_s, $turn.expert_matmul_s, $turn.attention_s, $turn.lm_head_s)) }
    else { [void](Say '  ENGINE /profile: no turn recorded') }

    $readS = $null
    if (Test-Path $healthCsv) {
        $lv = @(Import-Csv $healthCsv -ErrorAction SilentlyContinue)
        $w = @($lv | Where-Object { $_.state -eq 'writing' })
        if ($w.Count) {
            $readS = ($w | ForEach-Object { [double]$_.read_s } | Measure-Object -Maximum).Maximum
            $last = $w[-1]
            [void](Say ("  ENGINE /health live: read_s {0:N3} s to first token, {1} snapshots while writing, tok_s_now last {2}" -f $readS, $w.Count, $last.tok_s_now))
        } else { [void](Say ("  ENGINE /health live: only {0} snapshots, no writing state" -f $lv.Count)) }
    }

    $pt = $(if ($turn) { [int]$turn.prompt_tokens } else { $null })
    $ct = $(if ($turn) { [int]$turn.completion_tokens } else { $null })
    $pp = $null; $tg = $null; $tgChunks = $null
    if ($null -ne $readS -and $readS -gt 0 -and $null -ne $pt) { $pp = $pt / $readS }
    if ($null -ne $turn -and $null -ne $readS -and ([double]$turn.wall_s - $readS) -gt 0 -and $null -ne $ct) {
        $tg = ($ct - 1) / ([double]$turn.wall_s - $readS)     # engine's own wall minus its own read time
    }
    if ($arr.Count -gt 40) { $a = 32; $b = $arr.Count - 1; $tgChunks = ($b - $a) / (($arr[$b] - $arr[$a]) / 1000.0) }
    [void](Say ("  DERIVED: pp {0} tok/s (prompt {1} / read_s {2}) ; tg {3} tok/s ; chunk-steady {4} tok/s" -f `
        $(if ($pp) { '{0:N1}' -f $pp } else { 'n/a' }), $pt, $readS, $(if ($tg) { '{0:N2}' -f $tg } else { 'n/a' }), $(if ($tgChunks) { '{0:N2}' -f $tgChunks } else { 'n/a' })))
    [void](Say ("  WALL process start -> request end = {0:N1} s ; output: {1}" -f $wall, ($txt.ToString().Substring(0, [math]::Min(110, $txt.ToString().Length)) -replace '\s+', ' ')))
    foreach ($l in @(Get-Content $serveErr -Tail 40 -ErrorAction SilentlyContinue) + @(Get-Content $serveLog -Tail 40 -ErrorAction SilentlyContinue)) {
        if ($l -match '\[VK\]|tier|STAT|LOAD|budget|host pool|Vulkan') { Add-Content -Path $log -Value (Ts ("  | " + $l)) -Encoding utf8 }
    }
    $results += [pscustomobject]@{ variant='base'; ctx=$Ctx; ok=$true; port=$port; model_id=$mid; host_pool=$usedHp; load=$load; wall=$wall; ttft_ms=$ttft; prompt_n=$pt; pp=$pp; tg=$tg; tg_chunks=$tgChunks; gen=$ct; turn=$turn }
} catch {
    [void](Say ("EXCEPTION: {0}" -f $_.ToString()))
} finally {
    Stop-Colibri
    Start-Sleep -Seconds 3
    if ($monitorJob) { Stop-Job $monitorJob -ErrorAction SilentlyContinue; Remove-Job $monitorJob -Force -ErrorAction SilentlyContinue }
    if ($samplerJob) { Stop-Job $samplerJob -ErrorAction SilentlyContinue; Remove-Job $samplerJob -Force -ErrorAction SilentlyContinue }
    $rows = @(Import-Csv $csv -ErrorAction SilentlyContinue)
    if ($rows.Count) {
        $d = @($rows | Where-Object { $_.dedicated_MiB -ne '' } | ForEach-Object { [double]$_.dedicated_MiB })
        $s = @($rows | Where-Object { $_.shared_MiB -ne '' } | ForEach-Object { [double]$_.shared_MiB })
        $o = @($rows | Where-Object { $_.other_cpu_pct -ne '' } | ForEach-Object { [double]$_.other_cpu_pct })
        [void](Say ("OBSERVED (block): VRAM dedicated peak {0} MiB, WDDM shared peak {1} MiB, bg CPU max {2:N1}% mean {3:N1}% ({4} samples)" -f `
            $(if($d.Count){($d|Measure-Object -Maximum).Maximum}else{'n/a'}), `
            $(if($s.Count){($s|Measure-Object -Maximum).Maximum}else{'n/a'}), `
            $(if($o.Count){($o|Measure-Object -Maximum).Maximum}else{0}), `
            $(if($o.Count){($o|Measure-Object -Average).Average}else{0}), $rows.Count))
    }
    $results | ConvertTo-Json -Depth 8 | Set-Content (Join-Path $root ("logs\{0}.result.json" -f $Tag)) -Encoding utf8
    if ((Test-Path $LOCK) -and ((Get-Content $LOCK -TotalCount 1) -eq $mine)) { Remove-Item $LOCK -Force; [void](Say 'LOCK RELEASED') }
    else { [void](Say ("LOCK NOT RELEASED (content: {0})" -f (Get-Content $LOCK -TotalCount 1 -ErrorAction SilentlyContinue))) }
}
foreach ($r in $results) { Write-Host ("{0}: load={1} model={2} pp={3} tg={4} gen={5} wall={6}" -f $Tag,$r.load,$r.model_id,$r.pp,$r.tg,$r.gen,$r.wall) }
