# probe-colibri2.ps1 -- start colibri once under the lock, find a request shape that the
# gateway accepts, then measure with it. Prints the exact 400 body for every shape it rejects.
param(
    [Parameter(Mandatory=$true)][string]$Tag,
    [Parameter(Mandatory=$true)][string]$ModelDir,
    [int]$Ctx = 4096,
    [int]$MaxTokens = 128,
    [int]$LeaseMinutes = 12,
    [int]$WaitMinutes = 20,
    [string]$HostPool = '1',
    [string]$Mtp = '0',
    [string]$ExtraEnv = ''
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
        $_.Name -match '^(qwen38|colibri)\.exe$' -or ($_.Name -match '^python' -and $_.CommandLine -match 'coli\s+serve')
    } | ForEach-Object { try { Stop-Process -Id $_.ProcessId -Force -ErrorAction Stop } catch {} }
}
function Wait-Gone([int]$TimeoutSec = 90) {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    while ($sw.Elapsed.TotalSeconds -lt $TimeoutSec) {
        if (@(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match '^(qwen38|colibri)$' }).Count -eq 0) { return $true }
        Start-Sleep -Milliseconds 500
    }
    return $false
}
# POST, holding the status and the response body even on 4xx/5xx
function Post-Json([string]$Url, [string]$Body, [int]$TimeoutMs = 1800000) {
    $req = [System.Net.HttpWebRequest]::Create($Url)
    $req.Method = 'POST'; $req.ContentType = 'application/json'; $req.Accept = 'text/event-stream'
    $req.Timeout = $TimeoutMs; $req.ReadWriteTimeout = $TimeoutMs; $req.KeepAlive = $false
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($Body)
    $req.ContentLength = $bytes.Length
    $rs = $req.GetRequestStream(); $rs.Write($bytes, 0, $bytes.Length); $rs.Close()
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    try {
        $resp = $req.GetResponse()
        $status = [int]$resp.StatusCode
        $sr = New-Object System.IO.StreamReader($resp.GetResponseStream())
    } catch [System.Net.WebException] {
        $r = $_.Exception.Response
        if ($null -eq $r) { return [pscustomobject]@{ status = -1; body = $_.Exception.Message; chunks = @(); text = ''; ttft = $null; total_ms = 0 } }
        $status = [int]$r.StatusCode
        $sr = New-Object System.IO.StreamReader($r.GetResponseStream())
        $txt = $sr.ReadToEnd(); $sr.Dispose(); $r.Close()
        return [pscustomobject]@{ status = $status; body = $txt; chunks = @(); text = ''; ttft = $null; total_ms = $sw.Elapsed.TotalMilliseconds }
    }
    $arr = New-Object System.Collections.ArrayList
    $txt2 = New-Object System.Text.StringBuilder
    $raw = New-Object System.Text.StringBuilder
    $ttft = $null
    while ($true) {
        $line = $sr.ReadLine(); if ($null -eq $line) { break }
        [void]$raw.AppendLine($line)
        if (-not $line.StartsWith('data:')) { continue }
        $p = $line.Substring(5).Trim(); if ($p -eq '[DONE]') { break }
        try { $j = $p | ConvertFrom-Json } catch { continue }
        $c = $null
        if ($null -ne $j.choices -and $j.choices.Count -gt 0) { $c = $j.choices[0].text; if ($null -eq $c) { $c = $j.choices[0].delta.content } }
        if ($null -ne $c -and $c.Length -gt 0) { [void]$txt2.Append($c); [void]$arr.Add($sw.Elapsed.TotalMilliseconds); if ($null -eq $ttft) { $ttft = $sw.Elapsed.TotalMilliseconds } }
    }
    $total = $sw.Elapsed.TotalMilliseconds
    $sr.Dispose(); $resp.Close()
    return [pscustomobject]@{ status = $status; body = $(if ($arr.Count) { '' } else { $raw.ToString() }); chunks = @($arr); text = $txt2.ToString(); ttft = $ttft; total_ms = $total }
}

# ---- atomic lock ----
$mine = "$OWNER $((Get-Date).ToString('HH:mm:ss')) $LeaseMinutes"
$note = ''; $deadline = (Get-Date).AddMinutes($WaitMinutes); $got = $false
while ((Get-Date) -lt $deadline) {
    $mine = "$OWNER $((Get-Date).ToString('HH:mm:ss')) $LeaseMinutes"
    $try = $false
    if (-not (Test-Path $LOCK)) { $try = $true }
    else {
        $line = (Get-Content $LOCK -TotalCount 1); $p = $line -split '\s+'; $stale = $true
        if ($p.Count -ge 3) {
            try { $t = [datetime]::ParseExact($p[1], 'HH:mm:ss', $null); $ttl = 12; [void][int]::TryParse($p[2], [ref]$ttl)
                  $age = ((Get-Date) - $t).TotalMinutes; if ($age -lt -1) { $age += 1440 }; $stale = ($age -gt $ttl) } catch { $stale = $true }
        }
        if ($stale) { $note = "STALE-CLAIMED (was: $line)"; $try = $true }
    }
    if ($try) {
        try { $fs = [System.IO.File]::Open($LOCK, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
              $b = [System.Text.Encoding]::ASCII.GetBytes($mine); $fs.Write($b, 0, $b.Length); $fs.Flush(); $fs.Close()
              Start-Sleep -Milliseconds 300
              if ((Get-Content $LOCK -TotalCount 1) -eq $mine) { $got = $true } }
        catch { if ($note -ne '') { Remove-Item $LOCK -Force -ErrorAction SilentlyContinue; continue } }
    }
    if ($got) { break }
    Write-Host (Ts ("lock busy ({0}) -- wait 15 s" -f (Get-Content $LOCK -TotalCount 1 -ErrorAction SilentlyContinue)))
    Start-Sleep -Seconds 15
}
if (-not $got) { Write-Host 'ABORT: no lock'; exit 9 }

$blockStart = Get-Date
$samplerJob = $null
try {
    [void](Say ("LOCK ACQUIRED: '{0}' {1}" -f $mine, $note))
    $os0 = Get-CimInstance Win32_OperatingSystem
    [void](Say ("before: freeRAM {0:N1} GiB / {1:N1} GiB" -f ($os0.FreePhysicalMemory/1MB), ($os0.TotalVisibleMemorySize/1MB)))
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
            $a = @((Get-Date -Format 'HH:mm:ss'), $(if ($null -ne $ded) { [math]::Round($ded/1MB) } else { '' }),
                   $(if ($null -ne $shr) { [math]::Round($shr/1MB) } else { '' }), [math]::Round($free/1KB), [math]::Round($ws/1MB), [math]::Round($other,1))
            ($a -join ',') | Add-Content -Path $csv
        }
    }
    Start-Sleep -Seconds 2

    Stop-Colibri; [void](Wait-Gone 60); Start-Sleep -Seconds 2
    # colibri's Vulkan tier wants ~12.5 GiB of system RAM for its host pool; on 2026-12-10 it
    # fail-fasted 0xC0000409 when only 1.21 GiB was left for the state it allocates later.
    # Wait for the RAM rather than start into a box someone else still owns.
    $ramSw = [System.Diagnostics.Stopwatch]::StartNew()
    while ($ramSw.Elapsed.TotalSeconds -lt 300) {
        $freeGiB = (Get-CimInstance Win32_OperatingSystem -Property FreePhysicalMemory -ErrorAction SilentlyContinue).FreePhysicalMemory / 1MB
        if ($freeGiB -ge 16.0) { break }
        Start-Sleep -Seconds 5
    }
    $freeGiB = (Get-CimInstance Win32_OperatingSystem -Property FreePhysicalMemory -ErrorAction SilentlyContinue).FreePhysicalMemory / 1MB
    [void](Say ("RAM gate: {0:N1} GiB free after {1:N0} s" -f $freeGiB, $ramSw.Elapsed.TotalSeconds))
    Set-Item -Path Env:COLI_VULKAN -Value '1'
    Set-Item -Path Env:COLI_PREFIX_STORE -Value '0'
    Set-Item -Path Env:COLI_VK_HOST_POOL_IMPORT -Value $HostPool
    Set-Item -Path Env:Q38_MTP -Value $Mtp
    Set-Item -Path Env:Q38_MTP_DRAFTS -Value '3'
    if ($ExtraEnv -ne '') { foreach ($kv in ($ExtraEnv -split ';')) { $p2 = $kv -split '=', 2; if ($p2.Count -eq 2) { Set-Item -Path ("Env:" + $p2[0]) -Value $p2[1] } } }
    $port = 8700 + (Get-Random -Minimum 0 -Maximum 180)
    if (Test-PortOpen $port) { throw "port $port open before start" }
    $serveLog = Join-Path $odir ("{0}.serve.log" -f $Tag)
    $serveErr = Join-Path $odir ("{0}.serve.err.log" -f $Tag)
    $argv = @('D:\Ai_Progs\colibri\coli','serve','--model',$ModelDir,'--ctx',"$Ctx",'--port',"$port")
    [void](Say ("CMD: COLI_VULKAN=1 COLI_PREFIX_STORE=0 COLI_VK_HOST_POOL_IMPORT={0} Q38_MTP={1} py -3 {2}" -f $HostPool, $Mtp, ($argv -join ' ')))
    $t0 = Get-Date
    $p = Start-Process -FilePath 'py' -ArgumentList (@('-3') + $argv) -WorkingDirectory 'D:\Ai_Progs\colibri' -PassThru `
         -RedirectStandardOutput $serveLog -RedirectStandardError $serveErr -WindowStyle Hidden
    $ready = $false; $load = $null; $mid = $null
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    while ($sw.Elapsed.TotalSeconds -lt 600) {
        Start-Sleep -Milliseconds 500
        if ($p.HasExited) { break }
        if (Test-PortOpen $port) {
            try { $r = Invoke-WebRequest -Uri "http://127.0.0.1:$port/v1/models" -UseBasicParsing -TimeoutSec 3 -ErrorAction Stop
                  if ($r.StatusCode -eq 200) { $load = ((Get-Date)-$t0).TotalSeconds; $mid = (@(($r.Content | ConvertFrom-Json).data))[0].id; $ready = $true; break } } catch { }
        }
    }
    if (-not $ready) {
        [void](Say 'SERVE FAILED TO BECOME READY')
        foreach ($l in @(Get-Content $serveErr -Tail 20 -ErrorAction SilentlyContinue)) { Add-Content -Path $log -Value (Ts ("  | " + $l)) -Encoding utf8 }
        throw 'serve not ready'
    }
    [void](Say ("READY: load {0:N2} s, model id '{1}'" -f $load, $mid))
    foreach ($l in @(Get-Content $serveErr -ErrorAction SilentlyContinue)) {
        if ($l -match '^\[VK\]|^\[qwen38\]|RESIDENT|resident weights|RSS|listening|MTP head|speculative') { Add-Content -Path $log -Value (Ts ("  | " + $l)) -Encoding utf8 }
    }
    $base = "http://127.0.0.1:$port"
    # NOT Get-Content -Raw: that returns a string carrying the provider's ETS note properties
    # (PSDrive, PSProvider, ...) and ConvertTo-Json serialises them, turning a 2388-byte prompt
    # into a 2.5 MB object graph the gateway answers 400 to. ReadAllText gives a plain string.
    $PROMPT = [System.IO.File]::ReadAllText((Join-Path $root 'prompt.txt'))
    $short = 'The RX 5700 XT is a graphics card. '

    # ---- shape probe: tiny max_tokens, report the exact rejection body ----
    $probeBodies = [ordered]@{
        'A-full'      = @{ model = $mid; prompt = $short; max_tokens = 8; temperature = 0.0; top_p = 1.0; stream = $true } | ConvertTo-Json -Compress -Depth 5
        'B-no-topp'   = @{ model = $mid; prompt = $short; max_tokens = 8; temperature = 0.0; stream = $true } | ConvertTo-Json -Compress -Depth 5
        'C-plain'     = @{ model = $mid; prompt = $short; max_tokens = 8; stream = $true } | ConvertTo-Json -Compress -Depth 5
        'D-nostream'  = @{ model = $mid; prompt = $short; max_tokens = 8; temperature = 0.0; stream = $false } | ConvertTo-Json -Compress -Depth 5
    }
    $winner = $null; $winnerName = $null
    foreach ($k in $probeBodies.Keys) {
        $r = Post-Json -Url "$base/v1/completions" -Body $probeBodies[$k] -TimeoutMs 300000
        $b = ($r.body -replace '\s+', ' ')
        if ($b.Length -gt 400) { $b = $b.Substring(0, 400) }
        [void](Say ("PROBE {0}: HTTP {1} chunks {2} ttft {3} body {4}" -f $k, $r.status, $r.chunks.Count, $r.ttft, $b))
        if ($r.status -eq 200 -and $r.chunks.Count -gt 0) { $winner = $k; $winnerName = $k; break }
        Start-Sleep -Milliseconds 300
    }
    if ($null -eq $winner) {
        # last resort: chat completions
        $cb = @{ model = $mid; messages = @(@{ role = 'user'; content = $short }); max_tokens = 8; temperature = 0.0; stream = $true } | ConvertTo-Json -Compress -Depth 6
        $r = Post-Json -Url "$base/v1/chat/completions" -Body $cb -TimeoutMs 300000
        [void](Say ("PROBE chat: HTTP {0} chunks {1} body {2}" -f $r.status, $r.chunks.Count, (($r.body -replace '\s+',' ').Substring(0,[math]::Min(400,$r.body.Length)))))
        if ($r.status -eq 200) { $winner = 'chat' }
    }
    [void](Say ("WINNING SHAPE: {0}" -f $winner))
    if ($null -eq $winner) { throw 'no request shape accepted' }

    # ---- measured run with the 517-token prompt ----
    if (((Get-Date) - $blockStart).TotalMinutes -gt 7.5) { [void](Say 'BLOCK TIME LIMIT before the measured run'); throw 'time' }
    if ($winner -eq 'chat') {
        $body = @{ model = $mid; messages = @(@{ role = 'user'; content = $PROMPT }); max_tokens = $MaxTokens; temperature = 0.0; stream = $true } | ConvertTo-Json -Compress -Depth 6
        $url = "$base/v1/chat/completions"
    } else {
        $h = @{ model = $mid; prompt = $PROMPT; max_tokens = $MaxTokens; stream = $true }
        switch ($winner) {
            'A-full'    { $h['temperature'] = 0.0; $h['top_p'] = 1.0 }
            'B-no-topp' { $h['temperature'] = 0.0 }
            'C-plain'   { }
            'D-nostream'{ $h['temperature'] = 0.0; $h['stream'] = $false }
        }
        $body = $h | ConvertTo-Json -Compress -Depth 5
        $url = "$base/v1/completions"
    }
    if ($body.Length -gt 20000) { throw ("request body is {0} chars -- the prompt was serialised as an object, not a string" -f $body.Length) }
    [void](Say ("MEASURED REQUEST: POST {0} ({1} chars body) max_tokens {2}" -f $url, $body.Length, $MaxTokens))
    $m = Post-Json -Url $url -Body $body -TimeoutMs 1800000
    $t1 = Get-Date
    [void](Say ("  HTTP {0}; {1} content chunks; ttft {2:N0} ms; stream end {3:N0} ms; wall from process start {4:N1} s" -f $m.status, $m.chunks.Count, $m.ttft, $m.total_ms, ((Get-Date)-$t0).TotalSeconds))
    $text = $m.text
    [void](Say ("  OUTPUT: {0}" -f (($text.Substring(0, [math]::Min(120, $text.Length))) -replace '\s+', ' ')))
    Start-Sleep -Seconds 1
    $prof = $null; $health = $null
    try { $prof = (Invoke-WebRequest -Uri "$base/profile" -UseBasicParsing -TimeoutSec 10).Content | ConvertFrom-Json } catch { }
    try { $health = (Invoke-WebRequest -Uri "$base/health" -UseBasicParsing -TimeoutSec 10).Content | ConvertFrom-Json } catch { }
    $turn = $null
    if ($prof -and @($prof.turns).Count) { $turn = @($prof.turns)[-1] }
    if ($turn) { [void](Say ("  ENGINE /profile last turn: wall_s {0} prompt_tokens {1} completion_tokens {2} forwards {3} expert_disk_s {4} expert_wait_s {5} expert_matmul_s {6} attention_s {7} lm_head_s {8}" -f $turn.wall_s,$turn.prompt_tokens,$turn.completion_tokens,$turn.forwards,$turn.expert_disk_s,$turn.expert_wait_s,$turn.expert_matmul_s,$turn.attention_s,$turn.lm_head_s)) }
    if ($health) {
        if ($health.tiers) { [void](Say ("  ENGINE tiers: {0}" -f ($health.tiers | ConvertTo-Json -Compress))) }
        if ($health.context_tokens) { [void](Say ("  ENGINE context_tokens: {0}" -f $health.context_tokens)) }
        [void](Say ("  ENGINE max_tokens cap: {0}" -f $health.max_tokens))
    }
    $arr = @($m.chunks); $tgChunks = $null
    if ($arr.Count -gt 40) { $a = 32; $b = $arr.Count - 1; $tgChunks = ($b - $a) / (($arr[$b] - $arr[$a]) / 1000.0) }
    [void](Say ("  CLIENT-ONLY: {0} chunks, decode after chunk 32 = {1} tok/s (includes HTTP/SSE)" -f $arr.Count, $tgChunks))
    foreach ($l in @(Get-Content $serveErr -Tail 60 -ErrorAction SilentlyContinue)) {
        if ($l -match '\[PROF\]|STAT|DONE|tokens/s|READ|cache') { Add-Content -Path $log -Value (Ts ("  | " + $l)) -Encoding utf8 }
    }
    $res = [pscustomobject]@{ tag=$Tag; ctx=$Ctx; ok=$($m.status -eq 200); shape=$winnerName; model_id=$mid; host_pool=$HostPool; mtp=$Mtp; load=$load; wall=((Get-Date)-$t0).TotalSeconds; ttft_ms=$m.ttft; chunks=$arr.Count; tg_chunks=$tgChunks; turn=$turn; text=$text.Substring(0,[math]::Min(200,$text.Length)) }
    $res | ConvertTo-Json -Depth 8 | Set-Content (Join-Path $root ("logs\{0}.result.json" -f $Tag)) -Encoding utf8
} catch {
    [void](Say ("EXCEPTION: {0}" -f $_.ToString()))
} finally {
    Stop-Colibri; Start-Sleep -Seconds 3
    if ($samplerJob) { Stop-Job $samplerJob -ErrorAction SilentlyContinue; Remove-Job $samplerJob -Force -ErrorAction SilentlyContinue }
    $rows = @(Import-Csv $csv -ErrorAction SilentlyContinue)
    if ($rows.Count) {
        $d = @($rows | Where-Object { $_.dedicated_MiB -ne '' } | ForEach-Object { [double]$_.dedicated_MiB })
        $s = @($rows | Where-Object { $_.shared_MiB -ne '' } | ForEach-Object { [double]$_.shared_MiB })
        $o = @($rows | Where-Object { $_.other_cpu_pct -ne '' } | ForEach-Object { [double]$_.other_cpu_pct })
        [void](Say ("OBSERVED (block): VRAM dedicated peak {0} MiB, WDDM shared peak {1} MiB, bg CPU max {2:N1}% mean {3:N1}% ({4} samples)" -f `
            $(if($d.Count){($d|Measure-Object -Maximum).Maximum}else{'n/a'}), $(if($s.Count){($s|Measure-Object -Maximum).Maximum}else{'n/a'}), `
            $(if($o.Count){($o|Measure-Object -Maximum).Maximum}else{0}), $(if($o.Count){($o|Measure-Object -Average).Average}else{0}), $rows.Count))
    }
    if ((Test-Path $LOCK) -and ((Get-Content $LOCK -TotalCount 1) -eq $mine)) { Remove-Item $LOCK -Force; [void](Say 'LOCK RELEASED') }
    else { [void](Say ("LOCK NOT RELEASED (content: {0})" -f (Get-Content $LOCK -TotalCount 1 -ErrorAction SilentlyContinue))) }
}
