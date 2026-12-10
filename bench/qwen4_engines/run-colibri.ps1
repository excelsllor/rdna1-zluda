# run-colibri.ps1 -- one GPU lock block for colibri (qwen38 engine) on Qwen4-35B-A3B.
# colibri's own `coli bench` refuses non-GLM families (coli:4181), so the measurement unit is
# `coli serve` + one POST /v1/completions, and the engine's own STAT line is the decode report.
# Usage: & run-colibri.ps1 -Tag col-b1 -ModelDir D:\...\Qwen4.colibri -Variants 'base,mtp3'
param(
    [Parameter(Mandatory=$true)][string]$Tag,
    [Parameter(Mandatory=$true)][string]$ModelDir,
    [string]$Variants = 'base',
    [int]$LeaseMinutes = 12,
    [int]$WaitMinutes = 30,
    [int]$MaxTokens = 128,
    [int]$MtpDrafts = 3
)
$ErrorActionPreference = 'Continue'
. 'D:\Ai_Progs\Zluda\bench\qwen4_engines\lib.ps1'
$root = 'D:\Ai_Progs\Zluda\bench\qwen4_engines'
$log  = Join-Path $root ("logs\{0}.log" -f $Tag)
$csv  = Join-Path $root ("logs\{0}.sampler.csv" -f $Tag)
$odir = Join-Path $root ("logs\{0}" -f $Tag)
New-Item -ItemType Directory -Force -Path (Join-Path $root 'logs'), $odir | Out-Null
$script:lines = New-Object System.Collections.ArrayList
function Say($m) { $l = Ts $m; Write-Host $l; [void]$script:lines.Add($l); return $l }

$PROMPT = Get-Content (Join-Path $root 'prompt.txt') -Raw
function Test-PortOpen([int]$Port) {
    $c = New-Object System.Net.Sockets.TcpClient
    try { $iar = $c.BeginConnect('127.0.0.1', $Port, $null, $null); if ($iar.AsyncWaitHandle.WaitOne(400)) { $c.EndConnect($iar); return $true }; return $false }
    catch { return $false } finally { $c.Close() }
}
function Stop-Engines([string[]]$Names) {
    Get-Process -ErrorAction SilentlyContinue | Where-Object { $Names -contains $_.ProcessName } | ForEach-Object {
        try { Stop-Process -Id $_.Id -Force -ErrorAction Stop; Write-Host (Ts ("  killed {0} pid {1}" -f $_.ProcessName, $_.Id)) } catch { } }
}
function Wait-EnginesGone([string[]]$Names, [int]$TimeoutSec = 90) {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    while ($sw.Elapsed.TotalSeconds -lt $TimeoutSec) {
        $n = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $Names -contains $_.ProcessName }).Count
        if ($n -eq 0) { return $true }; Start-Sleep -Milliseconds 500
    }
    return $false
}

# POST /v1/completions and timestamp every content chunk
function Invoke-OAICompletion([string]$Base, [string]$Prompt, [int]$MaxTokens, [string]$OutRaw, [string]$ModelId = '') {
    $body = @{ prompt = $Prompt; max_tokens = $MaxTokens; temperature = 0.0; top_p = 1.0; stream = $true }
    if ($ModelId -ne '') { $body['model'] = $ModelId }
    $body = $body | ConvertTo-Json -Compress -Depth 5
    $req = New-JsonRequest -Url "$Base/v1/completions" -Body $body
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $resp = $req.GetResponse()
    $sr = New-Object System.IO.StreamReader($resp.GetResponseStream())
    $arr = New-Object System.Collections.ArrayList
    $text = New-Object System.Text.StringBuilder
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
        if ($null -ne $c -and $c.Length -gt 0) {
            [void]$text.Append($c); [void]$arr.Add($sw.Elapsed.TotalMilliseconds)
            if ($null -eq $ttft) { $ttft = $sw.Elapsed.TotalMilliseconds }
        }
    }
    $total = $sw.Elapsed.TotalMilliseconds
    $sr.Dispose(); $resp.Close()
    if ($OutRaw -ne '') { $raw.ToString() | Set-Content -Path $OutRaw -Encoding utf8 }
    return [pscustomobject]@{ n = $arr.Count; arrivals = $arr; text = $text.ToString(); ttft_ms = $ttft; total_ms = $total }
}

$gate = Wait-CpuGate -MaxPct 20 -MinConsecutive 4 -WaitMinutes $WaitMinutes
if (-not $gate.ok) { Write-Host 'CPU GATE TIMEOUT -- NOT MEASURED'; exit 7 }
[void](Say ("CPU GATE: 4 consecutive probes under 20% (history: {0})" -f ($gate.hist -join ',')))
$lk = Acquire-Lock -LeaseMinutes $LeaseMinutes
if (-not $lk.ok) { Write-Host 'ABORT: no lock'; exit 9 }
$mine = $lk.line
[void](Say ("LOCK ACQUIRED: '{0}' {1}" -f $mine, $lk.note))
[void](Say ("ENGINE: colibri 'coli serve' (qwen38 engine), model dir {0}" -f $ModelDir))

$stale = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match '^(qwen38|colibri|coli|llama-server|strata-poly)$' })
if ($stale.Count) { [void](Say ("STALE ENGINE PROCESSES: {0} -- killing" -f (($stale | ForEach-Object { "$($_.ProcessName):$($_.Id)" }) -join ','))); Stop-Engines @('qwen38', 'colibri', 'llama-server', 'strata-poly'); [void](Wait-EnginesGone @('qwen38','colibri') 60) }

$job = Start-Sampler -Csv $csv -SampleSeconds 3 -ProcNamePattern 'qwen38|coli|colibri'
$blockStart = Get-Date
$results = @()
try {
    $i = 0
    foreach ($v in ($Variants -split ',')) {
        $v = $v.Trim(); $i++
        if (((Get-Date) - $blockStart).TotalMinutes -gt 9.5) { [void](Say 'BLOCK TIME LIMIT (9.5 min) -- stopping before the lease expires'); break }
        $port = 8700 + (Get-Random -Minimum 0 -Maximum 200) + $i
        if (Test-PortOpen $port) { throw "port $port open before start -- refusing" }
        $outf = Join-Path $odir ("{0}.{1}.serve.log" -f $Tag, $v)
        $errf = Join-Path $odir ("{0}.{1}.serve.err.log" -f $Tag, $v)
        $rawf = Join-Path $odir ("{0}.{1}.sse.txt" -f $Tag, $v)
        $envMap = @{ 'COLI_VULKAN' = '0'; 'COLI_PREFIX_STORE' = '0' }
        if ($v -eq 'mtp3') { $envMap['Q38_MTP'] = '1'; $envMap['Q38_MTP_DRAFTS'] = "$MtpDrafts" }
        elseif ($v -eq 'base') { $envMap['Q38_MTP'] = '0' }
        elseif ($v -eq 'vulkan') { $envMap['COLI_VULKAN'] = '1'; $envMap['Q38_MTP'] = '0' }
        elseif ($v -eq 'vulkanmtp') { $envMap['COLI_VULKAN'] = '1'; $envMap['Q38_MTP'] = '1'; $envMap['Q38_MTP_DRAFTS'] = "$MtpDrafts" }
        foreach ($k in $envMap.Keys) { Set-Item -Path ("Env:" + $k) -Value $envMap[$k] }
        $argv = @($ModelDir, 'serve', '--model', $ModelDir, '--ctx', '4096', '--port', "$port")
        # NOTE: `coli serve` is `coli [global] serve ...`; --model is a global option of the launcher.
        $argv = @('serve', '--model', $ModelDir, '--ctx', '4096', '--port', "$port")
        [void](Say ("VARIANT {0} (port {1}; env {2})" -f $v, $port, (($envMap.GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" }) -join ' ')))
        [void](Say ("  CMD: py -3 D:\Ai_Progs\colibri\coli {0}" -f ($argv -join ' ')))
        $t0 = Get-Date
        $p = Start-Process -FilePath 'py' -ArgumentList (@('-3', 'D:\Ai_Progs\colibri\coli') + $argv) -WorkingDirectory 'D:\Ai_Progs\colibri' -PassThru -RedirectStandardOutput $outf -RedirectStandardError $errf -WindowStyle Hidden
        $load = $null; $sw = [System.Diagnostics.Stopwatch]::StartNew()
        while ($sw.Elapsed.TotalSeconds -lt 1200) {
            Start-Sleep -Milliseconds 500
            try { $p.Refresh(); if ($p.HasExited) { break } } catch { }
            if (Test-PortOpen $port) {
                try { $r = Invoke-WebRequest -Uri "http://127.0.0.1:$port/v1/models" -UseBasicParsing -TimeoutSec 3 -ErrorAction Stop
                      if ($r.StatusCode -eq 200) { $load = ((Get-Date) - $t0).TotalSeconds; break } } catch { }
            }
        }
        if ($null -eq $load) {
            [void](Say ("  SERVE FAILED TO BECOME READY -- see logs"))
            foreach ($f in @($errf, $outf)) { foreach ($l in @(Get-Content $f -Tail 30 -ErrorAction SilentlyContinue)) { [void]$script:lines.Add((Ts ("  | " + $l))) } }
            Stop-Engines @('qwen38', 'colibri'); Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
            $results += [pscustomobject]@{ variant = $v; ok = $false }
            continue
        }
        [void](Say ("  LOAD (process start -> /v1/models 200): {0:N2} s" -f $load))
        $base = "http://127.0.0.1:$port"
        # the gateway rejects a body whose "model" is not its own model_id (404 model_not_found),
        # so read the id it serves instead of guessing.
        $mid = $null
        try {
            $jm = (Invoke-WebRequest -Uri "$base/v1/models" -UseBasicParsing -TimeoutSec 5).Content | ConvertFrom-Json
            $mid = @($jm.data)[0].id
        } catch { }
        [void](Say ("  MODEL ID served: {0}" -f $mid))
        # NO warm-up request: the engine keeps prompt-prefix snapshots, so a second identical prompt
        # would be answered from the prefix cache and report a meaningless prompt-processing rate.
        # (COLI_PREFIX_STORE=0 is set as well, belt and braces.)
        Start-Sleep -Milliseconds 600
        $t1 = Get-Date
        $m = Invoke-OAICompletion -Base $base -Prompt $PROMPT -MaxTokens $MaxTokens -OutRaw $rawf -ModelId $mid
        $t2 = Get-Date
        $wall = ((Get-Date) - $t0).TotalSeconds
        # engine report: STAT <completion_tokens> <tok/s> <cache%> <rss_gb> <prompt_tokens> [<len_limited>]
        $txt = @(Get-Content $outf -ErrorAction SilentlyContinue) + @(Get-Content $errf -ErrorAction SilentlyContinue)
        $stat = @($txt | Where-Object { $_ -match '^\s*STAT\s' } | Select-Object -Last 1)
        $ct = $null; $tg = $null; $pt = $null
        if ($stat.Count) { $f = ($stat[0].Trim() -split '\s+'); $ct = [int]$f[1]; $tg = [double]$f[2]; if ($f.Count -gt 5) { $pt = [int]$f[5] } }
        $arr = @($m.arrivals); $ssd = $null
        if ($arr.Count -gt 40) { $a = 32; $b = $arr.Count - 1; $ssd = ($b - $a) / (($arr[$b] - $arr[$a]) / 1000.0) }
        $pp = $null
        if ($null -ne $pt -and $null -ne $m.ttft_ms -and $m.ttft_ms -gt 0) { $pp = $pt / ($m.ttft_ms / 1000.0) }
        [void](Say ("  ENGINE STAT: {0}" -f $stat))
        [void](Say ("  DERIVED: prompt {0} tok, ttft {1:N0} ms -> pp {2:N1} tok/s ; decode (STAT) {3} tok/s ; chunk-steady {4} tok/s" -f $pt, $m.ttft_ms, $pp, $tg, $ssd))
        [void](Say ("  WALL process start -> request end = {0:N1} s ; chunks {1}" -f $wall, $m.n))
        [void](Say ("  OUTPUT: {0}" -f ($m.text.Substring(0, [math]::Min(110, $m.text.Length)) -replace '\s+', ' ')))
        foreach ($l in @($txt | Select-String -Pattern '\[MTP\]|MTP drafts|tokens/forward|acceptance' | Select-Object -First 6)) { [void]$script:lines.Add((Ts ("  | " + $l.Line))) }
        $results += [pscustomobject]@{ variant = $v; ok = $true; port = $port; load = $load; wall = $wall; prompt_n = $pt; pp = $pp; tg = $tg; tg_chunks = $ssd; gen = $ct; t_start = $t0; t_end = $t2 }
        foreach ($k in $envMap.Keys) { Remove-Item -Path ("Env:" + $k) -ErrorAction SilentlyContinue }
        Stop-Engines @('qwen38', 'colibri')
        try { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue } catch { }
        $gone = Wait-EnginesGone @('qwen38', 'colibri') 90
        [void](Say ("  processes gone: {0}; port {1} open: {2}" -f $gone, $port, (Test-PortOpen $port)))
        Start-Sleep -Seconds 2
    }
} catch {
    [void](Say ("EXCEPTION: {0}" -f $_.ToString()))
} finally {
    Stop-Engines @('qwen38', 'colibri')
    Start-Sleep -Seconds 4
    Stop-Job $job -ErrorAction SilentlyContinue; Remove-Job $job -Force -ErrorAction SilentlyContinue
    $sum = Sampler-Summary -Csv $csv -t0 '00:00:00' -t1 '23:59:59'
    if ($sum) { [void](Say ("OBSERVED (block): VRAM dedicated peak {0} MiB, WDDM shared peak {1} MiB, background CPU max {2:N1}% mean {3:N1}% ({4} samples)" -f $sum.ded_peak, $sum.shr_peak, $sum.bg_max, $sum.bg_mean, $sum.n)) }
    $results | ConvertTo-Json -Depth 5 | Set-Content (Join-Path $root ("logs\{0}.result.json" -f $Tag)) -Encoding utf8
    if (Lock-Release -mine $mine) { [void](Say 'LOCK RELEASED') } else { [void](Say ("LOCK NOT RELEASED (content: {0})" -f (Lock-State))) }
    $script:lines | Set-Content -Path $log -Encoding utf8
}
foreach ($r in $results) { Write-Host ("{0} {1}: load={2} pp={3} tg={4} gen={5} wall={6}" -f $Tag, $r.variant, $r.load, $r.pp, $r.tg, $r.gen, $r.wall) }
