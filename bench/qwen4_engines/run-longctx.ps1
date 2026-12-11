# run-longctx.ps1 -- does decode slow down when the 32k window is actually FILLED?
# One lock block. Starts each server at ctx 32768, sends ONE request whose prompt is prompt.txt
# repeated to ~28k tokens (86 % of the window), and reads the engine's own timings. No warm-up
# request: with a 28k prefill a warm-up would double the block, and the page cache is warm from
# the many loads this session already did (noted in the report).
#
# Usage: & run-longctx.ps1 -Tag long32 -Runs 'v32q,h32q30' -Repeat 54
param(
    [string]$Tag = 'long32',
    [string]$Runs = 'v32q,h32q30',
    [int]$Repeat = 54,
    [int]$NPredict = 128,
    [int]$LeaseMinutes = 12
)
$ErrorActionPreference = 'Continue'
. 'D:\Ai_Progs\Zluda\bench\qwen4_engines\lib.ps1'
$root = 'D:\Ai_Progs\Zluda\bench\qwen4_engines'
$odir = Join-Path $root ("logs\{0}" -f $Tag)
New-Item -ItemType Directory -Force -Path $odir | Out-Null
$log = Join-Path $root ("logs\{0}.log" -f $Tag)
$csv = Join-Path $root ("logs\{0}.sampler.csv" -f $Tag)
$script:lines = New-Object System.Collections.ArrayList
function Say($m) { $l = Ts $m; Write-Host $l; [void]$script:lines.Add($l); return $l }

$MODEL  = 'F:\models_llm\qwen4\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$VK  = 'C:\Users\doman\.lmstudio\extensions\backends\llama.cpp-win-x86_64-vulkan-avx2-2.86.0\llama-server.exe'
$HIP = 'D:\Ai_Progs\llama.cpp\build-scratch\srv-msvc\llama-server.exe'
$base = Get-Content (Join-Path $root 'prompt.txt') -Raw
$LONG = ($base + "`n") * $Repeat
$path0 = $env:PATH

$TABLE = @{
    'v32q'   = @{ be='vulkan'; ctx=32768; kv=@('-ctk','q4_0','-ctv','q4_0'); ncmoe=28; fa='1' }
    'h32q30' = @{ be='hip';    ctx=32768; kv=@('-ctk','q4_0','-ctv','q4_0'); ncmoe=30; fa='1' }
    'v32'    = @{ be='vulkan'; ctx=32768; kv=@();                            ncmoe=28; fa='1' }
    'h32q'   = @{ be='hip';    ctx=32768; kv=@('-ctk','q4_0','-ctv','q4_0'); ncmoe=28; fa='1' }
}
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
        if (@(Get-Process -ErrorAction SilentlyContinue | Where-Object { $Names -contains $_.ProcessName }).Count -eq 0) { return $true }
        Start-Sleep -Milliseconds 500
    }
    return $false
}
function VramNow {
    try {
        $g = Get-Counter -Counter @('\GPU Adapter Memory(*)\Dedicated Usage', '\GPU Adapter Memory(*)\Shared Usage') -ErrorAction Stop
        return [pscustomobject]@{
            ded = [math]::Round((($g.CounterSamples | Where-Object { $_.Path -like '*dedicated*' } | Measure-Object CookedValue -Sum).Sum) / 1MB)
            shr = [math]::Round((($g.CounterSamples | Where-Object { $_.Path -like '*shared*' } | Measure-Object CookedValue -Sum).Sum) / 1MB)
        }
    } catch { return [pscustomobject]@{ ded = $null; shr = $null } }
}

$gate = Wait-CpuGate -MaxPct 20 -MinConsecutive 4 -WaitMinutes 20
if (-not $gate.ok) { Write-Host 'CPU GATE TIMEOUT -- NOT MEASURED'; exit 7 }
[void](Say ("CPU GATE: 4 consecutive probes under 20% (history: {0})" -f ($gate.hist -join ',')))
$lk = Acquire-Lock -LeaseMinutes $LeaseMinutes -Owner 'qwen4-32k'
if (-not $lk.ok) { Write-Host 'ABORT: no lock'; exit 9 }
$mine = $lk.line
[void](Say ("LOCK ACQUIRED: '{0}' {1}" -f $mine, $lk.note))

$stale = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match '^(llama-server|llama-completion|strata-poly|qwen38|colibri)$' })
if ($stale.Count) { [void](Say ("STALE ENGINE PROCESSES AT BLOCK START: {0} -- killing" -f (($stale | ForEach-Object { "$($_.ProcessName):$($_.Id)" }) -join ','))); Stop-Engines @('llama-server','strata-poly','qwen38','colibri'); [void](Wait-EnginesGone @('llama-server','strata-poly','qwen38') 60) }
$os = Get-CimInstance Win32_OperatingSystem
[void](Say ("before: freeRAM {0:N1} GiB / {1:N1} GiB ; long prompt {2:N0} chars, x{3}" -f ($os.FreePhysicalMemory/1MB), ($os.TotalVisibleMemorySize/1MB), $LONG.Length, $Repeat))

$job = Start-Sampler -Csv $csv -SampleSeconds 3 -ProcNamePattern 'llama-server'
$basePort = 8500 + (Get-Random -Minimum 0 -Maximum 100)
$i = 0
$results = @()
try {
    foreach ($key in ($Runs -split ',')) {
        $key = $key.Trim(); $i++
        if (-not $TABLE.ContainsKey($key)) { throw "unknown key $key" }
        $V = $TABLE[$key]
        if ($V.be -eq 'vulkan') { $exe = $VK; $exeDir = Split-Path $VK; $env:PATH = $path0 }
        else {
            $exe = $HIP; $exeDir = 'D:\Ai_Progs\llama.cpp\build-scratch\srv-msvc'
            $env:PATH = 'D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\llama.cpp\build-scratch\bin;' + $path0
            $env:ROCBLAS_TENSILE_LIBPATH = 'F:\rocm\tensile-tuned'
        }
        $port = $basePort + $i
        if (Test-PortOpen $port) { throw "port $port already open before start" }
        $errf = Join-Path $odir ("{0}.{1}.stderr.log" -f $Tag, $key)
        $outf = Join-Path $odir ("{0}.{1}.stdout.log" -f $Tag, $key)
        Remove-Item $errf -Force -ErrorAction SilentlyContinue
        $argv = @('-m', $MODEL, '-ngl', '99', '-ncmoe', "$($V.ncmoe)", '-fa', $V.fa, '-c', "$($V.ctx)", '-np', '1', '-n', "$NPredict", '--temp', '0', '--host', '127.0.0.1', '--no-webui', '--port', "$port")
        if ($V.be -eq 'hip') { $argv += @('-lm', 'mmap') }
        $argv += $V.kv
        [void](Say ("RUN {0} LONG-PROMPT (port {1})" -f $key, $port))
        [void](Say ("  CMD: `"{0}`" {1}" -f $exe, ($argv -join ' ')))
        $t0 = Get-Date
        $p = Start-Process -FilePath $exe -ArgumentList $argv -WorkingDirectory $exeDir -PassThru -RedirectStandardOutput $outf -RedirectStandardError $errf -WindowStyle Hidden
        $ready = $false; $sw = [System.Diagnostics.Stopwatch]::StartNew()
        while ($sw.Elapsed.TotalSeconds -lt 420) {
            Start-Sleep -Milliseconds 300
            try { $p.Refresh(); if ($p.HasExited) { break } } catch { }
            if (Test-Path $errf) {
                if (Select-String -Path $errf -Pattern ("listening on http://127\.0\.0\.1:" + $port) -ErrorAction SilentlyContinue) { $ready = $true; break }
            }
        }
        $load = ((Get-Date) - $t0).TotalSeconds
        if (-not $ready) { [void](Say "  SERVER FAILED TO BECOME READY"); foreach ($l in @(Get-Content $errf -Tail 8)) { [void]$script:lines.Add((Ts ("  ERR| " + $l))) }; Stop-Engines @('llama-server'); continue }
        $t1 = Get-Date; $v0 = VramNow
        $r = Invoke-CompletionPlain -Base "http://127.0.0.1:$port" -Prompt $LONG -NPredict $NPredict -OutRaw ''
        $t2 = Get-Date; $v1 = VramNow
        $wall = ((Get-Date) - $t0).TotalSeconds
        $txt = @(Get-Content $errf)
        $pp = $null; $tg = $null; $tg3 = $null; $pn = $null; $gn = $null
        foreach ($l in $txt) {
            if ($l -match 'prompt eval time =\s*([\d\.]+) ms /\s*(\d+) tokens \(.*?([\d\.]+) tokens per second\)') { $pn = [int]$Matches[2]; $pp = [double]$Matches[3] }
            if ($l -match 'eval time =\s*([\d\.]+) ms /\s*(\d+) tokens \(.*?([\d\.]+) tokens per second\)') { $gn = [int]$Matches[2]; $tg = [double]$Matches[3] }
            if ($l -match 'tg =\s*([\d\.]+) t/s, tg_3s =\s*([\d\.]+) t/s') { $tg = [double]$Matches[1]; $tg3 = [double]$Matches[2] }
        }
        [void](Say ("  prompt {0} tok = {1} tok/s ; decode {2} tok/s ; tg_3s {3} ; load {4:N1} s ; req {5:N1} s ; wall {6:N1} s" -f $pn, $pp, $tg, $tg3, $load, ($t2-$t1).TotalSeconds, $wall))
        [void](Say ("  VRAM at load dedicated {0} / shared {1} MiB ; after request dedicated {2} / shared {3} MiB" -f $v0.ded, $v0.shr, $v1.ded, $v1.shr))
        $results += [pscustomobject]@{ key=$key; be=$V.be; ctx=$V.ctx; ncmoe=$V.ncmoe; kv=($V.kv -join ' '); prompt_n=$pn; pp=$pp; tg=$tg; tg_3s=$tg3; gen_n=$gn
            load=[math]::Round($load,2); req_s=[math]::Round(($t2-$t1).TotalSeconds,1); wall=[math]::Round($wall,1); ded=$v1.ded; shr=$v1.shr
            text_hash=(Get-TextHash $r.text); text=$r.text }
        Stop-Engines @('llama-server'); [void](Wait-EnginesGone @('llama-server') 60)
        Start-Sleep -Seconds 2
    }
} catch {
    [void](Say ("EXCEPTION: {0}" -f $_.ToString()))
} finally {
    Stop-Engines @('llama-server'); [void](Wait-EnginesGone @('llama-server') 60)
    Start-Sleep -Seconds 3
    Stop-Job $job -ErrorAction SilentlyContinue; Remove-Job $job -Force -ErrorAction SilentlyContinue
    $sum = Sampler-Summary -Csv $csv -t0 '00:00:00' -t1 '23:59:59'
    if ($sum) { [void](Say ("OBSERVED (block): VRAM dedicated peak {0} MiB, WDDM shared peak {1} MiB, background CPU max {2:N1}% mean {3:N1}% ({4} samples)" -f $sum.ded_peak, $sum.shr_peak, $sum.bg_max, $sum.bg_mean, $sum.n)) }
    $env:PATH = $path0
    $results | ConvertTo-Json -Depth 5 | Set-Content (Join-Path $root ("logs\{0}.result.json" -f $Tag)) -Encoding utf8
    if (Lock-Release -mine $mine) { [void](Say 'LOCK RELEASED') } else { [void](Say ("LOCK NOT RELEASED (content: {0})" -f (Lock-State))) }
    $script:lines | Set-Content -Path $log -Encoding utf8
}
foreach ($r in $results) { Write-Host ("{0} {1}: pp={2} tg={3} tg3={4}" -f $Tag, $r.key, $r.pp, $r.tg, $r.tg_3s) }
