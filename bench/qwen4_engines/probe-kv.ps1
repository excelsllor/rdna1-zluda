# probe-kv.ps1 -- load-only KV verification, one GPU lock block.
# Starts each server, waits for "listening on", reads the loader's KV lines and the VRAM used at
# load, then kills it. No request is sent: the KV type/size is fixed at context creation, so this
# costs a model load per point instead of a full measurement run.
#
# Usage: & probe-kv.ps1 -Tag kv32 -Runs 'v4q,v32q,v32,h32q30'
param(
    [string]$Tag = 'kv32',
    [string]$Runs = 'v32q,v32,h32q30',
    [int]$LeaseMinutes = 12
)
$ErrorActionPreference = 'Continue'
. 'D:\Ai_Progs\Zluda\bench\qwen4_engines\lib.ps1'
$root = 'D:\Ai_Progs\Zluda\bench\qwen4_engines'
$odir = Join-Path $root ("logs\{0}" -f $Tag)
New-Item -ItemType Directory -Force -Path $odir | Out-Null
$log = Join-Path $root ("logs\{0}.log" -f $Tag)
$script:lines = New-Object System.Collections.ArrayList
function Say($m) { $l = Ts $m; Write-Host $l; [void]$script:lines.Add($l); return $l }

$MODEL = 'F:\models_llm\qwen4\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$VK  = 'C:\Users\doman\.lmstudio\extensions\backends\llama.cpp-win-x86_64-vulkan-avx2-2.86.0\llama-server.exe'
$HIP = 'D:\Ai_Progs\llama.cpp\build-scratch\srv-msvc\llama-server.exe'
$path0 = $env:PATH

$TABLE = @{
    'v4q'    = @{ be='vulkan'; ctx=4096;  kv=@('-ctk','q4_0','-ctv','q4_0'); ncmoe=28 }
    'v32q'   = @{ be='vulkan'; ctx=32768; kv=@('-ctk','q4_0','-ctv','q4_0'); ncmoe=28 }
    'v32'    = @{ be='vulkan'; ctx=32768; kv=@();                            ncmoe=28 }
    'h32q30' = @{ be='hip';    ctx=32768; kv=@('-ctk','q4_0','-ctv','q4_0'); ncmoe=30 }
    'h32q'   = @{ be='hip';    ctx=32768; kv=@('-ctk','q4_0','-ctv','q4_0'); ncmoe=28 }
    'h32'    = @{ be='hip';    ctx=32768; kv=@();                            ncmoe=28 }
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
    $o = [pscustomobject]@{ ded = $null; shr = $null }
    try {
        $g = Get-Counter -Counter @('\GPU Adapter Memory(*)\Dedicated Usage', '\GPU Adapter Memory(*)\Shared Usage') -ErrorAction Stop
        $o.ded = [math]::Round((($g.CounterSamples | Where-Object { $_.Path -like '*dedicated*' } | Measure-Object CookedValue -Sum).Sum) / 1MB)
        $o.shr = [math]::Round((($g.CounterSamples | Where-Object { $_.Path -like '*shared*' } | Measure-Object CookedValue -Sum).Sum) / 1MB)
    } catch { }
    return $o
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

$basePort = 8400 + (Get-Random -Minimum 0 -Maximum 100)
$i = 0
$summary = @()
try {
    foreach ($key in ($Runs -split ',')) {
        $key = $key.Trim(); $i++
        if (-not $TABLE.ContainsKey($key)) { throw "unknown probe key $key" }
        $V = $TABLE[$key]
        if ($V.be -eq 'vulkan') { $exe = $VK; $exeDir = Split-Path $VK }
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
        $argv = @('-m', $MODEL, '-ngl', '99', '-ncmoe', "$($V.ncmoe)", '-fa', '1', '-c', "$($V.ctx)", '-np', '1', '-n', '8', '--temp', '0', '--host', '127.0.0.1', '--no-webui', '--port', "$port", '-lv', '4')
        if ($V.be -eq 'hip') { $argv += @('-lm', 'mmap') }
        $argv += $V.kv
        [void](Say ("PROBE {0} [ctx {1}] (port {2})" -f $key, $V.ctx, $port))
        [void](Say ("  CMD: `"{0}`" {1}" -f $exe, ($argv -join ' ')))
        $t0 = Get-Date
        $p = Start-Process -FilePath $exe -ArgumentList $argv -WorkingDirectory $exeDir -PassThru -RedirectStandardOutput $outf -RedirectStandardError $errf -WindowStyle Hidden
        $ready = $false; $sw = [System.Diagnostics.Stopwatch]::StartNew(); $exited = $false
        while ($sw.Elapsed.TotalSeconds -lt 420) {
            Start-Sleep -Milliseconds 400
            try { $p.Refresh(); if ($p.HasExited) { $exited = $true; break } } catch { }
            if (Test-Path $errf) {
                if (Select-String -Path $errf -Pattern ("listening on http://127\.0\.0\.1:" + $port) -ErrorAction SilentlyContinue) { $ready = $true; break }
            }
        }
        $load = ((Get-Date) - $t0).TotalSeconds
        $v = VramNow
        if ($ready) { Start-Sleep -Seconds 1; $v = VramNow }
        $kv = @(Select-String -Path $errf -Pattern 'KV buffer size|KV self size|K \((q4_0|q5_0|q8_0|f16|bf16|f32|q4_1|iq4_nl)\)|kv cache|size = .* cells' -ErrorAction SilentlyContinue | ForEach-Object { $_.Line.Trim() })
        $err = @(Select-String -Path $errf -Pattern 'error|failed|not supported|out of memory|OOM' -ErrorAction SilentlyContinue | Select-Object -First 4 | ForEach-Object { $_.Line.Trim() })
        [void](Say ("  ready={0} exited={1} load={2:N1} s ; VRAM dedicated {3} MiB / shared {4} MiB" -f $ready, $exited, $load, $v.ded, $v.shr))
        [void](Say ("  KV LINES: {0}" -f $(if ($kv.Count) { $kv.Count } else { 'NONE FOUND' })))
        foreach ($l in @($kv | Select-Object -First 8)) { [void]$script:lines.Add((Ts ("  KV| " + $l))) }
        foreach ($l in $err) { [void]$script:lines.Add((Ts ("  ERR| " + $l))) }
        Stop-Engines @('llama-server'); [void](Wait-EnginesGone @('llama-server') 60)
        Start-Sleep -Milliseconds 700
        $summary += [pscustomobject]@{ key=$key; ctx=$V.ctx; kvflags=($V.kv -join ' '); ready=$ready; load=[math]::Round($load,1); ded=$v.ded; shr=$v.shr; kvlines=@($kv); errors=@($err) }
        [void](Say ("  server gone: {0}; port open: {1}" -f (Wait-EnginesGone @('llama-server') 5), (Test-PortOpen $port)))
        Start-Sleep -Seconds 2
    }
} catch {
    [void](Say ("EXCEPTION: {0}" -f $_.ToString()))
} finally {
    Stop-Engines @('llama-server'); [void](Wait-EnginesGone @('llama-server') 60)
    $env:PATH = $path0
    $summary | ConvertTo-Json -Depth 6 | Set-Content (Join-Path $root ("logs\{0}.result.json" -f $Tag)) -Encoding utf8
    if (Lock-Release -mine $mine) { [void](Say 'LOCK RELEASED') } else { [void](Say ("LOCK NOT RELEASED (content: {0})" -f (Lock-State))) }
    $script:lines | Set-Content -Path $log -Encoding utf8
}
