# run-llamasrv.ps1 -- one GPU lock block of llama-server measurements.
# A block is a comma-separated list of RUN KEYS; each key = one fresh server process = one
# measurement point. The key table below is the whole protocol surface:
#
#   v4      llama.cpp Vulkan    ctx  4096, f16 KV, -fa 1, no speculation
#   v4m     llama.cpp Vulkan    ctx  4096, f16 KV, -fa 1, --spec-type draft-mtp --spec-draft-n-max 3
#   v32     llama.cpp Vulkan    ctx 32768, f16 KV, -fa 1, no speculation
#   h4      llama.cpp HIP       ctx  4096, f16 KV, -fa 1, no speculation
#   h4m     llama.cpp HIP       ctx  4096, f16 KV, -fa 1, MTP-3
#   h32     llama.cpp HIP       ctx 32768, f16 KV, -fa 1, no speculation
#   h32q    llama.cpp HIP       ctx 32768, q4_0 KV (-ctk/-ctv q4_0), -fa 1
#   h32qm   llama.cpp HIP       ctx 32768, q4_0 KV, MTP-3
#   h32fa0  llama.cpp HIP       ctx 32768, q4_0 KV, -fa 0 (flash-attention control)
#
# Usage: & run-llamasrv.ps1 -Tag v4-pair -Runs 'v4,h4,v4,h4'
param(
    [Parameter(Mandatory=$true)][string]$Tag,
    [Parameter(Mandatory=$true)][string]$Runs,
    [int]$LeaseMinutes = 12,
    [int]$WaitMinutes = 30,
    [int]$NPredict = 128,
    [Alias('Owner')][string]$LockOwner = 'qwen4-32k'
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
function Get-TextHash([string]$s) {
    if ([string]::IsNullOrEmpty($s)) { return '' }
    $sha = [System.Security.Cryptography.SHA256]::Create()
    $h = $sha.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($s))
    return ([System.BitConverter]::ToString($h) -replace '-', '').Substring(0, 16)
}

$MODEL  = 'F:\models_llm\qwen4\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$PROMPT = Get-Content (Join-Path $root 'prompt.txt') -Raw
$VK = 'C:\Users\doman\.lmstudio\extensions\backends\llama.cpp-win-x86_64-vulkan-avx2-2.86.0\llama-server.exe'
$HIP = 'D:\Ai_Progs\llama.cpp\build-scratch\srv-msvc\llama-server.exe'

# key -> backend, ctx, kv flags, spec flags, fa
# key -> backend, ctx, KV flags, spec flags, fa, ncmoe
# NOTE (2026-12-10, machine owner + lead): the 32k Vulkan configuration that was actually
# measured on this box is q4_0 KV, so both backends are compared at 32k with q4_0 KV.
$TABLE = @{
    'v4'      = @{ be = 'vulkan'; ctx = 4096;  kv = @();                            spec = @();                                                   fa = '1'; ncmoe = 28; note = 'ctx 4096 f16 KV' }
    'v4m'     = @{ be = 'vulkan'; ctx = 4096;  kv = @();                            spec = @('--spec-type','draft-mtp','--spec-draft-n-max','3'); fa = '1'; ncmoe = 28; note = 'ctx 4096 f16 KV MTP-3' }
    'v32'     = @{ be = 'vulkan'; ctx = 32768; kv = @();                            spec = @();                                                   fa = '1'; ncmoe = 28; note = 'ctx 32768 f16 KV' }
    'v32i'    = @{ be = 'vulkan'; ctx = 32768; kv = @();                            spec = @();                                                   fa = '1'; ncmoe = 28; note = 'ctx 32768 f16 KV (repeat)' }
    'v32fa0'  = @{ be = 'vulkan'; ctx = 32768; kv = @();                            spec = @();                                                   fa = '0'; ncmoe = 28; note = 'ctx 32768 f16 KV -fa 0' }
    'v32q'    = @{ be = 'vulkan'; ctx = 32768; kv = @('-ctk','q4_0','-ctv','q4_0'); spec = @();                                                   fa = '1'; ncmoe = 28; note = 'ctx 32768 q4_0 KV' }
    'v32q34'  = @{ be = 'vulkan'; ctx = 32768; kv = @('-ctk','q4_0','-ctv','q4_0'); spec = @();                                                   fa = '1'; ncmoe = 34; note = 'ctx 32768 q4_0 KV -ncmoe 34' }
    'v32q40'  = @{ be = 'vulkan'; ctx = 32768; kv = @('-ctk','q4_0','-ctv','q4_0'); spec = @();                                                   fa = '1'; ncmoe = 40; note = 'ctx 32768 q4_0 KV -ncmoe 40' }
    'v32qfa0' = @{ be = 'vulkan'; ctx = 32768; kv = @('-ctk','q4_0','-ctv','q4_0'); spec = @();                                                   fa = '0'; ncmoe = 28; note = 'ctx 32768 q4_0 KV -fa 0' }
    'v32qm'   = @{ be = 'vulkan'; ctx = 32768; kv = @('-ctk','q4_0','-ctv','q4_0'); spec = @('--spec-type','draft-mtp','--spec-draft-n-max','3'); fa = '1'; ncmoe = 28; note = 'ctx 32768 q4_0 KV MTP-3' }
    'h4'      = @{ be = 'hip';    ctx = 4096;  kv = @();                            spec = @();                                                   fa = '1'; ncmoe = 28; note = 'ctx 4096 f16 KV' }
    'h4m'     = @{ be = 'hip';    ctx = 4096;  kv = @();                            spec = @('--spec-type','draft-mtp','--spec-draft-n-max','3'); fa = '1'; ncmoe = 28; note = 'ctx 4096 f16 KV MTP-3' }
    'h32qf16' = @{ be = 'hip';    ctx = 32768; kv = @();                            spec = @();                                                   fa = '1'; ncmoe = 28; note = 'ctx 32768 f16 KV' }
    'h32q'    = @{ be = 'hip';    ctx = 32768; kv = @('-ctk','q4_0','-ctv','q4_0'); spec = @();                                                   fa = '1'; ncmoe = 28; note = 'ctx 32768 q4_0 KV' }
    'h32q30'  = @{ be = 'hip';    ctx = 32768; kv = @('-ctk','q4_0','-ctv','q4_0'); spec = @();                                                   fa = '1'; ncmoe = 30; note = 'ctx 32768 q4_0 KV -ncmoe 30' }
    'h32q30m' = @{ be = 'hip';    ctx = 32768; kv = @('-ctk','q4_0','-ctv','q4_0'); spec = @('--spec-type','draft-mtp','--spec-draft-n-max','3'); fa = '1'; ncmoe = 30; note = 'ctx 32768 q4_0 KV -ncmoe 30 MTP-3' }
    'h32qfa0' = @{ be = 'hip';    ctx = 32768; kv = @('-ctk','q4_0','-ctv','q4_0'); spec = @();                                                   fa = '0'; ncmoe = 30; note = 'ctx 32768 q4_0 KV -fa 0' }
    # --- 2026-12-11, qwen4-32k: context sweep with the SAME KV type at both ends, so the
    # tg(4k)/tg(32k) column is not polluted by a KV-type change (old v4/h4 are f16 KV).
    'v4q'     = @{ be = 'vulkan'; ctx = 4096;  kv = @('-ctk','q4_0','-ctv','q4_0'); spec = @();                                                   fa = '1'; ncmoe = 28; note = 'ctx 4096 q4_0 KV' }
    'v8q'     = @{ be = 'vulkan'; ctx = 8192;  kv = @('-ctk','q4_0','-ctv','q4_0'); spec = @();                                                   fa = '1'; ncmoe = 28; note = 'ctx 8192 q4_0 KV' }
    'v16q'    = @{ be = 'vulkan'; ctx = 16384; kv = @('-ctk','q4_0','-ctv','q4_0'); spec = @();                                                   fa = '1'; ncmoe = 28; note = 'ctx 16384 q4_0 KV' }
    'h4q'     = @{ be = 'hip';    ctx = 4096;  kv = @('-ctk','q4_0','-ctv','q4_0'); spec = @();                                                   fa = '1'; ncmoe = 28; note = 'ctx 4096 q4_0 KV' }
    'h8q'     = @{ be = 'hip';    ctx = 8192;  kv = @('-ctk','q4_0','-ctv','q4_0'); spec = @();                                                   fa = '1'; ncmoe = 28; note = 'ctx 8192 q4_0 KV' }
    'h16q'    = @{ be = 'hip';    ctx = 16384; kv = @('-ctk','q4_0','-ctv','q4_0'); spec = @();                                                   fa = '1'; ncmoe = 28; note = 'ctx 16384 q4_0 KV' }
    'h32qm'   = @{ be = 'hip';    ctx = 32768; kv = @('-ctk','q4_0','-ctv','q4_0'); spec = @('--spec-type','draft-mtp','--spec-draft-n-max','3'); fa = '1'; ncmoe = 28; note = 'ctx 32768 q4_0 KV MTP-3' }
}

function Test-PortOpen([int]$Port) {
    $c = New-Object System.Net.Sockets.TcpClient
    try { $iar = $c.BeginConnect('127.0.0.1', $Port, $null, $null); if ($iar.AsyncWaitHandle.WaitOne(400)) { $c.EndConnect($iar); return $true }; return $false }
    catch { return $false } finally { $c.Close() }
}
function Wait-EnginesGone([string[]]$Names, [int]$TimeoutSec = 90) {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    while ($sw.Elapsed.TotalSeconds -lt $TimeoutSec) {
        $n = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $Names -contains $_.ProcessName }).Count
        if ($n -eq 0) { return $true }; Start-Sleep -Milliseconds 500
    }
    return $false
}
function Stop-Engines([string[]]$Names) {
    Get-Process -ErrorAction SilentlyContinue | Where-Object { $Names -contains $_.ProcessName } | ForEach-Object {
        try { Stop-Process -Id $_.Id -Force -ErrorAction Stop; Write-Host (Ts ("  killed {0} pid {1}" -f $_.ProcessName, $_.Id)) } catch { } }
}

$gate = Wait-CpuGate -MaxPct 20 -MinConsecutive 4 -WaitMinutes $WaitMinutes
if (-not $gate.ok) { Write-Host 'CPU GATE TIMEOUT -- NOT MEASURED'; exit 7 }
[void](Say ("CPU GATE: 4 consecutive probes under 20% (history: {0})" -f ($gate.hist -join ',')))
$lk = Acquire-Lock -LeaseMinutes $LeaseMinutes -Owner $LockOwner
if (-not $lk.ok) { Write-Host 'ABORT: no lock'; exit 9 }
$mine = $lk.line
[void](Say ("LOCK ACQUIRED: '{0}' {1}" -f $mine, $lk.note))

$stale = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match '^(llama-server|llama-completion|strata-poly|qwen38|colibri)$' })
if ($stale.Count) { [void](Say ("STALE ENGINE PROCESSES AT BLOCK START: {0} -- killing" -f (($stale | ForEach-Object { "$($_.ProcessName):$($_.Id)" }) -join ','))); Stop-Engines @('llama-server','llama-completion','strata-poly','qwen38','colibri'); [void](Wait-EnginesGone @('llama-server','strata-poly','qwen38') 60) }
$os0 = Get-CimInstance Win32_OperatingSystem
[void](Say ("before: freeRAM {0:N1} GiB / {1:N1} GiB" -f ($os0.FreePhysicalMemory / 1MB), ($os0.TotalVisibleMemorySize / 1MB)))

$job = Start-Sampler -Csv $csv -SampleSeconds 3 -ProcNamePattern 'llama-server'
$path0 = $env:PATH
$blockStart = Get-Date
$results = @()
$portBase = 8200 + (Get-Random -Minimum 0 -Maximum 300)
try {
    $i = 0
    foreach ($key in ($Runs -split ',')) {
        $key = $key.Trim(); $i++
        if (((Get-Date) - $blockStart).TotalMinutes -gt 10) { [void](Say 'BLOCK TIME LIMIT -- stopping before the lease expires'); break }
        if ((Lock-State) -ne $mine) { [void](Say ("LOCK LOST/OVERWRITTEN mid-block (now: {0}) -- aborting this block, numbers would be shared-GPU garbage" -f (Lock-State))); break }
        $fg = ForeignGpuProcs
        if ($fg -ne 0) { [void](Say ("FOREIGN GPU PROCESSES RUNNING: {0} -- aborting this block" -f $fg)); break }
        if (-not $TABLE.ContainsKey($key)) { throw "unknown run key $key" }
        $V = $TABLE[$key]
        if ($V.be -eq 'vulkan') { $exe = $VK; $exeDir = Split-Path $VK; $envNote = 'vulkan: LM Studio stock llama.cpp vulkan-avx2 2.86.0 (commit 59b7165)' }
        else {
            $exe = $HIP; $exeDir = 'D:\Ai_Progs\llama.cpp\build-scratch\srv-msvc'
            $env:PATH = 'D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\llama.cpp\build-scratch\bin;' + $path0
            $env:ROCBLAS_TENSILE_LIBPATH = 'F:\rocm\tensile-tuned'
            $envNote = 'hip: rocblas.stock first in PATH, ROCBLAS_TENSILE_LIBPATH=F:\rocm\tensile-tuned'
        }
        $port = $portBase + $i
        if (Test-PortOpen $port) { throw "port $port already open before start -- refusing to measure" }
        $outf = Join-Path $odir ("{0}.{1}.stdout.log" -f $Tag, $key)
        $errf = Join-Path $odir ("{0}.{1}.stderr.log" -f $Tag, $key)
        $rawf = Join-Path $odir ("{0}.{1}.sse.txt" -f $Tag, $key)
        Remove-Item $errf -Force -ErrorAction SilentlyContinue
        $argv = @('-m', $MODEL, '-ngl', '99', '-ncmoe', "$($V.ncmoe)", '-fa', $V.fa, '-c', "$($V.ctx)", '-np', '1', '-n', "$NPredict", '--temp', '0', '--host', '127.0.0.1', '--no-webui', '--port', "$port")
        if ($V.be -eq 'hip') { $argv += @('-lm', 'mmap') }
        $argv += $V.kv + $V.spec
        if ($V.ContainsKey('extra')) { $argv += $V.extra }
        [void](Say ("RUN {0} [{1}] (port {2})" -f $key, $V.note, $port))
        [void](Say ("  ENGINE: {0}" -f $envNote))
        [void](Say ("  CMD: `"{0}`" {1}" -f $exe, ($argv -join ' ')))
        $t0 = Get-Date
        $p = Start-Process -FilePath $exe -ArgumentList $argv -WorkingDirectory $exeDir -PassThru -RedirectStandardOutput $outf -RedirectStandardError $errf -WindowStyle Hidden
        $load = $null; $sw = [System.Diagnostics.Stopwatch]::StartNew()
        while ($sw.Elapsed.TotalSeconds -lt 900) {
            Start-Sleep -Milliseconds 300
            try { $p.Refresh(); if ($p.HasExited) { break } } catch { }
            if (Test-Path $errf) {
                $hit = Select-String -Path $errf -Pattern ("listening on http://127\.0\.0\.1:" + $port) -ErrorAction SilentlyContinue | Select-Object -First 1
                if ($hit) { $load = ((Get-Date) - $t0).TotalSeconds; break }
            }
        }
        if ($null -eq $load) {
            [void](Say ("  SERVER FAILED TO BECOME READY (see {0})" -f $errf))
            foreach ($l in @(Get-Content $errf -Tail 30 -ErrorAction SilentlyContinue)) { [void]$script:lines.Add((Ts ("  ERR| " + $l))) }
            Stop-Engines @('llama-server'); [void](Wait-EnginesGone @('llama-server') 60)
            $results += [pscustomobject]@{ key = $key; note = $V.note; ok = $false }
            continue
        }
        $base = "http://127.0.0.1:$port"
        $w = Invoke-Completion -Base $base -Prompt $PROMPT -NPredict $NPredict -OutRaw ''
        [void](Say ("  LOAD {0:N2} s ; WARMUP (discarded) {1} chunks, ttft {2:N0} ms" -f $load, $w.n_chunks, $w.ttft_ms))
        Get-Content $errf -ErrorAction SilentlyContinue | Set-Content (Join-Path $odir ("{0}.{1}.warm.stderr.txt" -f $Tag, $key)) -Encoding utf8
        Start-Sleep -Milliseconds 800
        $t1 = Get-Date
        $m = Invoke-Completion -Base $base -Prompt $PROMPT -NPredict $NPredict -OutRaw $rawf
        $t2 = Get-Date
        $wall = ((Get-Date) - $t0).TotalSeconds
        $txt = @(Get-Content $errf -ErrorAction SilentlyContinue)
        $pp = $null; $tg = $null; $tg3 = $null; $pn = $null; $gn = $null; $draft = $null; $ncmoeLine = $null; $kvLine = $null
        $kvs = New-Object System.Collections.ArrayList
        foreach ($l in $txt) {
            if ($l -match 'prompt eval time =\s*([\d\.]+) ms /\s*(\d+) tokens \(.*?([\d\.]+) tokens per second\)') { $pn = [int]$Matches[2]; $pp = [double]$Matches[3] }
            if ($l -match 'eval time =\s*([\d\.]+) ms /\s*(\d+) tokens \(.*?([\d\.]+) tokens per second\)') { $gn = [int]$Matches[2]; $tg = [double]$Matches[3] }
            if ($l -match 'tg =\s*([\d\.]+) t/s, tg_3s =\s*([\d\.]+) t/s') { $tg = [double]$Matches[1]; $tg3 = [double]$Matches[2] }
            if ($l -match 'draft acceptance') { $draft = $l.Trim() }
            if ($l -match 'n_cpu_moe|offloaded.*to GPU') { if (-not $ncmoeLine) { $ncmoeLine = $l.Trim() } }
            if ($l -match 'KV buffer size|KV self size|K \((q4_0|q5_0|q8_0|f16|bf16|f32|q4_1|iq4_nl)\)|kv cache') { [void]$kvs.Add($l.Trim()); if (-not $kvLine) { $kvLine = $l.Trim() } }
        }
        [void](Say ("  ENGINE REPORT: prompt {0} tok = {1} tok/s ; decode {2} tok/s ; tg_3s {3} tok/s" -f $pn, $pp, $tg, $tg3))
        if ($draft) { [void](Say ("  DRAFT: {0}" -f $draft)) }
        if ($ncmoeLine) { [void]$script:lines.Add((Ts ("  LOG| " + $ncmoeLine))) }
        foreach ($k in @($kvs | Select-Object -First 6)) { [void]$script:lines.Add((Ts ("  KV| " + $k))) }
        $arr = @($m.arrivals); $ss = $null
        if ($arr.Count -gt 40) { $a = 32; $b = $arr.Count - 1; $ss = ($b - $a) / (($arr[$b] - $arr[$a]) / 1000.0) }
        [void](Say ("  ARRIVALS: {0} chunks, steady after 32 = {1} tok/s ; wall {2:N1} s" -f $m.n_chunks, $ss, $wall))
        $results += [pscustomobject]@{ key = $key; note = $V.note; be = $V.be; ctx = $V.ctx; ok = $true; port = $port
            ncmoe = $V.ncmoe; fa = $V.fa; kv = ($V.kv -join ' '); spec = ($V.spec -join ' ')
            load = $load; wall = $wall; prompt_n = $pn; pp = $pp; tg = $tg; tg_3s = $tg3; tg_arr = $ss; gen_n = $gn; chunks = $m.n_chunks
            draft = $draft; kvlog = @($kvs); text = $m.text; text_hash = (Get-TextHash $m.text)
            t_start = $t0; t_end = $t2 }
        Stop-Engines @('llama-server'); $gone = Wait-EnginesGone @('llama-server') 90
        Start-Sleep -Milliseconds 500
        [void](Say ("  server gone: {0}; port open: {1}" -f $gone, (Test-PortOpen $port)))
        Start-Sleep -Seconds 2
    }
} catch {
    [void](Say ("EXCEPTION: {0}" -f $_.ToString()))
} finally {
    Stop-Engines @('llama-server'); [void](Wait-EnginesGone @('llama-server') 60)
    Start-Sleep -Seconds 4
    $env:PATH = $path0
    Stop-Job $job -ErrorAction SilentlyContinue; Remove-Job $job -Force -ErrorAction SilentlyContinue
    $sum = Sampler-Summary -Csv $csv -t0 '00:00:00' -t1 '23:59:59'
    if ($sum) { [void](Say ("OBSERVED (block): VRAM dedicated peak {0} MiB, WDDM shared peak {1} MiB, background CPU max {2:N1}% mean {3:N1}% ({4} samples)" -f $sum.ded_peak, $sum.shr_peak, $sum.bg_max, $sum.bg_mean, $sum.n)) }
    foreach ($r in $results) {
        if (-not $r.ok) { continue }
        $win = Sampler-Summary -Csv $csv -t0 $r.t_start.ToString('HH:mm:ss') -t1 $r.t_end.ToString('HH:mm:ss')
        if ($win) { [void](Say ("RUN VRAM {0}: dedicated peak {1} MiB, shared peak {2} MiB ({3} samples)" -f $r.key, $win.ded_peak, $win.shr_peak, $win.n)) }
    }
    $results | ConvertTo-Json -Depth 5 | Set-Content (Join-Path $root ("logs\{0}.result.json" -f $Tag)) -Encoding utf8
    if (Lock-Release -mine $mine) { [void](Say 'LOCK RELEASED') } else { [void](Say ("LOCK NOT RELEASED (content: {0})" -f (Lock-State))) }
    $script:lines | Set-Content -Path $log -Encoding utf8
}
foreach ($r in $results) { Write-Host ("{0} {1}: load={2} pp={3} tg={4} tg3={5} wall={6}" -f $Tag, $r.key, $r.load, $r.pp, $r.tg, $r.tg_3s, $r.wall) }



