# run-polylong.ps1 -- PolyStrata at 128k / 256k context: load probes and depth measurements.
# Owner: strata-longctx (2026-12-12).  Protocol: .rocmlibs\GPU_PROTOCOL.md + LOCK-RULES.md:
# atomic CreateNew lock, 12-minute lease, released at the end of the block, never renewed in place.
#
# Every run is one one-shot process: --tokens @FILE --max-new N.  A fresh copy of the expert profile
# per run (the engine writes it back on exit).  Nothing about the engine's own lines is rewritten:
# they are copied verbatim into logs\<Tag>\<Tag>.<run>.stderr.log and echoed into the block log.
#
# Run table (name -> ctx, prompt, max-new, extra argv), see $TABLE below.  -Runs picks them.
param(
    [Parameter(Mandatory=$true)][string]$Tag,
    [string]$Runs = 'p128',
    [int]$LeaseMinutes = 12,
    [int]$WaitMinutes = 30,
    [double]$BlockLimitMinutes = 10.5,
    [int]$StallSeconds = 420,
    [string]$PromptFile = 'D:\Ai_Progs\Zluda\bench\qwen4_engines\prompt_110k_ids.txt',
    [string]$Prompt32k  = 'D:\Ai_Progs\Zluda\bench\qwen4_engines\prompt_32k_ids.txt',
    [switch]$FreezeExperts,
    [switch]$NoProfile
)
$ErrorActionPreference = 'Continue'
. (Join-Path $PSScriptRoot 'lib.ps1')
$root = 'D:\Ai_Progs\Zluda\bench\qwen4_engines'
$odir = Join-Path $root ("logs\{0}" -f $Tag)
$log  = Join-Path $root ("logs\{0}.log" -f $Tag)
$csv  = Join-Path $root ("logs\{0}.sampler.csv" -f $Tag)
New-Item -ItemType Directory -Force -Path $odir | Out-Null
Set-Content -Path $log -Value (Ts "block $Tag start (runs $Runs)") -Encoding utf8
function Say($m) { $l = Ts $m; Write-Host $l; Add-Content -Path $log -Value $l -Encoding utf8; return $l }

$SHARD1 = 'F:\models_llm\qwen4\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$SHARD2 = 'F:\models_llm\qwen4\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf'
$exe    = 'D:\Ai_Progs\polystrata\strata-poly.exe'
$exeDir = 'D:\Ai_Progs\polystrata'
$profSrc = 'D:\Ai_Progs\polystrata\profiles\qwen4exp-40x256.prof'

# tokens:  'INLINE:1,2,3' or '@<path>'
$TABLE = @{
    # ---- load-only probes: 2-token prompt, 1 new token.  Does it allocate at all? -------------
    'p128'        = @{ ctx = 131072; tok = 'INLINE:9707,11';   new = 1;   extra = @() }
    'p256'        = @{ ctx = 262144; tok = 'INLINE:9707,11';   new = 1;   extra = @() }
    'p128whole'   = @{ ctx = 131072; tok = 'INLINE:9707,11';   new = 1;   extra = @('--kv-whole') }
    'p256whole'   = @{ ctx = 262144; tok = 'INLINE:9707,11';   new = 1;   extra = @('--kv-whole') }
    'p128q4w'     = @{ ctx = 131072; tok = 'INLINE:9707,11';   new = 1;   extra = @('--kv','q4_0','--kv-whole') }
    'p256q4w'     = @{ ctx = 262144; tok = 'INLINE:9707,11';   new = 1;   extra = @('--kv','q4_0','--kv-whole') }
    'p256q8w'     = @{ ctx = 262144; tok = 'INLINE:9707,11';   new = 1;   extra = @('--kv','q8_0','--kv-whole') }
    'p256basin'   = @{ ctx = 262144; tok = 'INLINE:9707,11';   new = 1;   extra = @('--basinkv') }
    'p128resid'   = @{ ctx = 131072; tok = 'INLINE:9707,11';   new = 1;   extra = @('--kv-resident','8192') }

    # ---- KV calibration: --kv-whole at several contexts; the expert count left in VRAM measures
    #      the KV cost, because everything else at load is identical between these runs ----------
    'w4k'         = @{ ctx = 4096;   tok = 'INLINE:9707,11';   new = 1;   extra = @('--kv-whole') }
    'w32k'        = @{ ctx = 32768;  tok = 'INLINE:9707,11';   new = 1;   extra = @('--kv-whole') }
    'w128q4'      = @{ ctx = 131072; tok = 'INLINE:9707,11';   new = 1;   extra = @('--kv','q4_0','--kv-whole') }
    'w256q4'      = @{ ctx = 262144; tok = 'INLINE:9707,11';   new = 1;   extra = @('--kv','q4_0','--kv-whole') }
    'w256q8'      = @{ ctx = 262144; tok = 'INLINE:9707,11';   new = 1;   extra = @('--kv','q8_0','--kv-whole') }
    'w128q8'      = @{ ctx = 131072; tok = 'INLINE:9707,11';   new = 1;   extra = @('--kv','q8_0','--kv-whole') }
    'w128q4b'     = @{ ctx = 131072; tok = 'INLINE:9707,11';   new = 1;   extra = @('--kv','q4_0','--kv-whole') }
    'w128f16b'    = @{ ctx = 131072; tok = 'INLINE:9707,11';   new = 1;   extra = @('--kv-whole') }
    'w128basin'   = @{ ctx = 131072; tok = 'INLINE:9707,11';   new = 1;   extra = @('--basinkv') }
    'w256basin'   = @{ ctx = 262144; tok = 'INLINE:9707,11';   new = 1;   extra = @('--basinkv') }

    # ---- depth runs: real long prompt, greedy control / MTP-2 --------------------------------
    'd128f16'     = @{ ctx = 131072; tok = '@110k';  new = 128; extra = @('--no-draft','--lookup','0') }
    'd128f16m'    = @{ ctx = 131072; tok = '@110k';  new = 128; extra = @('--mtp-window','2','--lookup','0') }
    'd128q4'      = @{ ctx = 131072; tok = '@110k';  new = 128; extra = @('--no-draft','--lookup','0','--kv','q4_0') }
    'd128q4m'     = @{ ctx = 131072; tok = '@110k';  new = 128; extra = @('--mtp-window','2','--lookup','0','--kv','q4_0') }
    'd128q8'      = @{ ctx = 131072; tok = '@110k';  new = 128; extra = @('--no-draft','--lookup','0','--kv','q8_0') }
    'd256q4'      = @{ ctx = 262144; tok = '@110k';  new = 128; extra = @('--no-draft','--lookup','0','--kv','q4_0') }
    'd256q4m'     = @{ ctx = 262144; tok = '@110k';  new = 128; extra = @('--mtp-window','2','--lookup','0','--kv','q4_0') }
    'd256f16'     = @{ ctx = 262144; tok = '@110k';  new = 128; extra = @('--no-draft','--lookup','0') }
    'd256basin'   = @{ ctx = 262144; tok = '@110k';  new = 128; extra = @('--no-draft','--lookup','0','--basinkv') }
    'd32f16'      = @{ ctx = 131072; tok = '@32k';   new = 128; extra = @('--no-draft','--lookup','0') }
    'd32f16m'     = @{ ctx = 131072; tok = '@32k';   new = 128; extra = @('--mtp-window','2','--lookup','0') }
    'd32q4'       = @{ ctx = 131072; tok = '@32k';   new = 128; extra = @('--no-draft','--lookup','0','--kv','q4_0') }

    # ---- BasinKV gate: 4k smoke + identity + top-5 (E1a / E4.1-2), frozen expert split -----------
    's_dense'     = @{ ctx = 4096; tok = '@517'; new = 128; extra = @('--no-draft','--lookup','0','--top-probs','5') }
    's_basin'     = @{ ctx = 4096; tok = '@517'; new = 128; extra = @('--no-draft','--lookup','0','--basinkv','--top-probs','5') }
    's_qsa'       = @{ ctx = 4096; tok = '@517'; new = 128; extra = @('--no-draft','--lookup','0','--basinkv','--basinkv-qsa','--top-probs','5') }
    's_basin4k'   = @{ ctx = 4096; tok = '@517'; new = 128; extra = @('--no-draft','--lookup','0','--basinkv','--basinkv-resident','4096','--top-probs','5') }

    # ---- E1b: 128k dense vs basinkv (dense already measured in block d128f16) ------------------
    'd128basin'   = @{ ctx = 131072; tok = '@110k'; new = 128; extra = @('--no-draft','--lookup','0','--basinkv') }
    'd128basinq'  = @{ ctx = 131072; tok = '@110k'; new = 128; extra = @('--no-draft','--lookup','0','--basinkv','--basinkv-qsa') }
    'd128basin4k' = @{ ctx = 131072; tok = '@110k'; new = 128; extra = @('--no-draft','--lookup','0','--basinkv','--basinkv-resident','4096') }

    # ---- E3: prefill tax at 32k, dense vs basinkv vs basinkv+STRATA_KV_PREFETCH ----------------
    't32dense'    = @{ ctx = 131072; tok = '@32k'; new = 16; extra = @('--no-draft','--lookup','0') }
    't32basin'    = @{ ctx = 131072; tok = '@32k'; new = 16; extra = @('--no-draft','--lookup','0','--basinkv') }
    't32basinpf'  = @{ ctx = 131072; tok = '@32k'; new = 16; extra = @('--no-draft','--lookup','0','--basinkv'); env = @{ STRATA_KV_PREFETCH = '1' } }
    'd32basinq'   = @{ ctx = 131072; tok = '@32k'; new = 128; extra = @('--no-draft','--lookup','0','--basinkv','--basinkv-qsa') }
    't32basinb2'  = @{ ctx = 131072; tok = '@32k'; new = 16; extra = @('--no-draft','--lookup','0','--basinkv','--prompt-batch','2048'); env = @{ STRATA_KV_PREFETCH = '1' } }
    't32densepf'  = @{ ctx = 131072; tok = '@32k'; new = 16; extra = @('--no-draft','--lookup','0'); env = @{ STRATA_KV_PREFETCH = '1' } }
}

function Resolve-Tok([string]$t) {
    if ($t -eq '@110k') { return '@' + $PromptFile }
    if ($t -eq '@32k')  { return '@' + $Prompt32k }
    if ($t -eq '@517')  { return '@' + (Join-Path $root 'prompt_ids.txt') }
    if ($t.StartsWith('@')) { return $t }
    return ($t -replace '^INLINE:', '')
}

# ---- CPU gate + lock ---------------------------------------------------------------------
$gate = Wait-CpuGate -MaxPct 20 -MinConsecutive 4 -WaitMinutes 15
[void](Say ("cpu gate: ok={0} last={1}% hist={2}" -f $gate.ok, $gate.pct, ($gate.hist -join '/')))
if (-not $gate.ok) { [void](Say 'ABORT: cpu gate never quiet'); exit 9 }
$stale = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match '^(strata-poly|qwen38|colibri|coli|llama-server)$' })
if ($stale.Count) { [void](Say ("STALE ENGINE PROCESSES: {0} -- killing" -f (($stale | ForEach-Object { "$($_.ProcessName):$($_.Id)" }) -join ','))); $stale | ForEach-Object { try { Stop-Process -Id $_.Id -Force } catch {} }; Start-Sleep -Seconds 3 }
$lockRes = Acquire-Lock -LeaseMinutes $LeaseMinutes -WaitMinutes $WaitMinutes -Owner 'strata-longctx'
if (-not $lockRes.ok) { [void](Say 'ABORT: no lock'); exit 9 }
$mine = $lockRes.line
[void](Say ("LOCK ACQUIRED: '{0}' {1}" -f $mine, $lockRes.note))

$blockStart = Get-Date
$results = @()
$sampler = $null
try {
    $os0 = Get-CimInstance Win32_OperatingSystem
    [void](Say ("before: freeRAM {0:N1} GiB / {1:N1} GiB, NPROC {2}" -f ($os0.FreePhysicalMemory/1MB), ($os0.TotalVisibleMemorySize/1MB), $NPROC))
    $sampler = Start-Sampler -Csv $csv -SampleSeconds 3 -ProcNamePattern 'strata-poly'
    Start-Sleep -Seconds 1

    foreach ($name in ($Runs -split ',' | Where-Object { $_.Trim() -ne '' } | ForEach-Object { $_.Trim() })) {
        if (-not $TABLE.ContainsKey($name)) { throw "unknown run $name" }
        if (((Get-Date) - $blockStart).TotalMinutes -gt $BlockLimitMinutes) { [void](Say 'BLOCK TIME LIMIT -- stopping before the lease expires'); break }
        $V = $TABLE[$name]
        $outf = Join-Path $odir ("{0}.{1}.stdout.log" -f $Tag, $name)
        $errf = Join-Path $odir ("{0}.{1}.stderr.log" -f $Tag, $name)
        $argv = @('--model', $SHARD1, '--shard', $SHARD2, '--max-context', "$($V.ctx)",
                  '--tokens', (Resolve-Tok $V.tok), '--max-new', "$($V.new)")
        if (-not $NoProfile) {
            $profDst = Join-Path $odir ("{0}.{1}.prof" -f $Tag, $name)
            Copy-Item -LiteralPath $profSrc -Destination $profDst -Force
            if (-not (Test-Path $profDst)) { [void](Say ("  !! profile copy FAILED for {0} -- aborting block" -f $name)); break }
            $argv += @('--expert-profile', $profDst)
        }
        $argv += $V.extra
        [void](Say ("RUN {0} ctx {1} max-new {2}  lock='{3}'" -f $name, $V.ctx, $V.new, (Lock-State)))
        [void](Say ("  CMD: `"{0}`" {1}" -f $exe, ($argv -join ' ')))
        $t0 = Get-Date; $t0s = $t0.ToString('HH:mm:ss')
        if ($FreezeExperts) { $env:STRATA_FREEZE_EXPERTS = '1' } else { Remove-Item Env:\STRATA_FREEZE_EXPERTS -ErrorAction SilentlyContinue }
        Remove-Item Env:\STRATA_KV_PREFETCH -ErrorAction SilentlyContinue
        $envNote = @()
        if ($V.ContainsKey('env')) { foreach ($k in $V.env.Keys) { Set-Item -Path ("Env:\" + $k) -Value $V.env[$k]; $envNote += ("{0}={1}" -f $k, $V.env[$k]) } }
        [void](Say ("  env: FREEZE_EXPERTS=[{0}] {1}" -f $(if ($FreezeExperts) { '1' } else { '' }), ($envNote -join ' ')))
        $p = Start-Process -FilePath $exe -ArgumentList $argv -WorkingDirectory $exeDir -PassThru `
             -RedirectStandardOutput $outf -RedirectStandardError $errf -WindowStyle Hidden
        $lastCpu = -1.0; $lastChange = Get-Date; $stallFlag = $false
        while (-not $p.HasExited) {
            Start-Sleep -Seconds 5
            try { $p.Refresh() } catch { break }
            $cpu = 0.0; try { $cpu = $p.TotalProcessorTime.TotalSeconds } catch {}
            if ([math]::Abs($cpu - $lastCpu) -gt 0.5) { $lastCpu = $cpu; $lastChange = Get-Date }
            if (((Get-Date) - $lastChange).TotalSeconds -gt $StallSeconds) { [void](Say ("  !! STALL >{0} s in {1}" -f $StallSeconds, $name)); $stallFlag = $true; break }
        }
        if ($stallFlag) { try { Stop-Process -Id $p.Id -Force } catch {} }
        $rc = 'n/a'; try { if ($p.HasExited) { $rc = $p.ExitCode } } catch {}
        $wall = ((Get-Date) - $t0).TotalSeconds
        $lines = @()
        foreach ($f in @($errf, $outf)) { if (Test-Path $f) { $lines += @(Get-Content $f -ErrorAction SilentlyContinue) } }
        $report = $null
        foreach ($l in $lines) { if ($l -match '^prompt \d+ tokens') { $report = $l.Trim() } }
        foreach ($l in $lines) { if ($l.Trim().Length -gt 0) { Add-Content -Path $log -Value (Ts ("  | " + $l)) -Encoding utf8 } }
        [void](Say ("  RUN END rc={0} wall={1:N1}s report={2}" -f $rc, $wall, $(if($report){'yes'}else{'NO REPORT LINE'})))

        $pp=$null; $tg=$null; $gen=$null; $pn=$null; $mode=$null; $load=$null; $experts=$null; $acc=$null; $att=$null
        $kvline=$null; $cacheline=$null; $devline=$null
        foreach ($l in $lines) {
            if ($l -match 'loaded in ([\d\.]+) s') { $load = [double]$Matches[1] }
            if ($l -match '(\d+) of (\d+) routed experts in VRAM') { $experts = ($Matches[1] + '/' + $Matches[2]) }
            if ($l -match 'prompt (\d+) tokens ([\d\.]+) tok/s, generated (\d+) tokens ([\d\.]+) tok/s \(([^\)]*)\)') {
                $pn=[int]$Matches[1]; $pp=[double]$Matches[2]; $gen=[int]$Matches[3]; $tg=[double]$Matches[4]; $mode=$Matches[5] }
            if ($l -match '(\d+) of (\d+) guessed tokens right') { $acc=[int]$Matches[1]; $att=[int]$Matches[2] }
            if ($l -match 'GPU device|Windows budget') { $devline = $l.Trim() }
            if ($l -match '(?i)\bkv\b|cache|context') { if (-not $kvline) { $kvline = $l.Trim() } }
        }
        # first cache-related line is crude -- keep every line matching 'context' too
        $cacheLines = @($lines | Where-Object { $_ -match '(?i)context|kv|cache' } | ForEach-Object { $_.Trim() } | Select-Object -First 12)
        $idsf = Join-Path $odir ("{0}.{1}.ids" -f $Tag, $name)
        $idList = @()
        if (Test-Path $outf) { $raw = (Get-Content $outf -Raw -ErrorAction SilentlyContinue); if ($null -ne $raw) { Set-Content -Path $idsf -Value $raw -Encoding ascii -NoNewline; $idList = @($raw.Trim() -split ',' | Where-Object { $_.Trim() -ne '' } | ForEach-Object { [int]$_.Trim() }) } }
        $ar = Sampler-Summary -Csv $csv -t0 $t0s -t1 $((Get-Date).ToString('HH:mm:ss'))
        $lockNow = Lock-State; $contam = ''
        if ($lockNow -ne $mine) { $contam = "LOCK CHANGED/lost: '$lockNow'"; [void](Say ("  !! {0}" -f $contam)) }
        $results += [pscustomobject]@{
            tag=$Tag; run=$name; ctx=$V.ctx; extra=($V.extra -join ' '); rc=$rc; wall_s=[math]::Round($wall,1)
            load_s=$load; prompt_n=$pn; pp=$pp; gen=$gen; tg=$tg; mode=$mode; accepted=$acc; attempted=$att
            experts_vram=$experts; ded_peak=$(if($ar){$ar.ded_peak}else{$null}); shr_peak=$(if($ar){$ar.shr_peak}else{$null})
            bg_max=$(if($ar){$ar.bg_max}else{$null}); bg_mean=$(if($ar){$ar.bg_mean}else{$null}); nsamp=$(if($ar){$ar.n}else{0})
            report_line=$report; n_ids=$idList.Count; ids=($idList -join ','); contam=$contam; cache_lines=$cacheLines
        }
        $left = @(Get-Process -Name 'strata-poly' -ErrorAction SilentlyContinue)
        if ($left.Count) { [void](Say ("  WARNING: {0} strata-poly still running -- killing" -f $left.Count)); $left | ForEach-Object { try { Stop-Process -Id $_.Id -Force } catch {} } }
        Start-Sleep -Seconds 3
    }
} catch {
    [void](Say ("EXCEPTION: {0}" -f $_.ToString()))
} finally {
    Stop-Process -Name 'strata-poly' -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 4
    if ($sampler) { Stop-Job $sampler -ErrorAction SilentlyContinue; Remove-Job $sampler -Force -ErrorAction SilentlyContinue }
    $sum = Sampler-Summary -Csv $csv -t0 '00:00:00' -t1 '99:99:99'
    if ($sum) { [void](Say ("OBSERVED (block): VRAM dedicated peak {0} MiB, WDDM shared peak {1} MiB, bg CPU max {2:N1}% mean {3:N1}% ({4} samples)" -f $sum.ded_peak, $sum.shr_peak, $sum.bg_max, $sum.bg_mean, $sum.n)) }
    $results | ConvertTo-Json -Depth 5 | Set-Content (Join-Path $root ("logs\{0}.result.json" -f $Tag)) -Encoding utf8
    if (Lock-Release $mine) { [void](Say 'LOCK RELEASED') } else { [void](Say ("LOCK NOT RELEASED (content: {0})" -f (Lock-State))) }
}
foreach ($r in $results) {
    Write-Host ("{0}/{1} ctx={2} rc={3} wall={4}s load={5}s prompt={6} pp={7} tg={8} acc={9}/{10} ded={11} shr={12}" -f `
        $r.tag,$r.run,$r.ctx,$r.rc,$r.wall_s,$r.load_s,$r.prompt_n,$r.pp,$r.tg,$r.accepted,$r.attempted,$r.ded_peak,$r.shr_peak)
}

