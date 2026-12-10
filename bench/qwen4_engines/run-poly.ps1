# run-poly.ps1 -- one GPU lock block of PolyStrata measurements (one-shot --tokens mode).
# Usage: & run-poly.ps1 -Tag poly-b1 -Variants 'nodraft,mtp3'
# PolyStrata has no HTTP server in this build (no /v1 strings, --serve speaks a pipe protocol),
# so the reproducible unit is the one-shot: --tokens @prompt_ids.txt --max-new 128.
# It prints its own report line to stderr:
#   prompt <n> tokens <pp> tok/s, generated <n> tokens <tg> tok/s (<mode>); experts from VRAM ...
#   strata-poly: loaded in <s> s; <n> of <n> routed experts in VRAM (...)
param(
    [Parameter(Mandatory=$true)][string]$Tag,
    [string]$Variants = 'nodraft,mtp3',
    [int]$LeaseMinutes = 12,
    [int]$WaitMinutes = 30,
    [int]$MaxNew = 128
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

$exe   = 'D:\Ai_Progs\polystrata\strata-poly.exe'
$exeDir = 'D:\Ai_Progs\polystrata'
$SHARD1 = 'F:\models_llm\qwen4\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$SHARD2 = 'F:\models_llm\qwen4\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf'
$IDS = '@' + (Join-Path $root 'prompt_ids.txt')
$common = @('--model', $SHARD1, '--shard', $SHARD2, '--max-context', '4096')
$PROFILE_SRC = 'D:\Ai_Progs\polystrata\profiles\qwen4exp-40x256.prof'

$gate = Wait-CpuGate -MaxPct 20 -MinConsecutive 4 -WaitMinutes $WaitMinutes
if (-not $gate.ok) { Write-Host 'CPU GATE TIMEOUT -- NOT MEASURED'; exit 7 }
[void](Say ("CPU GATE: 4 consecutive probes under 20% (history: {0})" -f ($gate.hist -join ',')))
$lk = Acquire-Lock -LeaseMinutes $LeaseMinutes
if (-not $lk.ok) { Write-Host 'ABORT: no lock'; exit 9 }
$mine = $lk.line
[void](Say ("LOCK ACQUIRED: '{0}' {1}" -f $mine, $lk.note))
[void](Say ("EXE: {0} (cwd {1})" -f $exe, $exeDir))
$os0 = Get-CimInstance Win32_OperatingSystem
[void](Say ("before: freeRAM {0:N1} GiB / {1:N1} GiB" -f ($os0.FreePhysicalMemory / 1MB), ($os0.TotalVisibleMemorySize / 1MB)))

$job = Start-Sampler -Csv $csv -SampleSeconds 3 -ProcNamePattern 'strata-poly'
$results = @()
try {
    foreach ($v in ($Variants -split ',')) {
        $v = $v.Trim()
        switch ($v) {
            'nodraft' { $extra = @('--no-draft') }
            'mtp3'    { $extra = @('--mtp-window', '3') }
            'default' { $extra = @() }
            default   { throw "unknown variant $v" }
        }
        $outf = Join-Path $odir ("{0}.{1}.stdout.log" -f $Tag, $v)
        $errf = Join-Path $odir ("{0}.{1}.stderr.log" -f $Tag, $v)
        # each variant gets its own copy of the shipped expert profile: the engine writes the
        # profile back on exit, and a profile warmed by variant 1 must not feed variant 2.
        $prof = Join-Path $odir ("{0}.{1}.prof" -f $Tag, $v)
        if (Test-Path $PROFILE_SRC) { Copy-Item $PROFILE_SRC $prof -Force }
        $argv = $common + @('--tokens', $IDS, '--max-new', "$MaxNew")
        if (Test-Path $prof) { $argv += @('--expert-profile', $prof) }
        $argv += $extra
        [void](Say ("VARIANT {0}" -f $v))
        [void](Say ("  CMD: `"{0}`" {1}" -f $exe, ($argv -join ' ')))
        $t0 = Get-Date
        $p = Start-Process -FilePath $exe -ArgumentList $argv -WorkingDirectory $exeDir -PassThru `
             -RedirectStandardOutput $outf -RedirectStandardError $errf -WindowStyle Hidden
        $lastCpu = -1; $lastChange = Get-Date; $stallFlag = $false
        while (-not $p.HasExited) {
            Start-Sleep -Seconds 5
            try { $p.Refresh() } catch { break }
            $cpu = 0.0; try { $cpu = $p.TotalProcessorTime.TotalSeconds } catch { }
            if ([math]::Abs($cpu - $lastCpu) -gt 0.5) { $lastCpu = $cpu; $lastChange = Get-Date }
            $stall = ((Get-Date) - $lastChange).TotalSeconds
            Write-Host (Ts ("  .. {0} elapsed {1:N0}s cpu {2:N1}s stall {3:N0}s" -f $v, ((Get-Date) - $t0).TotalSeconds, $cpu, $stall))
            if ($stall -gt 120) { [void](Say ("  !! STALL >120 s in {0} -- possible TDR/hang, killing" -f $v)); $stallFlag = $true; break }
        }
        if ($stallFlag) { try { Stop-Process -Id $p.Id -Force } catch { } }
        $rc = $p.ExitCode; if ($null -eq $rc) { $rc = 'n/a' }
        $wall = ((Get-Date) - $t0).TotalSeconds
        $t1 = Get-Date
        [void](Say ("  RUN END rc={0} wall={1:N1}s" -f $rc, $wall))
        $lines = @()
        foreach ($f in @($errf, $outf)) { if (Test-Path $f) { $lines += @(Get-Content $f -ErrorAction SilentlyContinue) } }
        foreach ($l in $lines) { if ($l.Trim().Length -gt 0) { [void]$script:lines.Add((Ts ("  | " + $l))) } }
        $load = $null; $pp = $null; $tg = $null; $gen = $null; $pn = $null; $mode = $null
        foreach ($l in $lines) {
            if ($l -match 'loaded in ([\d\.]+) s') { $load = [double]$Matches[1] }
            if ($l -match 'prompt (\d+) tokens [\d\.]+ tok/s, generated (\d+) tokens ([\d\.]+) tok/s \(([^\)]*)\)') {
                $pn = [int]$Matches[1]; $gen = [int]$Matches[2]; $tg = [double]$Matches[3]; $mode = $Matches[4]
            }
            if ($l -match 'prompt (\d+) tokens = (\d+) reused \+ (\d+) read in ([\d\.]+) ms \(([\d\.]+) tok/s\)') {
                $pn = [int]$Matches[1]; $pp = [double]$Matches[5]
            }
            if ($l -match 'prompt (\d+) tokens ([\d\.]+) tok/s') { if ($null -eq $pp) { $pn = [int]$Matches[1]; $pp = [double]$Matches[2] } }
        }
        $results += [pscustomobject]@{ variant = $v; rc = $rc; load = $load; prompt_n = $pn; pp = $pp; tg = $tg; generated = $gen; mode = $mode; wall = $wall; t_start = $t0; t_end = $t1 }
        $left = @(Get-Process -Name 'strata-poly' -ErrorAction SilentlyContinue)
        [void](Say ("  process gone: {0} strata-poly still running" -f $left.Count))
        Start-Sleep -Seconds 3
    }
} catch {
    [void](Say ("EXCEPTION: {0}" -f $_.ToString()))
} finally {
    Start-Sleep -Seconds 4
    Stop-Job $job -ErrorAction SilentlyContinue; Remove-Job $job -Force -ErrorAction SilentlyContinue
    $sum = Sampler-Summary -Csv $csv -t0 '00:00:00' -t1 '23:59:59'
    if ($sum) { [void](Say ("OBSERVED (block): VRAM dedicated peak {0} MiB, WDDM shared peak {1} MiB, background CPU max {2:N1}% mean {3:N1}% ({4} samples)" -f $sum.ded_peak, $sum.shr_peak, $sum.bg_max, $sum.bg_mean, $sum.n)) }
    $results | ConvertTo-Json -Depth 5 | Set-Content (Join-Path $root ("logs\{0}.result.json" -f $Tag)) -Encoding utf8
    if (Lock-Release -mine $mine) { [void](Say 'LOCK RELEASED') } else { [void](Say ("LOCK NOT RELEASED (content: {0})" -f (Lock-State))) }
    $script:lines | Set-Content -Path $log -Encoding utf8
}
foreach ($r in $results) { Write-Host ("{0} {1}: load={2} pp={3} tg={4} gen={5} mode={6} wall={7}" -f $Tag, $r.variant, $r.load, $r.pp, $r.tg, $r.generated, $r.mode, $r.wall) }
