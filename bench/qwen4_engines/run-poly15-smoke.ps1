# run-poly15-smoke.ps1 -- one 12-minute block, two clean 4k greedy runs on poly.15.
# Command: --no-draft --lookup 0, ctx 4096, prompt_ids.txt (517), max-new 128, fresh profile.
param(
    [string]$Tag = 'smoke4k_15a',
    [int]$LeaseMinutes = 12,
    [int]$WaitMinutes = 20
)
$ErrorActionPreference = 'Continue'
. (Join-Path $PSScriptRoot 'lib.ps1')
$root   = 'D:\Ai_Progs\Zluda\bench\qwen4_engines'
$odir   = Join-Path $root ("logs\{0}" -f $Tag)
$log    = Join-Path $root ("logs\{0}.log" -f $Tag)
$csvAll = Join-Path $root ("logs\{0}.sampler.csv" -f $Tag)
$owner  = 'strata-recipe'
New-Item -ItemType Directory -Force -Path $odir | Out-Null
Set-Content -Path $log -Value (Ts "block $Tag start") -Encoding utf8
function Say($m) { $l = Ts $m; Write-Host $l; Add-Content -Path $log -Value $l -Encoding utf8; return $l }

$exe = 'D:\Ai_Progs\polystrata-official\strata-poly.exe'
$exeDir = 'D:\Ai_Progs\polystrata-official'
$profSrc = 'D:\Ai_Progs\polystrata-official\profiles\qwen4exp-40x256.prof'
$SHARD1 = 'F:\models_llm\qwen4\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$SHARD2 = 'F:\models_llm\qwen4\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf'
$prompt = '@' + (Join-Path $root 'prompt_ids.txt')

$gate = Wait-CpuGate -MaxPct 20 -MinConsecutive 4 -WaitMinutes 15
[void](Say ("cpu gate: ok={0} last={1}% hist={2}" -f $gate.ok, $gate.pct, ($gate.hist -join '/')))
if (-not $gate.ok) { [void](Say 'ABORT: cpu gate never quiet'); exit 9 }
$stale = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match '^(strata-poly|qwen38|colibri|coli|llama-server)$' })
if ($stale.Count) { [void](Say ("STALE ENGINE PROCESSES: {0} -- killing" -f (($stale | ForEach-Object { "$($_.ProcessName):$($_.Id)" }) -join ','))); $stale | ForEach-Object { try { Stop-Process -Id $_.Id -Force } catch {} }; Start-Sleep -Seconds 3 }
$lockRes = Acquire-Lock -LeaseMinutes $LeaseMinutes -WaitMinutes $WaitMinutes -Owner $owner
if (-not $lockRes.ok) { [void](Say 'ABORT: no lock'); exit 9 }
$mine = $lockRes.line
[void](Say ("LOCK ACQUIRED: '{0}' {1}" -f $mine, $lockRes.note))
$blockStart = Get-Date
$results = @()
$sampler = $null
try {
    $os0 = Get-CimInstance Win32_OperatingSystem
    [void](Say ("before: freeRAM {0:N1} GiB / {1:N1} GiB, NPROC {2}" -f ($os0.FreePhysicalMemory/1MB), ($os0.TotalVisibleMemorySize/1MB), $NPROC))
    $sampler = Start-Sampler -Csv $csvAll -SampleSeconds 3 -ProcNamePattern 'strata-poly'
    Start-Sleep -Seconds 1
    Get-ChildItem Env: | Where-Object { $_.Name -like 'STRATA_*' } | ForEach-Object { Remove-Item ("Env:\" + $_.Name) -ErrorAction SilentlyContinue }
    $env:ROCBLAS_TENSILE_LIBPATH = 'F:\rocm\tensile-tuned'

    for ($i = 1; $i -le 2; $i++) {
        $outf = Join-Path $odir ("r{0}.stdout.log" -f $i)
        $errf = Join-Path $odir ("r{0}.stderr.log" -f $i)
        $profDst = Join-Path $odir ("r{0}.prof" -f $i)
        Copy-Item -LiteralPath $profSrc -Destination $profDst -Force
        $argv = @('--model', $SHARD1, '--shard', $SHARD2, '--max-context', '4096',
                  '--tokens', $prompt, '--max-new', '128', '--expert-profile', $profDst,
                  '--no-draft', '--lookup', '0')
        [void](Say ("RUN r{0}: `"{1}`" {2}" -f $i, $exe, ($argv -join ' ')))
        $t0 = Get-Date; $t0s = $t0.ToString('HH:mm:ss')
        $p = Start-Process -FilePath $exe -ArgumentList $argv -WorkingDirectory $exeDir -PassThru `
             -RedirectStandardOutput $outf -RedirectStandardError $errf -WindowStyle Hidden
        $nativeHandle = $null
        try { $nativeHandle = $p.Handle } catch { [void](Say ("  !! could not read handle: {0}" -f $_.Exception.Message)) }
        while (-not $p.HasExited) { Start-Sleep -Seconds 5; try { $p.Refresh() } catch { break } }
        $rc = $null
        try { $p.WaitForExit(); $rc = $p.ExitCode } catch { [void](Say ("  !! ExitCode read failed: {0}" -f $_.Exception.Message)) }
        if ($null -eq $rc) { try { $p.Refresh(); $rc = $p.ExitCode } catch {} }
        $wall = ((Get-Date) - $t0).TotalSeconds
        $lines = @()
        foreach ($f in @($errf, $outf)) { if (Test-Path $f) { $lines += @(Get-Content $f -ErrorAction SilentlyContinue) } }
        $report = $null
        foreach ($l in $lines) { if ($l -match '^prompt \d+ tokens') { $report = $l.Trim() } }
        foreach ($l in $lines) { if ($l.Trim().Length -gt 0) { Add-Content -Path $log -Value (Ts ("  | " + $l)) -Encoding utf8 } }
        [void](Say ("  EXIT r{0} code={1} wall={2:N1}s" -f $i, $rc, $wall))
        [void](Say ("  report r{0}: {1}" -f $i, $(if ($report) { $report } else { 'MISSING' })))
        $pp=$null; $tg=$null; $gen=$null; $pn=$null
        if ($report -match 'prompt (\d+) tokens ([\d\.]+) tok/s, generated (\d+) tokens ([\d\.]+) tok/s') {
            $pn=[int]$Matches[1]; $pp=[double]$Matches[2]; $gen=[int]$Matches[3]; $tg=[double]$Matches[4]
        }
        $ar = Sampler-Summary -Csv $csvAll -t0 $t0s -t1 $((Get-Date).ToString('HH:mm:ss'))
        $results += [pscustomobject]@{
            run = "r$i"; rc = $rc; wall_s = [math]::Round($wall,1); load_s = $null
            prompt_n = $pn; pp = $pp; gen = $gen; tg = $tg
            ded_peak = $(if($ar){$ar.ded_peak}else{$null}); shr_peak = $(if($ar){$ar.shr_peak}else{$null})
            bg_max = $(if($ar){$ar.bg_max}else{$null}); bg_mean = $(if($ar){$ar.bg_mean}else{$null})
            report_line = $report; lock_line = $mine
        }
        Start-Sleep -Seconds 2
    }
} catch {
    [void](Say ("EXCEPTION: {0}" -f $_.ToString()))
} finally {
    $left = @(Get-Process -Name 'strata-poly' -ErrorAction SilentlyContinue)
    if ($left.Count) { [void](Say ("WARNING: {0} strata-poly still running -- killing" -f $left.Count)); $left | ForEach-Object { try { Stop-Process -Id $_.Id -Force } catch {} } }
    Start-Sleep -Seconds 3
    if ($sampler) { Stop-Job $sampler -ErrorAction SilentlyContinue; Remove-Job $sampler -Force -ErrorAction SilentlyContinue }
    $sum = Sampler-Summary -Csv $csvAll -t0 '00:00:00' -t1 '99:99:99'
    if ($sum) { [void](Say ("OBSERVED (block): VRAM dedicated peak {0} MiB, WDDM shared peak {1} MiB, bg CPU max {2:N1}% mean {3:N1}% ({4} samples)" -f $sum.ded_peak, $sum.shr_peak, $sum.bg_max, $sum.bg_mean, $sum.n)) }
    $results | ConvertTo-Json -Depth 5 | Set-Content (Join-Path $root ("logs\{0}.result.json" -f $Tag)) -Encoding utf8
    $blockMins = [math]::Round(((Get-Date) - $blockStart).TotalMinutes, 1)
    [void](Say ("BLOCK total {0} min (lease {1} min)" -f $blockMins, $LeaseMinutes))
    if (Lock-Release $mine) { [void](Say 'LOCK RELEASED') } else { [void](Say ("LOCK NOT RELEASED (content: {0})" -f (Lock-State))) }
}
Write-Host ($results | ConvertTo-Json -Depth 5 -Compress)
