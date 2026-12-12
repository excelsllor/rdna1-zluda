# run-polysweep.ps1 -- one atomic GPU lock block of PolyStrata draft-depth measurements.
# Owner: mtp-sweep2 (2026-12-12).  Protocol: .rocmlibs\GPU_PROTOCOL.md + LOCK-RULES.md.
#
# Variants (all also get --lookup 0 unless noted):
#   nodraft   --no-draft --lookup 0        THE plain-greedy control (no drafting at all)
#   lookup0   --lookup 0                   engine default -> MTP window defaults to 8 on Qwen4
#   default   (nothing)                    engine as shipped: MTP-8 + n-gram lookup 3
#   mtp<N>    --mtp-window N               N in 1..8
#
# Everything the engine prints is kept verbatim in logs\<Tag>\<Tag>.<variant>.stderr.log; the
# generated token ids are kept in <Tag>.<variant>.ids for the identity diff.  The report line is
# parsed but never rewritten: "REPORT LINE:" in the block log is the raw text.
param(
    [Parameter(Mandatory=$true)][string]$Tag,
    [int]$Ctx = 4096,
    [string]$Variants = 'nodraft,lookup0',
    [int]$MaxNew = 128,
    [int]$EosIds = 0,
    [int]$LeaseMinutes = 12,
    [int]$WaitMinutes = 25,
    [double]$BlockLimitMinutes = 10.5,
    [string]$Warmup = '',
    [switch]$FreezeExperts,
    [int]$TargetClean = 2,
    [int]$MaxReps = 5,
    [double]$BgMaxPct = 25,
    [double]$PpMin = 185,
    [double]$CpuMsMax = 99
)
$ErrorActionPreference = 'Continue'
. (Join-Path $PSScriptRoot 'lib.ps1')
$root = 'D:\Ai_Progs\Zluda\bench\qwen4_engines'
$odir = Join-Path $root ("logs\{0}" -f $Tag)
$log  = Join-Path $root ("logs\{0}.log" -f $Tag)
$csv  = Join-Path $root ("logs\{0}.sampler.csv" -f $Tag)
New-Item -ItemType Directory -Force -Path $odir | Out-Null
Set-Content -Path $log -Value (Ts "block $Tag start (ctx $Ctx, max-new $MaxNew)") -Encoding utf8
function Say($m) {
    $l = Ts $m
    Write-Host $l
    Add-Content -Path $log -Value $l -Encoding utf8
    return $l
}

function Get-Extra([string]$v) {
    if ($v -eq 'nodraft')  { return @('--no-draft','--lookup','0') }
    if ($v -eq 'lookup0')  { return @('--lookup','0') }
    if ($v -eq 'nolookup') { return @('--no-draft') }          # drafting off, n-gram lookup ON (default 3)
    if ($v -eq 'ngram')    { return @() }                       # engine as shipped: MTP + n-gram lookup
    if ($v -eq 'default')  { return @() }
    if ($v -eq 'draftext') { return @('--lookup','0','--draft-model','F:\models_llm\qwen4\Qwen4-35B-A3B\mtp-Qwen4-35B-A3B-Q8_0.gguf') }
    if ($v -match '^mtp(\d+)$') { return @('--mtp-window',$Matches[1],'--lookup','0') }
    throw "unknown variant $v"
}

# ---- CPU gate + lock ---------------------------------------------------------------------
$gate = Wait-CpuGate -MaxPct 20 -MinConsecutive 4 -WaitMinutes 20
[void](Say ("cpu gate: ok={0} last={1}% hist={2}" -f $gate.ok, $gate.pct, ($gate.hist -join '/')))
if (-not $gate.ok) { [void](Say 'ABORT: cpu gate never quiet'); exit 9 }
$lockRes = Acquire-Lock -LeaseMinutes $LeaseMinutes -WaitMinutes $WaitMinutes -Owner 'mtp-sweep2'
if (-not $lockRes.ok) { [void](Say 'ABORT: no lock'); exit 9 }
$mine = $lockRes.line
[void](Say ("LOCK ACQUIRED: '{0}' {1}" -f $mine, $lockRes.note))

$blockStart = Get-Date
$results = @()
$sampler = $null
try {
    $os0 = Get-CimInstance Win32_OperatingSystem
    [void](Say ("before: freeRAM {0:N1} GiB / {1:N1} GiB, NPROC {2}" -f ($os0.FreePhysicalMemory/1MB), ($os0.TotalVisibleMemorySize/1MB), $NPROC))
    $staleProcs = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match '^(strata-poly|qwen38|colibri|coli|llama-server)$' })
    if ($staleProcs.Count) {
        [void](Say ("STALE ENGINE PROCESSES: {0} -- killing" -f (($staleProcs | ForEach-Object { "$($_.ProcessName):$($_.Id)" }) -join ',')))
        $staleProcs | ForEach-Object { try { Stop-Process -Id $_.Id -Force -ErrorAction Stop } catch {} }
        Start-Sleep -Seconds 3
    }
    $sampler = Start-Sampler -Csv $csv -SampleSeconds 3 -ProcNamePattern 'strata-poly'
    Start-Sleep -Seconds 1

    $exe    = 'D:\Ai_Progs\polystrata\strata-poly.exe'
    $exeDir = 'D:\Ai_Progs\polystrata'
    $SHARD1 = 'F:\models_llm\qwen4\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
    $SHARD2 = 'F:\models_llm\qwen4\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf'
    $idsArg  = '@' + (Join-Path $root 'prompt_ids.txt')
    $profSrc = 'D:\Ai_Progs\polystrata\profiles\qwen4exp-40x256.prof'

    $plan = @()
    if ($Warmup -ne '') { $plan += [pscustomobject]@{ v = $Warmup; warm = $true } }
    $vlist = @($Variants -split ',' | Where-Object { $_.Trim() -ne '' } | ForEach-Object { $_.Trim() })
    for ($rep = 1; $rep -le $MaxReps; $rep++) {
        foreach ($v in $vlist) { $plan += [pscustomobject]@{ v = $v; warm = $false; rep = $rep } }
    }
    $accepted = @{}; $attempts = @{}
    foreach ($v in $vlist) { $accepted[$v] = 0; $attempts[$v] = 0 }

    foreach ($step in $plan) {
        $v = $step.v
        if (((Get-Date) - $blockStart).TotalMinutes -gt $BlockLimitMinutes) {
            [void](Say 'BLOCK TIME LIMIT -- stopping before the lease expires'); break
        }
        if (-not $step.warm) {
            if ($accepted[$v] -ge $TargetClean) { continue }
            # quiet gate: only start a run in a window where nothing else is burning CPU
            $q = 0; $qw = 0
            while ($qw -lt 40 -and $q -lt 2) {
                $b = Cpu-Busy 2
                if ($b.pct -lt 15) { $q++ } else { $q = 0 }
                $qw++
                Start-Sleep -Seconds 1
            }
            if ($q -lt 2) { [void](Say ("  (no quiet window after {0} probes -- running anyway)" -f $qw)) }
        }
        $attempts[$v] = $attempts[$v] + 1
        $extra = Get-Extra $v
        $name = if ($step.warm) { "$v-warm" } else { "$v.r$($attempts[$v])" }
        $outf = Join-Path $odir ("{0}.{1}.stdout.log" -f $Tag, $name)
        $errf = Join-Path $odir ("{0}.{1}.stderr.log" -f $Tag, $name)
        $profDst = Join-Path $odir ("{0}.{1}.prof" -f $Tag, $name)
        Copy-Item -LiteralPath $profSrc -Destination $profDst -Force   # fresh every run: the engine writes it back
        if (-not (Test-Path $profDst)) { [void](Say ("  !! profile copy FAILED for {0} -- aborting block" -f $name)); break }
        $argv = @('--model', $SHARD1, '--shard', $SHARD2, '--max-context', "$Ctx",
                  '--tokens', $idsArg, '--max-new', "$MaxNew",
                  '--expert-profile', $profDst) + $extra
        if ($EosIds -ne 0) { $argv += @('--eos-ids', "$EosIds") }
        [void](Say ("RUN {0} ctx {1} max-new {2}{3}  lock='{4}'" -f $name, $Ctx, $MaxNew, $(if($step.warm){'  [WARM-UP, not a row]'}else{''}), (Lock-State)))
        [void](Say ("  CMD: `"{0}`" {1}" -f $exe, ($argv -join ' ')))
        $t0 = Get-Date
        $t0s = $t0.ToString('HH:mm:ss')
        if ($FreezeExperts) { $env:STRATA_FREEZE_EXPERTS = '1' } else { Remove-Item Env:\STRATA_FREEZE_EXPERTS -ErrorAction SilentlyContinue }
        [void](Say ("  env: STRATA_FREEZE_EXPERTS=[{0}]" -f $(if ($FreezeExperts) { '1' } else { '' })))
        $p = Start-Process -FilePath $exe -ArgumentList $argv -WorkingDirectory $exeDir -PassThru `
             -RedirectStandardOutput $outf -RedirectStandardError $errf -WindowStyle Hidden
        $lastCpu = -1.0; $lastChange = Get-Date; $stallFlag = $false
        while (-not $p.HasExited) {
            Start-Sleep -Seconds 3
            try { $p.Refresh() } catch { break }
            $cpu = 0.0; try { $cpu = $p.TotalProcessorTime.TotalSeconds } catch {}
            if ([math]::Abs($cpu - $lastCpu) -gt 0.5) { $lastCpu = $cpu; $lastChange = Get-Date }
            if (((Get-Date) - $lastChange).TotalSeconds -gt 200) { [void](Say ("  !! STALL >200 s in {0}" -f $name)); $stallFlag = $true; break }
        }
        if ($stallFlag) { try { Stop-Process -Id $p.Id -Force } catch {} }
        $rc = 'n/a'; try { if ($p.HasExited) { $rc = $p.ExitCode } } catch {}
        $wall = ((Get-Date) - $t0).TotalSeconds
        $lines = @()
        foreach ($f in @($errf, $outf)) { if (Test-Path $f) { $lines += @(Get-Content $f -ErrorAction SilentlyContinue) } }
        $report = $null; $mtpline = $null
        foreach ($l in $lines) {
            if ($l -match '^prompt \d+ tokens') { $report = $l.Trim() }
            if ($l -match 'MTP window') { $mtpline = $l.Trim() }
        }
        foreach ($l in $lines) { if ($l.Trim().Length -gt 0) { Add-Content -Path $log -Value (Ts ("  | " + $l)) -Encoding utf8 } }
        [void](Say ("  RUN END rc={0} wall={1:N1}s report={2}" -f $rc, $wall, $(if($report){'yes'}else{'NO REPORT LINE'})))

        $pp=$null; $tg=$null; $gen=$null; $pn=$null; $mode=$null; $acc=$null; $att=$null; $vr=$null; $cpuMs=$null; $rtr=$null; $swp=$null; $load=$null; $experts=$null
        foreach ($l in $lines) {
            if ($l -match 'loaded in ([\d\.]+) s') { $load = [double]$Matches[1] }
            if ($l -match '(\d+) of (\d+) routed experts in VRAM') { $experts = ($Matches[1] + '/' + $Matches[2]) }
            if ($l -match 'prompt (\d+) tokens ([\d\.]+) tok/s, generated (\d+) tokens ([\d\.]+) tok/s \(([^\)]*)\)') {
                $pn=[int]$Matches[1]; $pp=[double]$Matches[2]; $gen=[int]$Matches[3]; $tg=[double]$Matches[4]; $mode=$Matches[5]
            }
            if ($l -match 'experts from VRAM ([\d\.]+)%') { $vr=[double]$Matches[1] }
            if ($l -match 'CPU experts ([\d\.]+) ms/token') { $cpuMs=[double]$Matches[1] }
            if ($l -match 'router wait ([\d\.]+) ms/token') { $rtr=[double]$Matches[1] }
            if ($l -match '(\d+) experts swapped into VRAM') { $swp=[int]$Matches[1] }
            if ($l -match '(\d+) of (\d+) guessed tokens right') { $acc=[int]$Matches[1]; $att=[int]$Matches[2] }
        }
        # token ids for the identity check
        $idsf = Join-Path $odir ("{0}.{1}.ids" -f $Tag, $name)
        $idList = @()
        if (Test-Path $outf) {
            $raw = (Get-Content $outf -Raw -ErrorAction SilentlyContinue)
            if ($null -ne $raw) {
                Set-Content -Path $idsf -Value $raw -Encoding ascii -NoNewline
                $idList = @($raw.Trim() -split ',' | Where-Object { $_.Trim() -ne '' } | ForEach-Object { [int]$_.Trim() })
            }
        }
        $ar = Sampler-Summary -Csv $csv -t0 $t0s -t1 $((Get-Date).ToString('HH:mm:ss'))
        $lockNow = Lock-State
        $contam = ''
        if ($lockNow -ne $mine) { $contam = "LOCK CHANGED/lost during run: '$lockNow'"; [void](Say ("  !! {0}" -f $contam)) }
        if ($ar -and $null -ne $ar.bg_max -and $ar.bg_max -gt $BgMaxPct) { $contam += (" BG-CPU {0}%" -f $ar.bg_max); [void](Say ("  !! bg CPU peak {0}% in this run's window" -f $ar.bg_max)) }
        if ($null -ne $pp -and $pp -lt $PpMin) { $contam += (" pp {0}<{1} (cold/contended)" -f $pp, $PpMin); [void](Say ("  !! pp {0} tok/s below {1} -- cold page cache or contention" -f $pp, $PpMin)) }
        if ($null -ne $cpuMs -and $cpuMs -gt $CpuMsMax) { $contam += (" CPU-expert {0}ms>{1} (thin VRAM regime)" -f $cpuMs, $CpuMsMax); [void](Say ("  !! CPU experts {0} ms/token above {1} -- expert split degraded by VRAM pressure" -f $cpuMs, $CpuMsMax)) }
        if ($null -eq $report) { $contam += ' NO REPORT LINE' }
        $clean = ($contam -eq '')
        if ($clean -and -not $step.warm) { $accepted[$v] = $accepted[$v] + 1 }
        [void](Say ("  VERDICT {0}: {1}" -f $(if($step.warm){'warm-up'}elseif($clean){'CLEAN'}else{'REJECTED'}), $(if($clean){'accepted as a row'}else{$contam})))
        $results += [pscustomobject]@{
            tag=$Tag; variant=$v; warm=[bool]$step.warm; rep=$step.rep; clean=$clean; ctx=$Ctx; max_new=$MaxNew; rc=$rc; wall_s=[math]::Round($wall,1)
            freeze=[bool]$FreezeExperts
            load_s=$load; prompt_n=$pn; pp=$pp; gen=$gen; tg=$tg; mode=$mode
            accepted=$acc; attempted=$att; accept_pct=$(if($att -and $att -gt 0){[math]::Round(100.0*$acc/$att,1)}else{$null})
            experts_vram=$experts; vram_expert_pct=$vr; cpu_ms=$cpuMs; router_ms=$rtr; swapped=$swp
            ded_peak=$(if($ar){$ar.ded_peak}else{$null}); shr_peak=$(if($ar){$ar.shr_peak}else{$null})
            bg_max=$(if($ar){$ar.bg_max}else{$null}); bg_mean=$(if($ar){$ar.bg_mean}else{$null}); nsamp=$(if($ar){$ar.n}else{0})
            contam=$contam
            mtp_line=$mtpline; report_line=$report; ids=($idList -join ','); n_ids=$idList.Count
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
    if ($sum) {
        [void](Say ("OBSERVED (block): VRAM dedicated peak {0} MiB, WDDM shared peak {1} MiB, bg CPU max {2:N1}% mean {3:N1}% ({4} samples)" -f `
            $sum.ded_peak, $sum.shr_peak, $sum.bg_max, $sum.bg_mean, $sum.n))
    }
    $results | ConvertTo-Json -Depth 5 | Set-Content (Join-Path $root ("logs\{0}.result.json" -f $Tag)) -Encoding utf8
    if (Lock-Release $mine) { [void](Say 'LOCK RELEASED') }
    else { [void](Say ("LOCK NOT RELEASED (content: {0})" -f (Lock-State))) }
}
foreach ($r in $results) {
    Write-Host ("{0} {1}@{2} n={3} {4}: rc={5} wall={6}s pp={7} tg={8} acc={9}/{10} vram%={11} cpu_ms={12} rtr_ms={13} bgmax={14} mtp='{15}' {16}" -f `
        $r.tag,$r.variant,$r.ctx,$r.max_new,$(if($r.warm){'WARM'}elseif($r.clean){'CLEAN'}else{'REJ'}),$r.rc,$r.wall_s,$r.pp,$r.tg,$r.accepted,$r.attempted,$r.vram_expert_pct,$r.cpu_ms,$r.router_ms,$r.bg_max,$r.mtp_line,$r.contam)
}
