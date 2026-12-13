# run-mtp128k.ps1 -- does PolyStrata's speculative drafting still pay at 128k, and at which depth?
# Owner: qwen4-mtp-128k (2026-12-13).  Protocol: LOCK-RULES.md as amended for long blocks:
#   * one run per block, because a single 110k-token prefill measures ~781 s and cannot fit 12 min;
#   * the lock line is "<owner> long <HH:mm:ss> 30" (Acquire-Lock -LongLine), TTL 30 min;
#   * never extended in place, released the moment the block ends;
#   * exit codes are mandatory: $p.WaitForExit(); $p.ExitCode.
#
# Exit-code note (why §13 had none): under Windows PowerShell 5.1, Start-Process -PassThru with
# -RedirectStandard* returns a Process whose ExitCode is $null unless the native handle is touched
# while the process is alive.  Tested: `cmd /c exit 7` -> $null without the handle touch, 7 with it.
# So this harness reads $p.Handle immediately after start and waits with WaitForExit().
#
# Every run is one one-shot process with a fresh copy of the expert profile (the engine writes it
# back on exit) and the 110k-token id file built by makelongctx.py.
param(
    [Parameter(Mandatory=$true)][string]$Tag,
    [Parameter(Mandatory=$true)][string]$Run,
    [int]$LeaseMinutes = 30,
    [int]$WaitMinutes = 45,
    [double]$WallCapMinutes = 26,
    [int]$StallSeconds = 600,
    [switch]$Normal,
    [string]$Prompt110k = 'D:\Ai_Progs\Zluda\bench\qwen4_engines\prompt_110k_ids.txt'
)
$ErrorActionPreference = 'Continue'
. (Join-Path $PSScriptRoot 'lib.ps1')
$root   = 'D:\Ai_Progs\Zluda\bench\qwen4_engines'
$odir   = Join-Path $root ("logs\{0}" -f $Tag)
$log    = Join-Path $root ("logs\{0}.log" -f $Tag)
$csv    = Join-Path $root ("logs\{0}.sampler.csv" -f $Tag)
$owner  = 'qwen4-mtp-128k'
New-Item -ItemType Directory -Force -Path $odir | Out-Null
Set-Content -Path $log -Value (Ts "block $Tag start (run $Run)") -Encoding utf8
function Say($m) { $l = Ts $m; Write-Host $l; Add-Content -Path $log -Value $l -Encoding utf8; return $l }

$SHARD1 = 'F:\models_llm\qwen4\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$SHARD2 = 'F:\models_llm\qwen4\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf'
$exe    = 'D:\Ai_Progs\polystrata\strata-poly.exe'
$exeDir = 'D:\Ai_Progs\polystrata'
$profSrc = 'D:\Ai_Progs\polystrata\profiles\qwen4exp-40x256.prof'

$B128 = @('--basinkv')
$TABLE = @{
    # ---- smoke: 4k, cheap, exists only to prove the exit-code plumbing and the parse -----------
    'k4smoke'  = @{ ctx = 4096;   tok = '@517';  new = 32;  extra = @('--no-draft','--lookup','0') }

    # ---- 128k, filled to 110k tokens, --basinkv throughout -------------------------------------
    'b128'     = @{ ctx = 131072; tok = '@110k'; new = 128; extra = @('--basinkv','--no-draft','--lookup','0') }
    'm2a'      = @{ ctx = 131072; tok = '@110k'; new = 128; extra = @('--basinkv','--mtp-window','2','--lookup','0') }
    'm2b'      = @{ ctx = 131072; tok = '@110k'; new = 128; extra = @('--basinkv','--mtp-window','2','--lookup','0') }
    'm3a'      = @{ ctx = 131072; tok = '@110k'; new = 128; extra = @('--basinkv','--mtp-window','3','--lookup','0') }
    'm3b'      = @{ ctx = 131072; tok = '@110k'; new = 128; extra = @('--basinkv','--mtp-window','3','--lookup','0') }
    'm4a'      = @{ ctx = 131072; tok = '@110k'; new = 128; extra = @('--basinkv','--mtp-window','4','--lookup','0') }
    'm4b'      = @{ ctx = 131072; tok = '@110k'; new = 128; extra = @('--basinkv','--mtp-window','4','--lookup','0') }

    # ---- generation length at 128k -------------------------------------------------------------
    'b256'     = @{ ctx = 131072; tok = '@110k'; new = 256; extra = @('--basinkv','--no-draft','--lookup','0') }
    'm2_256'   = @{ ctx = 131072; tok = '@110k'; new = 256; extra = @('--basinkv','--mtp-window','2','--lookup','0') }

    # ---- output identity at 128k, frozen expert split ------------------------------------------
    'fz_b128'  = @{ ctx = 131072; tok = '@110k'; new = 128; extra = @('--basinkv','--no-draft','--lookup','0'); env = @{ STRATA_FREEZE_EXPERTS = '1' } }
    'fz_m2'    = @{ ctx = 131072; tok = '@110k'; new = 128; extra = @('--basinkv','--mtp-window','2','--lookup','0'); env = @{ STRATA_FREEZE_EXPERTS = '1' } }
    'fz_m3'    = @{ ctx = 131072; tok = '@110k'; new = 128; extra = @('--basinkv','--mtp-window','3','--lookup','0'); env = @{ STRATA_FREEZE_EXPERTS = '1' } }

    # ---- same-state control at 32k: two runs fit one normal block, so this pair is measured in
    #      one window and separates "today's card is slow" from "128k decode is noisy" -----------
    'b32'      = @{ ctx = 131072; tok = '@32k';  new = 128; extra = @('--basinkv','--no-draft','--lookup','0') }
    'm32'      = @{ ctx = 131072; tok = '@32k';  new = 128; extra = @('--basinkv','--mtp-window','2','--lookup','0') }
}

function Resolve-Tok([string]$t) {
    if ($t -eq '@110k') { return '@' + $Prompt110k }
    if ($t -eq '@32k')  { return '@' + (Join-Path $root 'prompt_32k_ids.txt') }
    if ($t -eq '@517')  { return '@' + (Join-Path $root 'prompt_ids.txt') }
    if ($t.StartsWith('@')) { return $t }
    return ($t -replace '^INLINE:', '')
}

if (-not $TABLE.ContainsKey($Run)) { Write-Host "unknown run $Run"; exit 8 }
$V = $TABLE[$Run]
if (-not (Test-Path $profSrc)) { Write-Host "missing profile $profSrc"; exit 8 }
if ($V.tok -eq '@110k' -and -not (Test-Path $Prompt110k)) { Write-Host "missing prompt $Prompt110k"; exit 8 }

# ---- CPU gate + long lock -----------------------------------------------------------------
$gate = Wait-CpuGate -MaxPct 20 -MinConsecutive 4 -WaitMinutes 15
[void](Say ("cpu gate: ok={0} last={1}% hist={2}" -f $gate.ok, $gate.pct, ($gate.hist -join '/')))
if (-not $gate.ok) { [void](Say 'ABORT: cpu gate never quiet'); exit 9 }

$stale = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match '^(strata-poly|qwen38|colibri|coli|llama-server)$' })
if ($stale.Count) { [void](Say ("STALE ENGINE PROCESSES: {0} -- killing" -f (($stale | ForEach-Object { "$($_.ProcessName):$($_.Id)" }) -join ','))); $stale | ForEach-Object { try { Stop-Process -Id $_.Id -Force } catch {} }; Start-Sleep -Seconds 3 }
$lockRes = Acquire-Lock -LeaseMinutes $LeaseMinutes -WaitMinutes $WaitMinutes -Owner $owner -LongLine:(-not $Normal)
if (-not $lockRes.ok) { [void](Say 'ABORT: no lock'); exit 9 }
$mine = $lockRes.line
[void](Say ("LOCK ACQUIRED: '{0}' {1}" -f $mine, $lockRes.note))

$blockStart = Get-Date
$result = $null
$sampler = $null
try {
    $os0 = Get-CimInstance Win32_OperatingSystem
    [void](Say ("before: freeRAM {0:N1} GiB / {1:N1} GiB, NPROC {2}" -f ($os0.FreePhysicalMemory/1MB), ($os0.TotalVisibleMemorySize/1MB), $NPROC))
    $sampler = Start-Sampler -Csv $csv -SampleSeconds 3 -ProcNamePattern 'strata-poly'
    Start-Sleep -Seconds 1

    $outf = Join-Path $odir ("{0}.{1}.stdout.log" -f $Tag, $Run)
    $errf = Join-Path $odir ("{0}.{1}.stderr.log" -f $Tag, $Run)
    $profDst = Join-Path $odir ("{0}.{1}.prof" -f $Tag, $Run)
    Copy-Item -LiteralPath $profSrc -Destination $profDst -Force
    if (-not (Test-Path $profDst)) { throw "profile copy failed" }
    $argv = @('--model', $SHARD1, '--shard', $SHARD2, '--max-context', "$($V.ctx)",
              '--tokens', (Resolve-Tok $V.tok), '--max-new', "$($V.new)",
              '--expert-profile', $profDst)
    $argv += $V.extra
    [void](Say ("RUN {0} ctx {1} max-new {2}  lock='{3}'" -f $Run, $V.ctx, $V.new, (Lock-State)))
    [void](Say ("  CMD: `"{0}`" {1}" -f $exe, ($argv -join ' ')))

    Remove-Item Env:\STRATA_FREEZE_EXPERTS -ErrorAction SilentlyContinue
    Remove-Item Env:\STRATA_KV_PREFETCH -ErrorAction SilentlyContinue
    $envNote = @()
    if ($V.ContainsKey('env')) { foreach ($k in $V.env.Keys) { Set-Item -Path ("Env:\" + $k) -Value $V.env[$k]; $envNote += ("{0}={1}" -f $k, $V.env[$k]) } }
    [void](Say ("  env: {0}" -f $(if ($envNote.Count) { $envNote -join ' ' } else { '(none)' })))

    $t0 = Get-Date; $t0s = $t0.ToString('HH:mm:ss')
    $p = Start-Process -FilePath $exe -ArgumentList $argv -WorkingDirectory $exeDir -PassThru `
         -RedirectStandardOutput $outf -RedirectStandardError $errf -WindowStyle Hidden
    $nativeHandle = $null
    try { $nativeHandle = $p.Handle } catch { [void](Say ("  !! could not read process handle: {0}" -f $_.Exception.Message)) }
    $lastCpu = -1.0; $lastChange = Get-Date; $stallFlag = $false; $capFlag = $false
    while (-not $p.HasExited) {
        Start-Sleep -Seconds 5
        try { $p.Refresh() } catch { break }
        $cpu = 0.0; try { $cpu = $p.TotalProcessorTime.TotalSeconds } catch {}
        if ([math]::Abs($cpu - $lastCpu) -gt 0.5) { $lastCpu = $cpu; $lastChange = Get-Date }
        if (((Get-Date) - $lastChange).TotalSeconds -gt $StallSeconds) { [void](Say ("  !! STALL >{0} s in {1}" -f $StallSeconds, $Run)); $stallFlag = $true; break }
        if (((Get-Date) - $t0).TotalMinutes -gt $WallCapMinutes) { [void](Say ("  !! WALL CAP {0} min exceeded in {1}" -f $WallCapMinutes, $Run)); $capFlag = $true; break }
    }
    $killed = $stallFlag -or $capFlag
    if ($killed) { try { Stop-Process -Id $p.Id -Force } catch {} }
    # ---- exit code, the mandatory part ------------------------------------------------------
    $rc = $null
    try { $p.WaitForExit(); $rc = $p.ExitCode } catch { [void](Say ("  !! ExitCode read failed: {0}" -f $_.Exception.Message)) }
    if ($null -eq $rc) { try { $p.Refresh(); $rc = $p.ExitCode } catch {} }
    $rcTxt = if ($null -eq $rc) { 'NULL' } else { "$rc" }
    $wall = ((Get-Date) - $t0).TotalSeconds
    [void](Say ("  EXIT code={0} (killed={1}) wall={2:N1}s" -f $rcTxt, $killed, $wall))

    $lines = @()
    foreach ($f in @($errf, $outf)) { if (Test-Path $f) { $lines += @(Get-Content $f -ErrorAction SilentlyContinue) } }
    $report = $null
    foreach ($l in $lines) { if ($l -match '^prompt \d+ tokens') { $report = $l.Trim() } }
    foreach ($l in $lines) { if ($l.Trim().Length -gt 0) { Add-Content -Path $log -Value (Ts ("  | " + $l)) -Encoding utf8 } }
    [void](Say ("  report line: {0}" -f $(if ($report) { $report } else { 'MISSING' })))

    $pp=$null; $tg=$null; $gen=$null; $pn=$null; $load=$null; $experts=$null; $acc=$null; $att=$null
    $guessedRatio=$null; $swap=$null; $cpuExp=$null; $routerWait=$null; $kvline=''; $mtpline=''
    foreach ($l in $lines) {
        if ($l -match 'loaded in ([\d\.]+) s') { $load = [double]$Matches[1] }
        if ($l -match '(\d+) of (\d+) routed experts in VRAM') { $experts = ($Matches[1] + '/' + $Matches[2]) }
        if ($l -match 'prompt (\d+) tokens ([\d\.]+) tok/s, generated (\d+) tokens ([\d\.]+) tok/s \(([^\)]*)\)') {
            $pn=[int]$Matches[1]; $pp=[double]$Matches[2]; $gen=[int]$Matches[3]; $tg=[double]$Matches[4]; $mode=$Matches[5] }
        if ($l -match '(\d+) of (\d+) guessed tokens right') { $acc=[int]$Matches[1]; $att=[int]$Matches[2] }
        if ($l -match 'experts from VRAM ([\d\.]+)%') { $experts = $experts + '/' + $Matches[1] + '%' }
        if ($l -match 'CPU experts ([\d\.]+) ms/token') { $cpuExp = [double]$Matches[1] }
        if ($l -match 'router wait ([\d\.]+) ms/token') { $routerWait = [double]$Matches[1] }
        if ($l -match '(\d+) experts swapped into VRAM') { $swap = [int]$Matches[1] }
        if ($l -match 'GPU [\d\.]+ MiB \(hot') { $kvline = $l.Trim() }
        if ($l -match 'MTP window (\d+)') { $mtpline = $l.Trim() }
    }
    $idsf = Join-Path $odir ("{0}.{1}.ids" -f $Tag, $Run)
    $idList = @()
    if (Test-Path $outf) {
        $raw = (Get-Content $outf -Raw -ErrorAction SilentlyContinue)
        if ($null -ne $raw) {
            Set-Content -Path $idsf -Value $raw -Encoding ascii -NoNewline
            $idList = @($raw.Trim() -split ',' | Where-Object { $_.Trim() -ne '' } | ForEach-Object { [int]$_.Trim() })
        }
    }
    $ar = Sampler-Summary -Csv $csv -t0 $t0s -t1 $((Get-Date).ToString('HH:mm:ss'))
    $lockNow = Lock-State; $contam = ''
    if ($lockNow -ne $mine) { $contam = "LOCK CHANGED/lost: '$lockNow'"; [void](Say ("  !! {0}" -f $contam)) }
    $result = [pscustomobject]@{
        tag=$Tag; run=$Run; ctx=$V.ctx; max_new=$V.new; extra=($V.extra -join ' ')
        env=$(if ($envNote.Count) { $envNote -join ' ' } else { '' })
        rc=$rc; killed=$killed; wall_s=[math]::Round($wall,1); load_s=$load
        prompt_n=$pn; pp=$pp; gen=$gen; tg=$tg; mode=$mode; accepted=$acc; attempted=$att
        experts_vram=$experts; swapped=$swap; cpu_experts_ms=$cpuExp; router_wait_ms=$routerWait
        ded_peak=$(if($ar){$ar.ded_peak}else{$null}); shr_peak=$(if($ar){$ar.shr_peak}else{$null})
        bg_max=$(if($ar){$ar.bg_max}else{$null}); bg_mean=$(if($ar){$ar.bg_mean}else{$null}); nsamp=$(if($ar){$ar.n}else{0})
        report_line=$report; n_ids=$idList.Count; ids=($idList -join ','); contam=$contam
        mtp_line=$(if ($mtpline) { $mtpline } else { '' }); kv_line=$(if ($kvline) { $kvline } else { '' })
        lock_line=$mine; block_minutes=[math]::Round(((Get-Date) - $blockStart).TotalMinutes,1)
    }
} catch {
    [void](Say ("EXCEPTION: {0}" -f $_.ToString()))
} finally {
    $left = @(Get-Process -Name 'strata-poly' -ErrorAction SilentlyContinue)
    if ($left.Count) { [void](Say ("WARNING: {0} strata-poly still running -- killing" -f $left.Count)); $left | ForEach-Object { try { Stop-Process -Id $_.Id -Force } catch {} } }
    Start-Sleep -Seconds 3
    if ($sampler) { Stop-Job $sampler -ErrorAction SilentlyContinue; Remove-Job $sampler -Force -ErrorAction SilentlyContinue }
    $sum = Sampler-Summary -Csv $csv -t0 '00:00:00' -t1 '99:99:99'
    if ($sum) { [void](Say ("OBSERVED (block): VRAM dedicated peak {0} MiB, WDDM shared peak {1} MiB, bg CPU max {2:N1}% mean {3:N1}% ({4} samples)" -f $sum.ded_peak, $sum.shr_peak, $sum.bg_max, $sum.bg_mean, $sum.n)) }
    $result | ConvertTo-Json -Depth 5 | Set-Content (Join-Path $root ("logs\{0}.result.json" -f $Tag)) -Encoding utf8
    $blockMins = [math]::Round(((Get-Date) - $blockStart).TotalMinutes, 1)
    [void](Say ("BLOCK total {0} min (lease {1} min)" -f $blockMins, $LeaseMinutes))
    if (Lock-Release $mine) { [void](Say 'LOCK RELEASED') } else { [void](Say ("LOCK NOT RELEASED (content: {0})" -f (Lock-State))) }
}
if ($result) { Write-Host ($result | ConvertTo-Json -Depth 5 -Compress) }
