# run-poly15.ps1 -- PolyStrata v0.2.20-poly.15 official RDNA1 HIP build experiments.
# One run per block. Normal 12-minute or long 30-minute lease, atomic lock, release on exit,
# fresh copy of the profile every run, exit code captured with the Handle touch.
param(
    [Parameter(Mandatory=$true)][string]$Tag,
    [Parameter(Mandatory=$true)][string]$Run,
    [int]$LeaseMinutes = 12,
    [int]$WaitMinutes = 45,
    [double]$WallCapMinutes = 40,
    [int]$StallSeconds = 600,
    [string]$TensileLibPath = 'F:\rocm\tensile-tuned',
    [ValidateSet('new','old')][string]$Build = 'new',
    [switch]$Normal
)
$ErrorActionPreference = 'Continue'
. (Join-Path $PSScriptRoot 'lib.ps1')
$root   = 'D:\Ai_Progs\Zluda\bench\qwen4_engines'
$odir   = Join-Path $root ("logs\{0}" -f $Tag)
$log    = Join-Path $root ("logs\{0}.log" -f $Tag)
$csv    = Join-Path $root ("logs\{0}.sampler.csv" -f $Tag)
$owner  = 'strata-recipe'
New-Item -ItemType Directory -Force -Path $odir | Out-Null
Set-Content -Path $log -Value (Ts "block $Tag start (run $Run)") -Encoding utf8
function Say($m) { $l = Ts $m; Write-Host $l; Add-Content -Path $log -Value $l -Encoding utf8; return $l }

$SHARD1 = 'F:\models_llm\qwen4\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$SHARD2 = 'F:\models_llm\qwen4\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf'
$exe    = 'D:\Ai_Progs\polystrata-official\strata-poly.exe'
$exeDir = 'D:\Ai_Progs\polystrata-official'
$profSrc = 'D:\Ai_Progs\polystrata-official\profiles\qwen4exp-40x256.prof'
if ($Build -eq 'old') {
    $exe    = 'D:\Ai_Progs\polystrata\strata-poly.exe'
    $exeDir = 'D:\Ai_Progs\polystrata'
    $profSrc = 'D:\Ai_Progs\polystrata\profiles\qwen4exp-40x256.prof'
}

# Vendor recipe for RX 5700 XT (docs/models/qwen4.md), q8_0 KV. --vram-pool only if VMM works.
$recipe = @('--kv','q8_0','--threads','8','--vram-reserve-mib','384','--vram-pool','--ram-experts-mib','-1','--stage-next','1')
# BasinKV owns the KV format; poly.15 refuses --kv together with --basinkv.
$recipeNoKv = @('--threads','8','--vram-reserve-mib','384','--vram-pool','--ram-experts-mib','-1','--stage-next','1')
$basin  = @('--basinkv','--no-draft','--lookup','0')
$dense  = @('--no-draft','--lookup','0')

$TABLE = @{
    # ---- smoke: 4k, 128 new tokens ------------------------------------------------------------
    'smoke'      = @{ ctx = 4096;   tok = '@517';  new = 128; extra = @('--basinkv','--no-draft','--lookup','0') }
    'smoke_dense'= @{ ctx = 4096;   tok = '@517';  new = 128; extra = @('--no-draft','--lookup','0') }
    'smoke_recipe'=@{ ctx = 4096;   tok = '@517';  new = 128; extra = (@('--basinkv','--no-draft','--lookup','0') + $recipe) }
    'vmmprobe'   = @{ ctx = 4096;   tok = '@517';  new = 1;   extra = (@('--basinkv','--no-draft','--lookup','0','--vram-pool') + $recipeNoKv) }
    'vmmprobe_k' = @{ ctx = 4096;   tok = '@517';  new = 1;   extra = (@('--no-draft','--lookup','0','--kv-block-cache','--vram-pool') + $recipe) }

    # ---- 128k, filled to 110k tokens, vendor recipe flags --------------------------------------
    # baseline: BasinKV, no draft
    'b128'       = @{ ctx = 131072; tok = '@110k'; new = 128; extra = ($basin + $recipeNoKv) }
    # #672 A/B: the plain old command, no recipe flags, same on both builds
    'b128plain'  = @{ ctx = 131072; tok = '@110k'; new = 128; extra = @('--basinkv','--no-draft','--lookup','0') }
    # default dense q8_0 KV (drop --basinkv)
    'd128'       = @{ ctx = 131072; tok = '@110k'; new = 128; extra = ($dense + $recipe) }
    'd128q0'     = @{ ctx = 131072; tok = '@110k'; new = 128; extra = ($dense + $recipe); env = @{ STRATA_QSA_TILED = '0' } }
    # exact-KV block cache in RAM, q8_0, cut after prompt
    'k128'       = @{ ctx = 131072; tok = '@110k'; new = 128; extra = (@('--no-draft','--lookup','0','--kv-block-cache','--kv-block-stage-above','1024') + $recipe) }
    # block cache with MTP-2 (step 4 if it wins)
    'km128'      = @{ ctx = 131072; tok = '@110k'; new = 128; extra = (@('--kv-block-cache','--kv-block-stage-above','1024','--mtp-window','2','--lookup','0') + $recipe) }
    # block cache with the tiled QSA kernels disabled (poly.15 default is on)
    'k128q0'     = @{ ctx = 131072; tok = '@110k'; new = 128; extra = (@('--no-draft','--lookup','0','--kv-block-cache','--kv-block-stage-above','1024') + $recipe); env = @{ STRATA_QSA_TILED = '0' } }
    # BasinKV with the tiled QSA kernels disabled
    'b128q0'     = @{ ctx = 131072; tok = '@110k'; new = 128; extra = ($basin + $recipeNoKv); env = @{ STRATA_QSA_TILED = '0' } }
    # explicit PLE direct off, if the new build still auto-enables it
    'b128mm'     = @{ ctx = 131072; tok = '@110k'; new = 128; extra = ($basin + $recipeNoKv); env = @{ STRATA_POLY_AUTO_PLE_DIRECT = '0' } }
    'd128mm'     = @{ ctx = 131072; tok = '@110k'; new = 128; extra = ($dense + $recipe); env = @{ STRATA_POLY_AUTO_PLE_DIRECT = '0' } }

    # ---- 256k (max-context 262144) load probes, tiny prompt -------------------------------------
    'load256b'   = @{ ctx = 262144; tok = '@517';  new = 1; extra = ($basin + $recipeNoKv) }
    'load256k'   = @{ ctx = 262144; tok = '@517';  new = 1; extra = (@('--no-draft','--lookup','0','--kv-block-cache','--kv-block-stage-above','1024') + $recipe) }

    # ---- 256k full runs if the load probes fit ------------------------------------------------
    'b256'       = @{ ctx = 262144; tok = '@110k'; new = 128; extra = ($basin + $recipeNoKv) }
    'k256'       = @{ ctx = 262144; tok = '@110k'; new = 128; extra = (@('--no-draft','--lookup','0','--kv-block-cache','--kv-block-stage-above','1024') + $recipe) }
    'km256'      = @{ ctx = 262144; tok = '@110k'; new = 128; extra = (@('--kv-block-cache','--kv-block-stage-above','1024','--mtp-window','2','--lookup','0') + $recipe) }

    # ---- 250k full-window run, winning block-cache + MTP-2 recipe (added 2026-12-20) -----------
    'f256'       = @{ ctx = 262144; tok = '@D:\Ai_Progs\Zluda\bench\qwen4_engines\prompt_250k_ids.txt'; new = 128; extra = (@('--kv-block-cache','--kv-block-stage-above','1024','--mtp-window','2','--lookup','0') + $recipe) }

    # ---- P6: freeze-expert identity at 128k (block-cache arms; added 2026-12-20) ---------------
    'fzk128'     = @{ ctx = 131072; tok = '@110k'; new = 128; extra = (@('--no-draft','--lookup','0','--kv-block-cache','--kv-block-stage-above','1024') + $recipe); env = @{ STRATA_FREEZE_EXPERTS = '1' } }
    'fzkm128'    = @{ ctx = 131072; tok = '@110k'; new = 128; extra = (@('--kv-block-cache','--kv-block-stage-above','1024','--mtp-window','2','--lookup','0') + $recipe); env = @{ STRATA_FREEZE_EXPERTS = '1' } }
    'fzkm128r'   = @{ ctx = 131072; tok = '@110k'; new = 128; extra = @('--kv-block-cache','--kv-block-stage-above','1024','--mtp-window','2','--lookup','0','--kv','q8_0','--threads','8','--vram-reserve-mib','496','--vram-pool','--ram-experts-mib','-1','--stage-next','1'); env = @{ STRATA_FREEZE_EXPERTS = '1' } }
    'fzk128np'   = @{ ctx = 131072; tok = '@110k'; new = 128; extra = @('--no-draft','--lookup','0','--kv-block-cache','--kv-block-stage-above','1024','--kv','q8_0'); env = @{ STRATA_FREEZE_EXPERTS = '1' } }
    'fzkm128np'  = @{ ctx = 131072; tok = '@110k'; new = 128; extra = @('--kv-block-cache','--kv-block-stage-above','1024','--mtp-window','2','--lookup','0','--kv','q8_0'); env = @{ STRATA_FREEZE_EXPERTS = '1' } }

}

function Resolve-Tok([string]$t) {
    if ($t -eq '@110k') { return '@' + (Join-Path $root 'prompt_110k_ids.txt') }
    if ($t -eq '@32k')  { return '@' + (Join-Path $root 'prompt_32k_ids.txt') }
    if ($t -eq '@517')  { return '@' + (Join-Path $root 'prompt_ids.txt') }
    if ($t.StartsWith('@')) { return $t }
    return ($t -replace '^INLINE:', '')
}

if (-not $TABLE.ContainsKey($Run)) { Write-Host "unknown run $Run"; exit 8 }
$V = $TABLE[$Run]
if (-not (Test-Path $profSrc)) { Write-Host "missing profile $profSrc"; exit 8 }
if ($V.tok -eq '@110k' -and -not (Test-Path (Join-Path $root 'prompt_110k_ids.txt'))) { Write-Host 'missing prompt'; exit 8 }

# ---- CPU gate + lock ----------------------------------------------------------------------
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

    # clean every inherited STRATA_* variable, then apply this run's env
    Get-ChildItem Env: | Where-Object { $_.Name -like 'STRATA_*' } | ForEach-Object { Remove-Item ("Env:\" + $_.Name) -ErrorAction SilentlyContinue }
    if ($TensileLibPath -ne '') { $env:ROCBLAS_TENSILE_LIBPATH = $TensileLibPath } else { Remove-Item Env:\ROCBLAS_TENSILE_LIBPATH -ErrorAction SilentlyContinue }
    $envNote = @()
    if ($V.ContainsKey('env')) { foreach ($k in $V.env.Keys) { Set-Item -Path ("Env:\" + $k) -Value $V.env[$k]; $envNote += ("{0}={1}" -f $k, $V.env[$k]) } }
    [void](Say ("  env: {0} ROCBLAS_TENSILE_LIBPATH={1}" -f $(if ($envNote.Count) { $envNote -join ' ' } else { '(none)' }), $env:ROCBLAS_TENSILE_LIBPATH))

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
    $guessedRatio=$null; $swap=$null; $cpuExp=$null; $routerWait=$null; $kvline=''; $mtpline=''; $vmm=''; $pleline=''; $qsa=''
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
        if ($l -match 'VMM:') { $vmm = $l.Trim() }
        if ($l -match 'PLE|ple-direct|ple-mmap') { if ($pleline -eq '') { $pleline = $l.Trim() } }
        if ($l -match 'QSA|qsa') { if ($qsa -eq '') { $qsa = $l.Trim() } }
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
        vmm_line=$vmm; ple_line=$pleline; qsa_line=$qsa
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
