# run-poly2.ps1 -- one atomic GPU lock block of PolyStrata one-shot measurements.
# Usage: & run-poly2.ps1 -Tag poly-b2 -Variants 'base@4096,mtp3@4096'
# Variant names: base (--no-draft --lookup 0 = plain greedy), mtp3 (--mtp-window 3 --lookup 0),
#                default (nothing), nolookup (--no-draft only), lookup (engine's shipped default).
# A variant may carry its own context as name@CTX; otherwise -Ctx is used.
# Protocol: .rocmlibs\GPU_PROTOCOL.md + LOCK-RULES.md. Atomic CreateNew lock, 12 min lease.
param(
    [Parameter(Mandatory=$true)][string]$Tag,
    [int]$Ctx = 4096,
    [string]$Variants = 'base,mtp3',
    [int]$MaxNew = 128,
    [int]$LeaseMinutes = 12,
    [int]$WaitMinutes = 20,
    [string[]]$Extra = @()
)
$ErrorActionPreference = 'Continue'
$root = 'D:\Ai_Progs\Zluda\bench\qwen4_engines'
$LOCK = 'D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock'
$OWNER = 'engines-external'
$NPROC = [Environment]::ProcessorCount
function Ts($m) { "[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $m }
$log  = Join-Path $root ("logs\{0}.log" -f $Tag)
$csv  = Join-Path $root ("logs\{0}.sampler.csv" -f $Tag)
$odir = Join-Path $root ("logs\{0}" -f $Tag)
New-Item -ItemType Directory -Force -Path (Join-Path $root 'logs'), $odir | Out-Null
Set-Content -Path $log -Value (Ts "block $Tag start") -Encoding utf8
function Say($m) {
    $l = Ts $m
    Write-Host $l
    Add-Content -Path $log -Value $l -Encoding utf8
    return $l
}

# ---- atomic lock -------------------------------------------------------------------------
$mine = "$OWNER $((Get-Date).ToString('HH:mm:ss')) $LeaseMinutes"
$note = ''
$deadline = (Get-Date).AddMinutes($WaitMinutes)
$got = $false
while ((Get-Date) -lt $deadline) {
    $mine = "$OWNER $((Get-Date).ToString('HH:mm:ss')) $LeaseMinutes"
    $try = $false
    if (-not (Test-Path $LOCK)) { $try = $true }
    else {
        $line = (Get-Content $LOCK -TotalCount 1)
        $p = $line -split '\s+'
        $stale = $true
        if ($p.Count -ge 3) {
            try {
                $t = [datetime]::ParseExact($p[1], 'HH:mm:ss', $null)
                $ttl = 12; [void][int]::TryParse($p[2], [ref]$ttl)
                $age = ((Get-Date) - $t).TotalMinutes
                if ($age -lt -1) { $age += 1440 }
                $stale = ($age -gt $ttl)
            } catch { $stale = $true }
        }
        if ($stale) { $note = "STALE-CLAIMED (was: $line)"; $try = $true }
    }
    if ($try) {
        try {
            $fs = [System.IO.File]::Open($LOCK, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
            $b = [System.Text.Encoding]::ASCII.GetBytes($mine)
            $fs.Write($b, 0, $b.Length); $fs.Flush(); $fs.Close()
            Start-Sleep -Milliseconds 300
            if ((Get-Content $LOCK -TotalCount 1) -eq $mine) { $got = $true } else { Write-Host (Ts "lost lock race") }
        } catch {
            if ($note -ne '') { Remove-Item $LOCK -Force -ErrorAction SilentlyContinue; continue }
        }
    }
    if ($got) { break }
    Write-Host (Ts ("lock busy ({0}) -- wait 15 s" -f (Get-Content $LOCK -TotalCount 1 -ErrorAction SilentlyContinue)))
    Start-Sleep -Seconds 15
}
if (-not $got) { Write-Host 'ABORT: no lock'; exit 9 }

$blockStart = Get-Date
$results = @()
$samplerJob = $null
try {
    [void](Say ("LOCK ACQUIRED: '{0}' {1}" -f $mine, $note))
    $os0 = Get-CimInstance Win32_OperatingSystem
    [void](Say ("before: freeRAM {0:N1} GiB / {1:N1} GiB, NPROC {2}" -f ($os0.FreePhysicalMemory/1MB), ($os0.TotalVisibleMemorySize/1MB), $NPROC))
    $staleProcs = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match '^(strata-poly|qwen38|colibri|coli|llama-server)$' })
    if ($staleProcs.Count) {
        [void](Say ("STALE ENGINE PROCESSES: {0} -- killing" -f (($staleProcs | ForEach-Object { "$($_.ProcessName):$($_.Id)" }) -join ',')))
        $staleProcs | ForEach-Object { try { Stop-Process -Id $_.Id -Force -ErrorAction Stop } catch {} }
        Start-Sleep -Seconds 3
    }

    # ---- sampler (3 s) ----
    $samplerJob = Start-Job -ArgumentList $csv, $NPROC -ScriptBlock {
        param($csv, $nproc)
        "time,dedicated_MiB,shared_MiB,free_RAM_MiB,proc_WS_MiB,other_cpu_pct" | Set-Content -Path $csv
        function Snap { $h=@{}; foreach ($p in Get-Process -ErrorAction SilentlyContinue) { $c=$null; try { $c=$p.CPU } catch {}; if ($null -ne $c) { $h[$p.Id]=[pscustomobject]@{n=$p.ProcessName;c=$c} } }; return $h }
        $prev = Snap
        while ($true) {
            Start-Sleep -Seconds 3
            $cur = Snap; $tot=0.0; $bench=0.0
            foreach ($k in $cur.Keys) { if ($prev.ContainsKey($k)) { $d=$cur[$k].c-$prev[$k].c; if ($d -gt 0) { $tot+=$d; if ($cur[$k].n -match 'strata-poly|qwen38') { $bench+=$d } } } }
            $other = 100*($tot-$bench)/(3*$nproc); if ($other -lt 0) { $other=0 }
            $prev=$cur
            $ded=$null; $shr=$null
            try { $g = Get-Counter -Counter @('\GPU Adapter Memory(*)\Dedicated Usage','\GPU Adapter Memory(*)\Shared Usage') -ErrorAction Stop
                  $ded = ($g.CounterSamples | Where-Object { $_.Path -like '*dedicated*' } | Measure-Object CookedValue -Sum).Sum
                  $shr = ($g.CounterSamples | Where-Object { $_.Path -like '*shared*' } | Measure-Object CookedValue -Sum).Sum } catch {}
            $free = (Get-CimInstance Win32_OperatingSystem -Property FreePhysicalMemory -ErrorAction SilentlyContinue).FreePhysicalMemory
            $ws = ((Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match 'strata-poly|qwen38' }) | Measure-Object WorkingSet64 -Sum).Sum
            $a = @((Get-Date -Format 'HH:mm:ss'),
                   $(if ($null -ne $ded) { [math]::Round($ded/1MB) } else { '' }),
                   $(if ($null -ne $shr) { [math]::Round($shr/1MB) } else { '' }),
                   [math]::Round($free/1KB), [math]::Round($ws/1MB), [math]::Round($other,1))
            ($a -join ',') | Add-Content -Path $csv
        }
    }
    Start-Sleep -Seconds 2

    $exe = 'D:\Ai_Progs\polystrata\strata-poly.exe'
    $exeDir = 'D:\Ai_Progs\polystrata'
    $SHARD1 = 'F:\models_llm\qwen4\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
    $SHARD2 = 'F:\models_llm\qwen4\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf'
    $IDS = '@' + (Join-Path $root 'prompt_ids.txt')
    $PROFILE_SRC = 'D:\Ai_Progs\polystrata\profiles\qwen4exp-40x256.prof'

    foreach ($spec in ($Variants -split ',')) {
        $spec = $spec.Trim()
        $v = $spec; $ctx = $Ctx
        if ($spec -match '^([^@]+)@(\d+)$') { $v = $Matches[1]; $ctx = [int]$Matches[2] }
        if (((Get-Date) - $blockStart).TotalMinutes -gt 9.5) { [void](Say 'BLOCK TIME LIMIT (9.5 min) -- stopping before the lease expires'); break }
        switch ($v) {
            'base'     { $vextra = @('--no-draft','--lookup','0') }
            'mtp3'     { $vextra = @('--mtp-window','3','--lookup','0') }
            'default'  { $vextra = @() }
            'nolookup' { $vextra = @('--no-draft') }
            'lookup'   { $vextra = @('--lookup','0') }
            'mtpdefault' { $vextra = @('--mtp-window','8','--lookup','0') }
            default    { $vextra = @($v) }
        }
        $common = @('--model', $SHARD1, '--shard', $SHARD2, '--max-context', "$ctx")
        $outf = Join-Path $odir ("{0}.{1}.stdout.log" -f $Tag, $v)
        $errf = Join-Path $odir ("{0}.{1}.stderr.log" -f $Tag, $v)
        $prof = Join-Path $odir ("{0}.{1}.prof" -f $Tag, $v)
        if (Test-Path $PROFILE_SRC) { Copy-Item $PROFILE_SRC $prof -Force }
        $argv = $common + @('--tokens', $IDS, '--max-new', "$MaxNew")
        if (Test-Path $prof) { $argv += @('--expert-profile', $prof) }
        $argv += $vextra
        if ($Extra.Count) { $argv += $Extra }
        [void](Say ("VARIANT {0} ctx {1}" -f $v, $ctx))
        [void](Say ("  CMD: `"{0}`" {1}  (cwd {2})" -f $exe, ($argv -join ' '), $exeDir))
        $t0 = Get-Date
        $p = Start-Process -FilePath $exe -ArgumentList $argv -WorkingDirectory $exeDir -PassThru `
             -RedirectStandardOutput $outf -RedirectStandardError $errf -WindowStyle Hidden
        $lastCpu = -1.0; $lastChange = Get-Date; $stallFlag = $false
        while (-not $p.HasExited) {
            Start-Sleep -Seconds 5
            try { $p.Refresh() } catch { break }
            $cpu = 0.0; try { $cpu = $p.TotalProcessorTime.TotalSeconds } catch {}
            if ([math]::Abs($cpu - $lastCpu) -gt 0.5) { $lastCpu = $cpu; $lastChange = Get-Date }
            $stall = ((Get-Date) - $lastChange).TotalSeconds
            Write-Host (Ts ("  .. {0} elapsed {1:N0}s cpu {2:N1}s stall {3:N0}s" -f $v, ((Get-Date)-$t0).TotalSeconds, $cpu, $stall))
            if ($stall -gt 200) { [void](Say ("  !! STALL >200 s in {0} -- possible TDR/hang, killing" -f $v)); $stallFlag = $true; break }
        }
        if ($stallFlag) { try { Stop-Process -Id $p.Id -Force } catch {} }
        $rc = 'n/a'
        try { if ($p.HasExited) { $rc = $p.ExitCode } } catch {}
        $wall = ((Get-Date) - $t0).TotalSeconds
        [void](Say ("  RUN END rc={0} wall={1:N1}s" -f $rc, $wall))
        $lines = @()
        foreach ($f in @($errf, $outf)) { if (Test-Path $f) { $lines += @(Get-Content $f -ErrorAction SilentlyContinue) } }
        foreach ($l in $lines) { if ($l.Trim().Length -gt 0) { Add-Content -Path $log -Value (Ts ("  | " + $l)) -Encoding utf8 } }
        $load=$null; $pp=$null; $tg=$null; $gen=$null; $pn=$null; $mode=$null; $expert=$null; $guess=$null
        foreach ($l in $lines) {
            if ($l -match 'loaded in ([\d\.]+) s') { $load = [double]$Matches[1] }
            if ($l -match '(\d+) of (\d+) routed experts in VRAM') { $expert = ($Matches[1] + '/' + $Matches[2]) }
            if ($l -match 'prompt (\d+) tokens ([\d\.]+) tok/s, generated (\d+) tokens ([\d\.]+) tok/s') {
                $pn=[int]$Matches[1]; $pp=[double]$Matches[2]; $gen=[int]$Matches[3]; $tg=[double]$Matches[4]
                if ($l -match 'tok/s \(([^\)]*)\)') { $mode = $Matches[1] }
                if ($l -match '(\d+) of (\d+) guessed tokens right') { $guess = ($Matches[1] + '/' + $Matches[2]) }
            }
        }
        $results += [pscustomobject]@{ variant=$v; ctx=$ctx; rc=$rc; load=$load; prompt_n=$pn; pp=$pp; tg=$tg; gen=$gen; mode=$mode; experts_in_vram=$expert; guess=$guess; wall=$wall }
        $left = @(Get-Process -Name 'strata-poly' -ErrorAction SilentlyContinue)
        [void](Say ("  process gone: {0} strata-poly still running" -f $left.Count))
        Start-Sleep -Seconds 3
    }
} catch {
    [void](Say ("EXCEPTION: {0}" -f $_.ToString()))
} finally {
    Stop-Process -Name 'strata-poly' -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 4
    if ($samplerJob) { Stop-Job $samplerJob -ErrorAction SilentlyContinue; Remove-Job $samplerJob -Force -ErrorAction SilentlyContinue }
    $rows = @(Import-Csv $csv -ErrorAction SilentlyContinue)
    if ($rows.Count) {
        $d = @($rows | Where-Object { $_.dedicated_MiB -ne '' } | ForEach-Object { [double]$_.dedicated_MiB })
        $s = @($rows | Where-Object { $_.shared_MiB -ne '' } | ForEach-Object { [double]$_.shared_MiB })
        $o = @($rows | Where-Object { $_.other_cpu_pct -ne '' } | ForEach-Object { [double]$_.other_cpu_pct })
        [void](Say ("OBSERVED (block): VRAM dedicated peak {0} MiB, WDDM shared peak {1} MiB, bg CPU max {2:N1}% mean {3:N1}% ({4} samples)" -f `
            $(if($d.Count){($d|Measure-Object -Maximum).Maximum}else{'n/a'}), `
            $(if($s.Count){($s|Measure-Object -Maximum).Maximum}else{'n/a'}), `
            $(if($o.Count){($o|Measure-Object -Maximum).Maximum}else{0}), `
            $(if($o.Count){($o|Measure-Object -Average).Average}else{0}), $rows.Count))
    }
    $results | ConvertTo-Json -Depth 5 | Set-Content (Join-Path $root ("logs\{0}.result.json" -f $Tag)) -Encoding utf8
    if ((Test-Path $LOCK) -and ((Get-Content $LOCK -TotalCount 1) -eq $mine)) { Remove-Item $LOCK -Force; [void](Say 'LOCK RELEASED') }
    else { [void](Say ("LOCK NOT RELEASED (content: {0})" -f (Get-Content $LOCK -TotalCount 1 -ErrorAction SilentlyContinue))) }
}
foreach ($r in $results) { Write-Host ("{0} {1}@{2}: rc={3} load={4} pp={5} tg={6} gen={7} mode={8} experts={9} guess={10} wall={11}" -f $Tag,$r.variant,$r.ctx,$r.rc,$r.load,$r.pp,$r.tg,$r.gen,$r.mode,$r.experts_in_vram,$r.guess,$r.wall) }
