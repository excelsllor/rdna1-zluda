# run_bench.ps1 -- one llama-bench measurement under ZLUDA, with the shared GPU lock.
#
# Takes the lock atomically (CreateNew), runs one llama-bench invocation, samples
# GPU adapter memory + CPU load while it runs, releases the lock, and prints a
# JSON line with the measured pp/tg plus the exit code.
#
# Usage:
#   run_bench.ps1 -Build ours|main -Graphs 0|1 -P 128 [-N 64] [-R 3] [-Warmup]
param(
    [Parameter(Mandatory = $true)][ValidateSet('ours','main')][string]$Build,
    [Parameter(Mandatory = $true)][ValidateSet('0','1')][string]$Graphs,
    [int]$P = 128,
    [int]$N = 64,
    [int]$R = 3,
    [switch]$Warmup,
    [string]$Tag = 'zluda_main_diff',
    [int]$Lease = 12
)
$ErrorActionPreference = 'Stop'
$root = 'D:\Ai_Progs\Zluda'
$lock = Join-Path $root '.rocmlibs\gpu.lock'
$model = 'F:\llm_model\qwen25_05b_instruct_q4km\qwen2.5-0.5b-instruct-q4_k_m.gguf'
$llamaBin = 'D:\Ai_Progs\llama.cpp\build-cuda\bin'
$buildDir = if ($Build -eq 'ours') { "$root\bench\zluda_main_diff\runtime\ours" } else { "$root\bench\zluda_main_diff\runtime\main" }
$outDir = Join-Path $root 'bench\zluda_main_diff\runs'
New-Item -ItemType Directory -Force $outDir | Out-Null
$label = "{0}_graphs{1}_p{2}{3}" -f $Build, $Graphs, $P, $(if ($Warmup) { '_warm' } else { '' })
$log = Join-Path $outDir "$label.log"

function Get-LockLine {
    if (-not (Test-Path $lock)) { return $null }
    (Get-Content $lock -TotalCount 1).Trim()
}
function Test-Stale([string]$line) {
    if (-not $line) { return $true }
    $parts = $line -split '\s+'
    if ($parts.Count -lt 3) { return $true }
    try { $t = [datetime]::ParseExact($parts[1], 'HH:mm:ss', $null) } catch { return $true }
    $ttl = 12; if (-not [int]::TryParse($parts[2], [ref]$ttl)) { $ttl = 12 }
    $age = ((Get-Date) - $t).TotalMinutes
    if ($age -lt -1) { $age += 1440 }
    return ($age -gt $ttl)
}
function Acquire-Lock([int]$waitMinutes = 10) {
    $deadline = (Get-Date).AddMinutes($waitMinutes)
    while ((Get-Date) -lt $deadline) {
        $cur = Get-LockLine
        if (-not $cur -or (Test-Stale $cur)) {
            $mine = "{0} {1} {2}" -f $Tag, (Get-Date).ToString('HH:mm:ss'), $Lease
            try {
                $fs = [System.IO.FileStream]::new($lock, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write)
                $sw2 = [System.IO.StreamWriter]::new($fs)
                $sw2.Write($mine); $sw2.Flush(); $sw2.Dispose(); $fs.Dispose()
                Write-Host "LOCK ACQUIRED: $mine (was $(if ($cur) { $cur } else { 'FREE' }))"
                return $mine
            } catch { Start-Sleep -Seconds 3; continue }
        }
        Write-Host ("[{0}] lock busy ({1}) -- wait 30s" -f (Get-Date -Format 'HH:mm:ss'), $cur)
        Start-Sleep -Seconds 30
    }
    throw 'could not acquire GPU lock'
}
function Release-Lock([string]$mine) {
    $cur = Get-LockLine
    if ($cur -and $mine -and $cur.StartsWith($Tag)) { Remove-Item $lock -Force; Write-Host 'LOCK RELEASED' }
}

# --- environment (identical for both builds) -------------------------------
$env:ZLUDA_HIP_PATH = 'D:\Ai_Progs\rocm-sdk'
$env:HIP_PATH = 'D:\Ai_Progs\rocm-sdk'
$env:ZLUDA_CC = '8.6'
$env:HIP_VISIBLE_DEVICES = '0'
$env:ROCBLAS_TENSILE_LIBPATH = 'F:\rocm\tensile-tuned'
$env:PATH = "$buildDir;D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;$llamaBin;$env:PATH"
if ($Graphs -eq '0') { $env:GGML_CUDA_DISABLE_GRAPHS = '1' } else { Remove-Item Env:GGML_CUDA_DISABLE_GRAPHS -ErrorAction SilentlyContinue }

$argv = @('-m', $model, '-ngl', '99', '-fa', '0', '-p', "$P", '-n', "$N", '-r', "$R", '-o', 'json')
if ($Warmup) { $argv = @('-m', $model, '-ngl', '99', '-fa', '0', '-p', '8', '-n', '4', '-r', '1', '-o', 'json') }

$mine = Acquire-Lock
$clock = [Diagnostics.Stopwatch]::StartNew()
$samples = New-Object System.Collections.ArrayList
$code = -1
try {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = "$buildDir\zluda.exe"
    $psi.Arguments = (@('--', "$llamaBin\llama-bench.exe") + $argv) -join ' '
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $proc = [System.Diagnostics.Process]::Start($psi)
    $outTask = $proc.StandardOutput.ReadToEndAsync()
    $errTask = $proc.StandardError.ReadToEndAsync()
    while (-not $proc.HasExited) {
        Start-Sleep -Milliseconds 1500
        try {
            $g = Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage','GPU Adapter Memory(*)\Shared Usage' -ErrorAction Stop
            $ded = ($g.CounterSamples | Where-Object { $_.Path -like '*dedicated*' } | Measure-Object -Property CookedValue -Sum).Sum
            $shr = ($g.CounterSamples | Where-Object { $_.Path -like '*shared*' } | Measure-Object -Property CookedValue -Sum).Sum
            [void]$samples.Add([pscustomobject]@{ dedMB = [double][math]::Round($ded / 1MB, 0); shrMB = [double][math]::Round($shr / 1MB, 0) })
        } catch { }
    }
    $proc.WaitForExit()
    $code = $proc.ExitCode
    $text = $outTask.Result + "`n" + $errTask.Result
    Set-Content -Path $log -Value $text -Encoding UTF8
} finally {
    $clock.Stop()
    Release-Lock $mine
}

$dedPeak = 0; $shrPeak = 0
if ($samples.Count -gt 0) {
    $dedPeak = ($samples | Measure-Object -Property dedMB -Maximum).Maximum
    $shrPeak = ($samples | Measure-Object -Property shrMB -Maximum).Maximum
}

$pp = $null; $tg = $null
$m = [regex]::Match($text, '(?s)\[\s*\{.*?\}\s*\]')
if ($m.Success) {
    try {
        foreach ($row in ($m.Value | ConvertFrom-Json)) {
            if ($row.n_prompt -gt 0 -and $null -eq $pp) { $pp = [double]$row.avg_ts }
            if ($row.n_gen -gt 0 -and $null -eq $tg) { $tg = [double]$row.avg_ts }
        }
    } catch { }
}
if ($null -eq $pp -and $null -eq $tg) {
    foreach ($line in ($text -split "`r?`n")) {
        if ($line -match '(?:^|\|)\s*pp(\d+)\s*\|\s*([0-9.]+)') { $pp = [double]$Matches[2] }
        if ($line -match '(?:^|\|)\s*tg(\d+)\s*\|\s*([0-9.]+)') { $tg = [double]$Matches[2] }
    }
}
$errTail = (($text -split "`r?`n") | Where-Object { $_ -match 'error|Error|cannot|not supported|failed|unsupported|invalid' } | Select-Object -Last 3) -join ' | '

[pscustomobject]@{
    label      = $label
    build      = $Build
    graphs     = $Graphs
    p          = $P
    n          = $N
    r          = $R
    warmup     = [bool]$Warmup
    exit       = $code
    pp         = $pp
    tg         = $tg
    wall_s     = [math]::Round($clock.Elapsed.TotalSeconds, 1)
    vram_ded   = $dedPeak
    vram_share = $shrPeak
    lock       = $mine
    err        = $errTail
} | ConvertTo-Json -Compress | Tee-Object -FilePath (Join-Path $outDir "$label.json")
