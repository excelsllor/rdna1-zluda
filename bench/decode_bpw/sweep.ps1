# Decode sweep v2: round-robin over all quant types with the Q4_K anchor repeated
# every round, so each measurement can be normalised to the known 143.1 tok/s window.
# Usage: & .\sweep.ps1 -Tag b1 -Rounds 2
param(
    [string]$Tag = 'b1',
    [int]$Rounds = 2,
    [int]$Reps = 2,
    [int]$Pre = 0,
    [string]$Only = '',
    [int]$MaxWaitMin = 20,
    [int]$MaxBlockMin = 10
)
. 'D:\Ai_Progs\Zluda\bench\decode_bw\lock.ps1'
$env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\llama.cpp\build-scratch\bin;" + $env:PATH
$env:ROCBLAS_TENSILE_LIBPATH = 'F:\rocm\tensile-tuned'
$bench = 'D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-bench.exe'
$outDir = "D:\Ai_Progs\Zluda\bench\decode_bpw\logs"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$all = [ordered]@{
    'Q2_K'    = 'F:\models_llm\tmp_q\gemma-2b-pure-Q2_K.gguf'
    'Q3_K'    = 'F:\models_llm\tmp_q\gemma-2b-pure-Q3_K.gguf'
    'IQ3_XXS' = 'F:\models_llm\tmp_iq\gemma-2b-pure-IQ3_XXS.gguf'
    'IQ3_S'   = 'F:\models_llm\tmp_iq\gemma-2b-pure-IQ3_S.gguf'
    'IQ4_XS'  = 'F:\models_llm\tmp_iq\gemma-2b-pure-IQ4_XS.gguf'
    'IQ4_NL'  = 'F:\models_llm\tmp_iq\gemma-2b-pure-IQ4_NL.gguf'
    'Q4_K'    = 'F:\models_llm\tmp_q\gemma-2b-pure-Q4_K.gguf'
    'Q5_K'    = 'F:\models_llm\tmp_q\gemma-2b-pure-Q5_K.gguf'
    'Q6_K'    = 'F:\models_llm\tmp_q\gemma-2b-pure-Q6_K.gguf'
    'Q8_0'    = 'F:\models_llm\tmp_q\gemma-2b-pure-Q8_0.gguf'
}
$order = 'Q2_K','Q3_K','IQ3_XXS','IQ3_S','IQ4_XS','IQ4_NL','Q5_K','Q6_K','Q8_0'
if ($Only) { $order = $Only -split ',' }

function Wait-Take([int]$minutes) {
    $deadline = (Get-Date).AddMinutes($minutes)
    while ((Get-Date) -lt $deadline) {
        $line = Get-Content $script:LockPath -ErrorAction SilentlyContinue | Select-Object -First 1
        $free = (-not $line) -or ($line -match '^decode-bw ')
        if (-not $free) {
            $p = $line -split '\s+'
            try {
                $t = [datetime]::ParseExact($p[1], 'HH:mm:ss', $null); $t = (Get-Date).Date.Add($t.TimeOfDay)
                $free = (((Get-Date) - $t).TotalMinutes -ge [int]$p[2])
            } catch { $free = $true }
        }
        if ($free) {
            "decode-bw $(Get-Date -Format 'HH:mm:ss') 12" | Set-Content -Path $script:LockPath -Encoding ascii
            $chk = Get-Content $script:LockPath | Select-Object -First 1
            if ($chk -match '^decode-bw ') { Write-Host "[lock] taken $(Get-Date -Format 'HH:mm:ss') tag=$Tag"; return $true }
        }
        Start-Sleep -Seconds 5
    }
    return $false
}

function Run-One([string]$type, [string]$path, [string]$label) {
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $log = Join-Path $outDir "$Tag`_$label.log"
    & $bench -m $path -ngl 99 -fa 0 -p $Pre -n 128 -r $Reps *> $log
    $sw.Stop()
    $txt = Get-Content $log -Raw
    $line = ($txt -split "`n" | Where-Object { $_ -match '\|\s*tg128\s*\|' } | Select-Object -Last 1)
    if (-not $line) { Write-Host "[$Tag] $type FAILED - see $log"; Get-Content $log | Select-Object -Last 8; return $null }
    $mm = [regex]::Match($line, '([0-9]+\.[0-9]+)\s*[^0-9\s]\s*([0-9]+\.[0-9]+)\s*\|\s*$')
    if (-not $mm.Success) { $mm = [regex]::Match($line, '([0-9]+\.[0-9]+)\s*\|\s*$') }
    $tg = [double]$mm.Groups[1].Value
    $sd = if ($mm.Groups.Count -gt 2 -and $mm.Groups[2].Value) { [double]$mm.Groups[2].Value } else { 0 }
    Write-Host ("[{0}] r{1} {2,-8} tg128 {3,8:F2} +- {4,5:F2}  ({5}s)" -f $Tag, $round, $type, $tg, $sd, [math]::Round($sw.Elapsed.TotalSeconds,1))
    return [pscustomobject]@{ Tag = $Tag; Round = $round; Type = $type; TokS = $tg; SD = $sd; Secs = [math]::Round($sw.Elapsed.TotalSeconds,1) }
}

if (-not (Wait-Take $MaxWaitMin)) { Write-Host "[lock] gave up"; exit 3 }
$cpu0 = (Get-CimInstance Win32_Processor).LoadPercentage
Write-Host "[env] lock=$(Get-Content $script:LockPath -First 1) tensile=$env:ROCBLAS_TENSILE_LIBPATH cpu=$cpu0% reps=$Reps rounds=$Rounds"
$rows = @()
$t0 = Get-Date
try {
    for ($round = 1; $round -le $Rounds; $round++) {
        foreach ($k in $order) {
            if (((Get-Date) - $t0).TotalMinutes -gt $MaxBlockMin) { Write-Host "[lock] block budget hit, stopping"; break }
            $r = Run-One $k $all[$k] "$k`_r$round"
            if ($r) { $rows += $r }
        }
        if (((Get-Date) - $t0).TotalMinutes -gt $MaxBlockMin) { break }
        # anchor: plain Q4_K, same window -> normalisation to the 143.1 reference
        $r = Run-One 'Q4_K_anchor' $all['Q4_K'] "ANCHOR_r$round"
        if ($r) { $rows += $r }
    }
} finally { Release-Lock }
$cpu1 = (Get-CimInstance Win32_Processor).LoadPercentage
Write-Host "[env] end cpu=$cpu1% elapsed=$([math]::Round(((Get-Date)-$t0).TotalMinutes,1))min"
$csv = "D:\Ai_Progs\Zluda\bench\decode_bpw\logs\$Tag.csv"
$rows | Export-Csv -NoTypeInformation -Path $csv
Write-Host "[done] $csv"
$rows | Format-Table -AutoSize
