# Perplexity for the gemma-2b pure quants on the shared ppl text. One lock block.
param([string]$Tag = 'ppl', [int]$Chunks = 16, [int]$Batch = 512, [int]$MaxWaitMin = 20, [int]$MaxBlockMin = 9)
. 'D:\Ai_Progs\Zluda\bench\decode_bw\lock.ps1'
$env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\llama.cpp\build-scratch\bin;" + $env:PATH
$env:ROCBLAS_TENSILE_LIBPATH = 'F:\rocm\tensile-tuned'
$ppl = 'D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-perplexity.exe'
$text = 'D:\Ai_Progs\Zluda\bench\q4k_kernel\ppl_text.txt'
$outDir = "D:\Ai_Progs\Zluda\bench\decode_bpw\logs"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$models = [ordered]@{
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
function Wait-Take([int]$minutes) {
    $deadline = (Get-Date).AddMinutes($minutes)
    while ((Get-Date) -lt $deadline) {
        $line = Get-Content $script:LockPath -ErrorAction SilentlyContinue | Select-Object -First 1
        $free = (-not $line) -or ($line -match '^decode-bw ')
        if (-not $free) {
            $p = $line -split '\s+'
            try { $t = [datetime]::ParseExact($p[1], 'HH:mm:ss', $null); $t = (Get-Date).Date.Add($t.TimeOfDay); $free = (((Get-Date) - $t).TotalMinutes -ge [int]$p[2]) } catch { $free = $true }
        }
        if ($free) {
            "decode-bw $(Get-Date -Format 'HH:mm:ss') 12" | Set-Content -Path $script:LockPath -Encoding ascii
            if ((Get-Content $script:LockPath | Select-Object -First 1) -match '^decode-bw ') { Write-Host "[lock] taken $(Get-Date -Format 'HH:mm:ss') tag=$Tag"; return $true }
        }
        Start-Sleep -Seconds 5
    }
    return $false
}
if (-not (Wait-Take $MaxWaitMin)) { Write-Host "[lock] gave up"; exit 3 }
$t0 = Get-Date
$rows = @()
try {
    foreach ($k in $models.Keys) {
        if (((Get-Date) - $t0).TotalMinutes -gt $MaxBlockMin) { Write-Host "[lock] budget hit"; break }
        $log = Join-Path $outDir "$Tag`_$k.log"
        $sw = [Diagnostics.Stopwatch]::StartNew()
        & $ppl -m $models[$k] -f $text -ngl 99 -fa 0 -b $Batch -c 512 --chunks $Chunks -t 4 *> $log
        $sw.Stop()
        $txt = Get-Content $log -Raw
        $m = [regex]::Match($txt, 'Final estimate: PPL = ([0-9.]+)\s*\+/-\s*([0-9.]+)')
        $nc = [regex]::Match($txt, '(\d+) chunks')
        if (-not $m.Success) { Write-Host "[$Tag] $k PPL FAILED"; Get-Content $log | Select-Object -Last 10; continue }
        $rows += [pscustomobject]@{ Type = $k; PPL = [double]$m.Groups[1].Value; Err = [double]$m.Groups[2].Value; Note = $nc.Value; Secs = [math]::Round($sw.Elapsed.TotalSeconds,1) }
        Write-Host ("[{0}] {1,-8} PPL {2,8:F4} +- {3:F4}  {4}  ({5}s)" -f $Tag, $k, $m.Groups[1].Value, $m.Groups[2].Value, $nc.Value, [math]::Round($sw.Elapsed.TotalSeconds,1))
    }
} finally { Release-Lock }
$rows | Export-Csv -NoTypeInformation -Path (Join-Path $outDir "$Tag.csv")
$rows | Format-Table -AutoSize
