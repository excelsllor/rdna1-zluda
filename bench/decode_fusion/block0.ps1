# block0.ps1 -- recon: is the ggml-cuda MUL_MAT+GLU fusion pass doing work at batch 1?
# Non-paired, single window (the machine is compiling), so only large effects count.
$ErrorActionPreference = "Continue"
$lock = "D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock"
$me   = "decode-fusion"

if (Test-Path $lock) {
    $line = (Get-Content $lock -Raw).Trim()
    Write-Host "[lock] held: $line"
    $parts = $line -split '\s+'
    $stamp = [datetime]::ParseExact($parts[1], "HH:mm:ss", $null)
    $age = ([datetime]::Now - $stamp).TotalMinutes
    if ($parts[0] -ne $me -and $age -lt [int]$parts[2]) {
        Write-Host "[lock] fresh lock of another owner ($age min old) -- abort"
        exit 3
    }
}
"$me $((Get-Date).ToString('HH:mm:ss')) 12" | Set-Content -Path $lock -Encoding ascii
Write-Host "[lock] acquired $((Get-Date).ToString('HH:mm:ss'))"

$model = "F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf"
$out   = "D:\Ai_Progs\Zluda\bench\decode_fusion\logs"
New-Item -ItemType Directory -Force -Path $out | Out-Null

try {
    foreach ($pair in 1..3) {
        foreach ($side in @("fusion_on", "fusion_off")) {
            $env:GGML_CUDA_DISABLE_FUSION = if ($side -eq "fusion_off") { "1" } else { $null }
            # clear the var properly
            if ($side -eq "fusion_on") { Remove-Item Env:\GGML_CUDA_DISABLE_FUSION -ErrorAction SilentlyContinue }
            $log = Join-Path $out "b0_$($side)_p$pair.txt"
            Write-Host "--- pair $pair $side ---"
            cmd /c "D:\Ai_Progs\Zluda\run-hip.cmd llama-bench.exe -m $model -ngl 99 -fa 0 -p 512 -n 128 -r 3" 2>&1 | Tee-Object -FilePath $log | Select-String -Pattern "pp512|tg128" | ForEach-Object { $_.Line }
        }
    }
} finally {
    Remove-Item $lock -ErrorAction SilentlyContinue
    Write-Host "[lock] released $((Get-Date).ToString('HH:mm:ss'))"
}
