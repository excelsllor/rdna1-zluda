# decode_sgpr block 4: where does a decode token go, and does the k-split matter?
param([int]$WaitMin = 12)
. "$PSScriptRoot\lock.ps1"
Set-BenchPath 'D:\Ai_Progs\llama.cpp\build-decode2'
$bench  = 'D:\Ai_Progs\llama.cpp\build-decode2\bin\llama-bench.exe'
$cand   = 'F:\models_llm\gemma-side-cand.gguf'
$file   = 'D:\Ai_Progs\Zluda\bench\decode_sgpr'

if (-not (Take-Lock -TTL 12 -WaitMin $WaitMin)) { exit 3 }
try {
    Write-Host "=== [1] per-op: Q4_K_T mat-vec time per token (GGML_Q4KT_DEBUG=2, syncs) ==="
    cmd /c "set GGML_Q4KT_DEBUG=2&& $bench -m $cand -ngl 99 -fa 0 -p 8 -n 8 -r 1 > $file\perop.log 2>&1"
    $lines = Get-Content "$file\perop.log" | Select-String -Pattern "^q4kt op:"
    "q4kt op lines: {0}" -f $lines.Count
    $lines | Select-Object -First 3 | ForEach-Object { $_.Line }
    $last = $lines | Select-Object -Last 1
    "LAST: " + $last.Line
    Get-Content "$file\perop.log" | Select-String -Pattern "tg128|pp8" | ForEach-Object { $_.Line }

    Write-Host "=== [2] k-split sweep (ksplit trades stream count against occupancy) ==="
    foreach ($ks in 1,2,4,8) {
        $env:GGML_Q4KT_KSPLIT = "$ks"
        $out = & $bench -m $cand -ngl 99 -fa 0 -p 512 -n 128 -r 2 2>&1 | Select-String "tg128|pp512"
        "ksplit=$ks  " + ($out -join " | ")
    }
    Remove-Item Env:\GGML_Q4KT_KSPLIT
}
finally { Release-Lock }
