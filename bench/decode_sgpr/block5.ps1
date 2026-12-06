# decode_sgpr block 5: regression gate (MUL_MAT) + per-op split of a decode token.
param([int]$WaitMin = 12)
. "$PSScriptRoot\lock.ps1"
Set-BenchPath 'D:\Ai_Progs\llama.cpp\build-decode2'
$bin   = 'D:\Ai_Progs\llama.cpp\build-decode2\bin'
$bench = "$bin\llama-bench.exe"
$tbo   = "$bin\test-backend-ops.exe"
$cand  = 'F:\models_llm\gemma-side-cand.gguf'
$file  = 'D:\Ai_Progs\Zluda\bench\decode_sgpr'

if (-not (Take-Lock -TTL 12 -WaitMin $WaitMin)) { exit 3 }
try {
    Write-Host "=== [1] gate: test-backend-ops test -o MUL_MAT (default path) ==="
    cmd /c "$tbo test -o MUL_MAT > $file\tbo_mulmat.log 2>&1"
    Get-Content "$file\tbo_mulmat.log" | Select-String -Pattern "PASSED|FAILED|tests passed|backends passed" | Select-Object -Last 6 | ForEach-Object { $_.Line }

    Write-Host "=== [2] per-op: Q4_K_T GEMV time per decode token (GGML_Q4KT_DEBUG=2) ==="
    cmd /c "set `"GGML_Q4KT_DEBUG=2`" && $bench -m $cand -ngl 99 -fa 0 -p 0 -n 16 -r 1 > $file\perop.log 2>&1"
    $lines = Get-Content "$file\perop.log" | Select-String -Pattern "q4kt op:"
    "q4kt op lines: {0}" -f $lines.Count
    if ($lines.Count -gt 0) {
        $last = $lines | Select-Object -Last 1
        "LAST: " + $last.Line
        $lines | Select-Object -First 2 | ForEach-Object { $_.Line }
    }
    Get-Content "$file\perop.log" | Select-String -Pattern "tg16|tg128" | ForEach-Object { $_.Line }
}
finally { Release-Lock }
