# Block 1: pattern-ceiling microbenchmark + end-to-end baselines (needs the GPU).
. "$PSScriptRoot\lock.ps1"
$ok = Take-Lock 'decode-bw' 12
if (-not $ok) { Write-Host "no lock"; exit 3 }
try {
    Set-BenchPath 'D:\Ai_Progs\Zluda\bench\decode_bw\binA'
    Write-Host "=== micro.exe ==="
    & "D:\Ai_Progs\Zluda\bench\decode_bw\micro.exe" 0 30
    Write-Host "=== llama-bench gemma-2b Q4_K (binA, dot2=0) ==="
    & "$PSScriptRoot\binA\llama-bench.exe" -m F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf -ngl 99 -fa 0 -p 512 -n 128 -r 2
    Write-Host "=== llama-bench gemma-side-cand Q4_K_T (binA) ==="
    & "$PSScriptRoot\binA\llama-bench.exe" -m F:\models_llm\gemma-side-cand.gguf -ngl 99 -fa 0 -p 512 -n 128 -r 2
} finally {
    Release-Lock
}
