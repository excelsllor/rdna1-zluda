# Block 2: paired A/B of the Q4_K_T T=1 kernel against T=2 (env-gated).
param([string]$Model = 'F:\models_llm\gemma-side-cand.gguf', [int]$Rounds = 2, [int]$Pairs = 2)
. "$PSScriptRoot\lock.ps1"
$ok = Take-Lock 'decode-bw' 12
if (-not $ok) { Write-Host "no lock"; exit 3 }
try {
    Set-BenchPath 'D:\Ai_Progs\llama.cpp\build-decode'
    $bench = 'D:\Ai_Progs\llama.cpp\build-decode\bin\llama-bench.exe'
    py -3.11 D:\Ai_Progs\Zluda\bench\quiet_gate.py --rounds $Rounds --pairs $Pairs `
        --gpu-max 85 --cpu-max 95 --wait-timeout 600 `
        --base-env "GGML_Q4KT_T1=0" --cand-env "GGML_Q4KT_T1=1" `
        -- $bench -m $Model -ngl 99 -fa 0 -p 512 -n 128 -r 2
} finally {
    Release-Lock
}
