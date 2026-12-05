# seq3.ps1 -- A-B-A designs to cancel the drift/warmth confound.
#
# b3 (30 then 40) and b8 (30,30,40,40) disagree on prefill because whichever config runs later
# in a process is faster. b10 runs 30,40,30 in one process: if 40 beats the SECOND (warmer) 30,
# 40 really is faster; if 40 loses to the FIRST (colder) 30, 30 really is faster.
# b11 does the same for -fa (0,1,0). No model reload happens for fa -- it is a context param.
param([int]$GapSeconds = 25, [int]$GateWaitMinutes = 45)
$B     = 'D:\Ai_Progs\Zluda\bench\qwen4_ncmoe\block.ps1'
$M     = 'F:\models_llm\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$bench = 'D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-bench.exe'
$steps = @(
    @{ tag = 'b10-aba-ncmoe'; arg = "-m $M -ngl 99 -ncmoe 30,40,30 -fa 0 -lm mmap -p 512 -n 128 -r 3" },
    @{ tag = 'b11-aba-fa';    arg = "-m $M -ngl 99 -ncmoe 30 -fa 0,1,0 -lm mmap -p 512 -n 128 -r 3" }
)
$n = 0
foreach ($s in $steps) {
    if ($n -gt 0) { Start-Sleep -Seconds $GapSeconds }
    Write-Host ("[{0}] ===== {1} =====" -f (Get-Date -Format 'HH:mm:ss'), $s.tag)
    & $B -Tag $s.tag -Exe $bench -ArgLine $s.arg -SamplerProcess llama-bench -WaitMinutes $GateWaitMinutes -PollSeconds 10
    Write-Host ("[{0}] ===== {1} done rc={2} =====" -f (Get-Date -Format 'HH:mm:ss'), $s.tag, $LASTEXITCODE)
    $n++
}
Write-Host 'SEQ3 DONE'
