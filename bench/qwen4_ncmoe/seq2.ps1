# seq2.ps1 -- the order-effect controls.
#
# b3 measured -ncmoe 30 first and 40 second in one process, so 40's big prefill win could be
# page warmth rather than the absence of spill. b7 reverses the order; b8 reverses the -fa order
# for both splits in one process. b9 is the lead's residency demo: the same pp512 test repeated
# three times with -r 1, so each row is a separate cold/warm measurement.
param(
    [int]$GapSeconds = 30,
    [int]$GateWaitMinutes = 45
)
$B     = 'D:\Ai_Progs\Zluda\bench\qwen4_ncmoe\block.ps1'
$M     = 'F:\models_llm\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$bench = 'D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-bench.exe'

$steps = @(
    @{ tag = 'b7-rev-ncmoe';   arg = "-m $M -ngl 99 -ncmoe 40,30 -fa 0 -lm mmap -p 512 -n 128 -r 3" },
    @{ tag = 'b8-fa-order';    arg = "-m $M -ngl 99 -ncmoe 30,40 -fa 1,0 -lm mmap -p 512 -n 128 -r 3" },
    @{ tag = 'b9-residency';   arg = "-m $M -ngl 99 -ncmoe 30 -fa 0 -lm mmap -p 512,512,512 -n 128,128 -r 1" }
)
$n = 0
foreach ($s in $steps) {
    if ($n -gt 0) { Write-Host ("[{0}] gap {1}s before {2}" -f (Get-Date -Format 'HH:mm:ss'), $GapSeconds, $s.tag); Start-Sleep -Seconds $GapSeconds }
    Write-Host ("[{0}] ===== {1} =====" -f (Get-Date -Format 'HH:mm:ss'), $s.tag)
    & $B -Tag $s.tag -Exe $bench -ArgLine $s.arg -SamplerProcess llama-bench -WaitMinutes $GateWaitMinutes -PollSeconds 10
    Write-Host ("[{0}] ===== {1} done rc={2} =====" -f (Get-Date -Format 'HH:mm:ss'), $s.tag, $LASTEXITCODE)
    $n++
}
Write-Host 'SEQ2 DONE'
