# seq.ps1 -- remaining Qwen4-35B-A3B -ncmoe / -fa blocks, queued behind the CPU-quiet gate.
# Each block takes its own GPU-lock lease (<= 12 min) via block.ps1 and releases it after.
# The gate waits up to -GateWaitMinutes for the box to go quiet (a 30-40 min LLVM build can
# otherwise land in the middle of a block); a block that cannot get a clean window exits
# without measuring and the sequence moves on.
param(
    [int]$GapSeconds = 45,
    [int]$GateWaitMinutes = 90,
    [string]$Only = ''
)
$B     = 'D:\Ai_Progs\Zluda\bench\qwen4_ncmoe\block.ps1'
$M     = 'F:\models_llm\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$bench = 'D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-bench.exe'

$steps = @(
    # (1) headline: does -ncmoe 40 beat 30 despite ten more layers on the CPU?
    @{ tag = 'b3-ncmoe30-vs-40'; arg = "-m $M -ngl 99 -ncmoe 30,40 -fa 0 -lm mmap -p 512 -n 128 -r 3" },
    # (2) batch sweep (second, warm run) + fa 0 vs 1 at the same split.
    #     llama-bench iterates -fa outermost, so all fa0 rows print before any fa1 test: if fa1
    #     dies on context creation we still keep the fa0 numbers.
    @{ tag = 'b4-batch-fa30';    arg = "-m $M -ngl 99 -ncmoe 30 -fa 0,1 -lm mmap -p 128,256,512,1024 -n 32,128 -r 3" },
    # (3) exact loader buffer sizes from THIS binary (verbose), all three splits, trivial work.
    @{ tag = 'b6-loader-v';      arg = "-m $M -ngl 99 -ncmoe 40,30,20 -fa 0 -lm mmap -p 8 -n 1 -r 1 -v" },
    # (4) the paging case, last: it deliberately over-commits the card by ~5 GiB.
    @{ tag = 'b5-ncmoe20';       arg = "-m $M -ngl 99 -ncmoe 20 -fa 0 -lm mmap -p 512 -n 128 -r 3" }
)

$n = 0
foreach ($s in $steps) {
    if ($Only -ne '' -and $s.tag -notlike "*$Only*") { continue }
    if ($n -gt 0) { Write-Host ("[{0}] gap {1}s before {2}" -f (Get-Date -Format 'HH:mm:ss'), $GapSeconds, $s.tag); Start-Sleep -Seconds $GapSeconds }
    Write-Host ("[{0}] ===== {1} =====" -f (Get-Date -Format 'HH:mm:ss'), $s.tag)
    & $B -Tag $s.tag -Exe $bench -ArgLine $s.arg -SamplerProcess llama-bench -WaitMinutes $GateWaitMinutes -PollSeconds 10
    Write-Host ("[{0}] ===== {1} done rc={2} =====" -f (Get-Date -Format 'HH:mm:ss'), $s.tag, $LASTEXITCODE)
    $n++
}
Write-Host 'SEQ DONE'
