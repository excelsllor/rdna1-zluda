# seq.ps1 -- remaining measurement blocks back to back, one lock each, 60 s between.
# Order is by value: (1) ncmoe 40 then 20 (one process, 40 first so its rows are printed even if
# 20 dies on VRAM), (2) -fa 0 vs 1 in one process, (3) PPL -b 512, (4) coherence check.
# Each block: CPU-quiet gate outside the lock, lock, sampler, run, release (see block.ps1).
param([int]$GapSeconds = 60, [string]$Only = '')
$B     = 'D:\Ai_Progs\Zluda\bench\qwen4_profile\block.ps1'
$M     = 'F:\models_llm\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$bench = 'D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-bench.exe'
$ppl   = 'D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-perplexity.exe'
$cli   = 'D:\Ai_Progs\llama.cpp\build-scratch\bin\llama-completion.exe'
$pplf  = 'D:\Ai_Progs\Zluda\bench\q4k_kernel\ppl_text.txt'
$prmpt = 'D:\Ai_Progs\Zluda\bench\qwen4_profile\prompt_cap.txt'

$steps = @(
    @{ tag = 'b2-ncmoe'; exe = $bench; proc = 'llama-bench'
       pre = "-m $M -ngl 99 -ncmoe 40 -fa 0 -lm mmap -p 512 -n 128 -r 1"
       arg = "-m $M -ngl 99 -ncmoe 40,20 -fa 0 -lm mmap -p 512 -n 128 -r 3" },
    @{ tag = 'b4-fa'; exe = $bench; proc = 'llama-bench'
       pre = "-m $M -ngl 99 -ncmoe 30 -fa 0 -lm mmap -p 512 -n 128 -r 1"
       arg = "-m $M -ngl 99 -ncmoe 30 -fa 0,1 -lm mmap -p 512 -n 128 -r 3" },
    @{ tag = 'c1-ppl512'; exe = $ppl; proc = 'llama-perplexity'; pre = ''
       arg = "-m $M -ngl 99 -ncmoe 30 -fa 0 -lm mmap -c 512 --chunks 1 -b 512 -f $pplf" },
    @{ tag = 'c3-coherence'; exe = $cli; proc = 'llama-completion'; pre = ''
       arg = "-m $M -ngl 99 -ncmoe 30 -fa 0 -lm mmap -no-cnv -f $prmpt -n 32 --temp 0 -s 1234 --no-display-prompt --no-warmup" }
)

$n = 0
foreach ($s in $steps) {
    if ($Only -ne '' -and $s.tag -notlike "*$Only*") { continue }
    if ($n -gt 0) { Write-Host ("[{0}] gap {1}s before {2}" -f (Get-Date -Format 'HH:mm:ss'), $GapSeconds, $s.tag); Start-Sleep -Seconds $GapSeconds }
    Write-Host ("[{0}] ===== {1} =====" -f (Get-Date -Format 'HH:mm:ss'), $s.tag)
    if ($s.pre -ne '') {
        & $B -Tag $s.tag -Exe $s.exe -ArgLine $s.arg -PreArgLine $s.pre -SamplerProcess $s.proc
    } else {
        & $B -Tag $s.tag -Exe $s.exe -ArgLine $s.arg -SamplerProcess $s.proc
    }
    Write-Host ("[{0}] ===== {1} done rc={2} =====" -f (Get-Date -Format 'HH:mm:ss'), $s.tag, $LASTEXITCODE)
    $n++
}
Write-Host 'SEQ DONE'
