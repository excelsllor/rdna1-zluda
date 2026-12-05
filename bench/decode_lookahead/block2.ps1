$ErrorActionPreference = 'Continue'
$here = 'D:\Ai_Progs\Zluda\bench\decode_lookahead'
Set-Location $here
$log = Join-Path $here 'logs'
New-Item -ItemType Directory -Force -Path $log | Out-Null
function Say($m) { Write-Host ("[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $m) }

Say 'waiting for GPU lock'
py -3.11 lock.py acquire --ttl 12 --wait 780
if ($LASTEXITCODE -ne 0) { Say 'lock not acquired, abort'; exit 1 }
Say ("lock: " + (Get-Content D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock))
Say ("cpu load " + (Get-CimInstance Win32_Processor | Select-Object -ExpandProperty LoadPercentage) + " %")

$stamp = Get-Date -Format 'HHmmss'
$out = Join-Path $log "block2-$stamp.txt"

try {
  Say '--- baseline llama-bench tg128 (sanity, -p 0 -n 128 -r 3)'
  & cmd /c "D:\Ai_Progs\Zluda\run-hip.cmd llama-bench.exe -m F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf -ngl 99 -fa 0 -p 0 -n 128 -r 3" 2>&1 |
      Select-String -Pattern "tg128" | ForEach-Object { $_.Line }

  Say '--- prose sweep: plain, W/N/G variants, stock lookahead, plain'
  py -3.11 sweep.py --prompt prompts/prose.txt --n 128 --logdir $log --out (Join-Path $log "sweep-prose-$stamp.json") `
     --run plain `
     --run "lookahead:bin/lookahead_w1_n2_g1.exe" `
     --run "lookahead:bin/lookahead_w2_n3_g2.exe" `
     --run "lookahead:bin/lookahead_w2_n4_g2.exe" `
     --run "lookahead:bin/lookahead_w3_n4_g3.exe" `
     --run "lookahead:bin/lookahead_w4_n5_g4.exe" `
     --run "lookahead:bin/lookahead_w8_n5_g8.exe" `
     --run lookahead `
     --run plain 2>&1 | Tee-Object -FilePath $out -Append

  Say '--- code sweep: plain, stock lookahead'
  py -3.11 sweep.py --prompt prompts/code.txt --n 128 --logdir $log --out (Join-Path $log "sweep-code-$stamp.json") `
     --run plain --run lookahead 2>&1 | Tee-Object -FilePath $out -Append

  Say '--- lookup: prose (honesty: no repetition) and code (repetitive), draft 8'
  py -3.11 sweep.py --prompt prompts/prose.txt --n 128 --logdir $log --out (Join-Path $log "sweep-lookup-prose-$stamp.json") `
     --run plain --run lookup 2>&1 | Tee-Object -FilePath $out -Append
  py -3.11 sweep.py --prompt prompts/code.txt --n 128 --logdir $log --out (Join-Path $log "sweep-lookup-code-$stamp.json") `
     --run plain --run lookup 2>&1 | Tee-Object -FilePath $out -Append
}
finally {
  py -3.11 lock.py release
  Say 'released'
}
Say "block2 log: $out"
