$ErrorActionPreference = 'Continue'
$here = 'D:\Ai_Progs\Zluda\bench\decode_lookahead'
Set-Location $here
$log = Join-Path $here 'logs'
New-Item -ItemType Directory -Force -Path $log | Out-Null

function Say($m) { $t = Get-Date -Format 'HH:mm:ss'; Write-Host "[$t] $m" }

Say 'waiting for GPU lock'
py -3.11 lock.py acquire --ttl 12 --wait 780
if ($LASTEXITCODE -ne 0) { Say 'lock not acquired, abort'; exit 1 }
$acq = Get-Content D:\Ai_Progs\Zluda\.rocmlibs\gpu.lock
Say "lock: $acq"
$cpu = (Get-CimInstance Win32_Processor | Select-Object -ExpandProperty LoadPercentage)
Say "cpu load $cpu %"

$stamp = Get-Date -Format 'HHmmss'
$out = Join-Path $log "block1-$stamp.txt"

try {
  Say '--- 1. llama-bench baseline tg128 (-p 0 -n 128 -r 3)'
  & cmd /c "D:\Ai_Progs\Zluda\run-hip.cmd llama-bench.exe -m F:\models_llm\gemma-2b-it\gemma-2b-it.Q4_K_M.gguf -ngl 99 -fa 0 -p 0 -n 128 -r 3" 2>&1 | Tee-Object -FilePath $out -Append | Select-String -Pattern "tg128|model|backend|error" | ForEach-Object { $_.Line }

  Say '--- 2. plain greedy, prose, n=128'
  py -3.11 ab_side.py plain --prompt prompts/prose.txt --n 128 --tag "b1-plain-prose" --logdir $log --timeout 240 2>&1 | Tee-Object -FilePath $out -Append

  Say '--- 3. lookahead, prose, n=128'
  py -3.11 ab_side.py lookahead --prompt prompts/prose.txt --n 128 --tag "b1-lookahead-prose" --logdir $log --timeout 400 2>&1 | Tee-Object -FilePath $out -Append

  Say '--- 4. plain greedy, code, n=128'
  py -3.11 ab_side.py plain --prompt prompts/code.txt --n 128 --tag "b1-plain-code" --logdir $log --timeout 240 2>&1 | Tee-Object -FilePath $out -Append

  Say '--- 5. lookup, code, n=128, draft-max 8'
  py -3.11 ab_side.py lookup --prompt prompts/code.txt --n 128 --tag "b1-lookup-code" --logdir $log --timeout 400 2>&1 | Tee-Object -FilePath $out -Append
}
finally {
  py -3.11 lock.py release
  Say 'released'
}
Say "block1 log: $out"
