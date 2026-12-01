$ErrorActionPreference = 'Continue'
$repo = 'G:\zluda'
$lock = Join-Path $repo 'tools\gpu_lock_run.ps1'
$results = @()

function Run-Test($name, $command, $timeout) {
    $o = & powershell -NoProfile -ExecutionPolicy Bypass -File $lock -Command $command -WorkloadTimeoutSec $timeout 2>&1
    $rc = $LASTEXITCODE
    Write-Output "--- $name rc=$rc ---"
    $o | Select-String 'SUMMARY|PASS|FAIL|ERROR|median|tok/s|tok_per_s|speedup|checks=|REGRESSION|GPU CI|pinned|fused-attn|logits max' |
        Select-Object -Last 8 | ForEach-Object { Write-Output ("   " + $_.Line.Trim()) }
    return [pscustomobject]@{ name = $name; rc = $rc; lines = ($o | Select-Object -Last 40) }
}

# 1) GPU CI gate (phase2+attn_gen+shim+train)
$results += Run-Test 'gpu_ci' ("powershell -NoProfile -ExecutionPolicy Bypass -File " + (Join-Path $repo 'tools\run_gpu_ci.ps1')) 1800

# 2) matmul correctness
$results += Run-Test 'matmul_correctness' ((Join-Path $repo 'run-zluda.cmd') + ' venv\Scripts\python.exe ' + (Join-Path $repo 'bench\matmul_correctness.py')) 900

# 3) infra probe (expect 20/25)
$results += Run-Test 'infra_probe' ((Join-Path $repo 'run-zluda.cmd') + ' venv\Scripts\python.exe ' + (Join-Path $repo 'bench\infra_probe.py') + ' --out bench\results\infra\probe.json') 900

# 4) CUDA-graph decode (baseline vs fused)
$results += Run-Test 'cudagraph_quick' ((Join-Path $repo 'run-zluda.cmd') + ' venv\Scripts\python.exe ' + (Join-Path $repo 'bench\cudagraph_quick.py')) 900

# 5) llama.cpp F16 -fa 0 (compiled PTX must still work after shim changes)
$bat = Join-Path $env:TEMP 'regress_llama_f16.cmd'
Set-Content -Path $bat -Encoding ascii -Value @(
 '@echo off',
 'set PATH=C:\build\llama.cpp\build-ptx86\bin;C:\cuda-12.4.1\bin;%PATH%',
 'set GGML_CUDA_DISABLE_GRAPHS=1',
 'set GGML_CUDA_PDL=0',
 'cd /d "C:\build\llama.cpp\build-ptx86\bin"',
 'call "G:\zluda\run-zluda.cmd" llama-bench.exe -m "G:\zluda\models\qwen05-gguf\qwen2.5-0.5b-instruct-fp16.gguf" -p 64 -n 8 -ngl 99 -fa 0 > "%TEMP%\regress_llama_f16.log" 2>&1',
 'exit /b %ERRORLEVEL%')
$results += Run-Test 'llama_f16' ('cmd /c "' + $bat + '"') 600
$llamaLines = Get-Content (Join-Path $env:TEMP 'regress_llama_f16.log') -ErrorAction SilentlyContinue |
    Select-String 'pp64|tg8|CUDA error|named symbol' | ForEach-Object { $_.Line.Trim() }
Write-Output '--- llama_f16 numbers ---'; $llamaLines | ForEach-Object { Write-Output ("   " + $_) }

# persist summary
$out = Join-Path $repo 'bench\results\post_ptx_regression.json'
@{
  timestamp = (Get-Date).ToString('s')
  tests = @($results | ForEach-Object { @{ name = $_.name; rc = $_.rc; tail = $_.lines } })
  llama_f16 = @($llamaLines)
} | ConvertTo-Json -Depth 6 | Set-Content $out -Encoding utf8
Write-Output "saved $out"
