# ab.ps1 -- one paired A/B block through bench/quiet_gate.py, saved to results\<Tag>.log
#   & .\ab.ps1 -Tag "fam_gcn_pp512" -CandTag gcn -P 512 -N 0
#   & .\ab.ps1 -Tag "j_pp128_j16" -CandTag rdna2 -CandEnv "GGML_CUDA_MMQ_J=16" -P 128 -N 0
# The command template uses quiet_gate's {side} placeholder, so each side runs its own
# copy of the tree's llama-bench.exe from bin\<side> (with that side's ggml-hip.dll).
param(
    [Parameter(Mandatory=$true)][string]$Tag,
    [string]$Model = 'D:\models_llm\gemma-side-cand.gguf',
    [int]$P = 512,
    [int]$N = 128,
    [int]$R = 2,
    [int]$Rounds = 2,
    [int]$Pairs = 2,
    [string]$BaseTag = 'rdna2',
    [string]$CandTag = 'gcn',
    [string]$BaseEnv = '',
    [string]$CandEnv = '',
    [string]$Extra = '',
    [int]$WaitTimeout = 300,
    [switch]$DryRun
)
$ErrorActionPreference = 'Continue'
# llama-bench.exe needs the ROCm DLLs on PATH (rocblas.stock first), else it dies with 0xC0000135.
$env:PATH = "D:\Ai_Progs\rocm-sdk\bin\rocblas.stock;D:\Ai_Progs\rocm-sdk\bin;D:\Ai_Progs\rocm-sdk\lib\llvm\bin;$env:PATH"
$root = 'D:\Ai_Progs\Zluda\bench\mmq_rdna1_cfg'
$exe  = "$root\bin\{side}\llama-bench.exe"
$out  = Join-Path $root "results\$Tag.log"
New-Item -ItemType Directory -Force -Path (Join-Path $root 'results') | Out-Null

$qa = @(
    'D:\Ai_Progs\Zluda\bench\quiet_gate.py',
    '--rounds', "$Rounds", '--pairs', "$Pairs",
    '--gpu-max', '85', '--cpu-max', '95', '--wait-timeout', "$WaitTimeout",
    '--base-tag', $BaseTag, '--cand-tag', $CandTag
)
if ($BaseEnv) { $qa += @('--base-env', $BaseEnv) }
if ($CandEnv) { $qa += @('--cand-env', $CandEnv) }
$qa += @('--', $exe, '-m', $Model, '-ngl', '99', '-fa', '0', '-p', "$P", '-n', "$N", '-r', "$R")
if ($Extra) { $qa += ($Extra -split '\s+') }

"=== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  tag=$Tag" | Out-Host
"py -3.11 $($qa -join ' ')" | Out-Host
if ($DryRun) { exit 0 }
& py -3.11 @qa 2>&1 | Tee-Object -FilePath $out
exit $LASTEXITCODE
