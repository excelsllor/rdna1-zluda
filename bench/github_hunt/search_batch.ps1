$ErrorActionPreference = 'Stop'
$out = 'D:\Ai_Progs\Zluda\bench\github_hunt\data'
New-Item -ItemType Directory -Force -Path $out | Out-Null

$queries = @(
  'cuda kernel optimization in:name,description,readme stars:>200',
  'high performance gpu kernels in:name,description,readme stars:>200',
  'gpu kernel library cuda stars:>300',
  'cuda gemm optimization no tensor core',
  'cuda hgemm sgemm optimization',
  'quantized inference cuda kernels',
  '4-bit gemv cuda',
  'W4A16 cuda kernel',
  'AWQ cuda kernel',
  'GPTQ cuda kernel',
  'dequantization cuda kernel',
  'int4 matmul cuda kernel',
  'llama.cpp hip rocm',
  'ggml hip',
  'llama.cpp optimized cuda kernels',
  'llama.cpp fork cuda kernels stars:>100',
  'bitnet cuda kernel',
  'ternary quantization cuda kernel',
  'flash attention pascal',
  'attention kernel no tensor cores',
  'flash attention old gpu turing',
  'cuda graphs launch overhead',
  'persistent kernel cuda',
  'dp4a',
  'int8 dot product cuda',
  'int8 gemm pascal turing',
  'pascal optimization cuda kernels',
  'gfx1010',
  'rdna1 rocm',
  'gfx10 optimization',
  'cuda to hip port',
  'hipify cuda hip',
  'rocm kernel library hip',
  'memory bound kernel optimization cuda',
  'lds bank conflict swizzle cuda',
  'mixed precision fp16 packed fma',
  'llm inference kernels amd gpu',
  'quantized gemv hip'
)

$rows = New-Object System.Collections.Generic.List[string]
if (Test-Path "$out\candidates.tsv") { Remove-Item "$out\candidates.tsv" }
$i = 0
foreach ($q in $queries) {
  $i++
  $enc = [uri]::EscapeDataString($q)
  $url = "https://api.github.com/search/repositories?q=$enc&sort=stars&order=desc&per_page=50"
  $resp = $null
  for ($try = 1; $try -le 3; $try++) {
    try {
      $resp = Invoke-RestMethod -Uri $url -Headers @{ 'User-Agent' = 'dsh-agent'; 'Accept' = 'application/vnd.github+json' } -TimeoutSec 30
      break
    } catch {
      $msg = $_.Exception.Message
      Write-Host "Q$i try$try FAIL: $msg"
      Start-Sleep -Seconds 25
    }
  }
  if ($null -eq $resp) { Start-Sleep -Seconds 10; continue }
  $resp | ConvertTo-Json -Depth 6 | Set-Content "$out\search_$i.json" -Encoding UTF8
  foreach ($it in $resp.items) {
    $lic = if ($it.license) { $it.license.spdx_id } else { 'NONE' }
    $topics = ($it.topics -join ';')
    $desc = ($it.description -replace "`t", ' ' -replace "`n", ' ')
    $rows.Add("$($it.full_name)`t$($it.stargazers_count)`t$($it.language)`t$lic`t$($it.pushed_at)`t$($it.archived)`t$($it.html_url)`t$desc`t$topics`t$q")
  }
  Write-Host "Q$i ok: $($resp.total_count) total, $($resp.items.Count) fetched :: $q"
  Start-Sleep -Seconds 7
}
$rows | Set-Content "$out\candidates.tsv" -Encoding UTF8
Write-Host "DONE rows=$($rows.Count)"
