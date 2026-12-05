$out = 'D:\Ai_Progs\Zluda\bench\github_hunt\data'
$qs = @(
  'repo:ggml-org/llama.cpp gfx1010',
  'repo:ggml-org/llama.cpp RDNA1 performance',
  'repo:ggml-org/llama.cpp "RX 5700"',
  'repo:ggml-org/llama.cpp instruction cache',
  'repo:ggml-org/llama.cpp dp4a RDNA',
  'gfx1010 dp4a',
  'RDNA1 llama.cpp slow',
  'repo:ggml-org/llama.cpp mad=on gfx1010'
)
$i = 0
foreach ($q in $qs) {
  $i++
  $enc = [uri]::EscapeDataString($q)
  $url = "https://api.github.com/search/issues?q=$enc&sort=reactions&order=desc&per_page=20"
  try {
    $r = Invoke-RestMethod -Uri $url -Headers @{ 'User-Agent' = 'dsh'; 'Accept' = 'application/vnd.github+json' } -TimeoutSec 30
    $r | ConvertTo-Json -Depth 5 | Set-Content "$out\issues_$i.json" -Encoding UTF8
    "Q$i n=$($r.total_count)"
    foreach ($it in $r.items) { "  [{0}] {1} :: {2}" -f $it.number, $it.title, $it.html_url }
  } catch { "Q$i FAIL $($_.Exception.Message)" }
  Start-Sleep -Seconds 8
}
