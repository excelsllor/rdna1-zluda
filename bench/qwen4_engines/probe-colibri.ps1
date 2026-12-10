# probe-colibri.ps1 -- find the working POST route/shape on colibri's OpenAI gateway.
param([int]$Port = 8765)
$ErrorActionPreference = 'Continue'
. 'D:\Ai_Progs\Zluda\bench\qwen4_engines\lib.ps1'
$root = 'D:\Ai_Progs\Zluda\bench\qwen4_engines'
$odir = Join-Path $root 'logs\probe'
New-Item -ItemType Directory -Force -Path $odir | Out-Null
$ModelDir = 'D:\Ai_Progs\colibri-models\Qwen4-35B-A3B.colibri'

$gate = Wait-CpuGate -MaxPct 20 -MinConsecutive 4 -WaitMinutes 20
if (-not $gate.ok) { Write-Host 'CPU GATE TIMEOUT'; exit 7 }
$lk = Acquire-Lock -LeaseMinutes 12
if (-not $lk.ok) { Write-Host 'NO LOCK'; exit 9 }
$mine = $lk.line
Write-Host (Ts ("LOCK: {0}" -f $mine))
$env:COLI_VULKAN = '1'; $env:Q38_MTP = '0'
try {
    $outf = Join-Path $odir 'serve.out.log'; $errf = Join-Path $odir 'serve.err.log'
    $t0 = Get-Date
    $p = Start-Process -FilePath 'py' -ArgumentList @('-3','D:\Ai_Progs\colibri\coli','serve','--model',$ModelDir,'--ctx','4096','--port',"$Port") -WorkingDirectory 'D:\Ai_Progs\colibri' -PassThru -RedirectStandardOutput $outf -RedirectStandardError $errf -WindowStyle Hidden
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    while ($sw.Elapsed.TotalSeconds -lt 900) {
        Start-Sleep -Milliseconds 700
        try { $p.Refresh(); if ($p.HasExited) { Write-Host 'server exited'; break } } catch { }
        try { $r = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/v1/models" -UseBasicParsing -TimeoutSec 3 -ErrorAction Stop
              if ($r.StatusCode -eq 200) { break } } catch { }
    }
    Write-Host (Ts ("ready after {0:N1} s" -f ((Get-Date) - $t0).TotalSeconds))
    Write-Host "--- GET /v1/models ---"
    try { (Invoke-WebRequest -Uri "http://127.0.0.1:$Port/v1/models" -UseBasicParsing -TimeoutSec 10).Content.Substring(0,400) } catch { Write-Host "ERR $($_.Exception.Message)" }

    $prompt = 'The RX 5700 XT is a graphics card'
    $probes = @(
        @{ n = 'completions+model'; path = '/v1/completions'; body = @{ model = 'qwen4'; prompt = $prompt; max_tokens = 4; temperature = 0.0; stream = $false } },
        @{ n = 'completions-nomodel'; path = '/v1/completions'; body = @{ prompt = $prompt; max_tokens = 4; temperature = 0.0; stream = $false } },
        @{ n = 'chat'; path = '/v1/chat/completions'; body = @{ model = 'qwen4'; messages = @(@{ role = 'user'; content = $prompt }); max_tokens = 4; temperature = 0.0; stream = $false } }
    )
    foreach ($pr in $probes) {
        $js = $pr.body | ConvertTo-Json -Compress -Depth 6
        try {
            $req = [System.Net.HttpWebRequest]::Create("http://127.0.0.1:$Port" + $pr.path)
            $req.Method = 'POST'; $req.ContentType = 'application/json'; $req.Timeout = 300000; $req.ReadWriteTimeout = 300000
            $b = [System.Text.Encoding]::UTF8.GetBytes($js); $req.ContentLength = $b.Length
            $rs = $req.GetRequestStream(); $rs.Write($b, 0, $b.Length); $rs.Close()
            $resp = $req.GetResponse()
            $sr = New-Object System.IO.StreamReader($resp.GetResponseStream())
            $txt = $sr.ReadToEnd(); $sr.Close(); $resp.Close()
            Write-Host ("[{0}] HTTP {1}: {2}" -f $pr.n, [int]$resp.StatusCode, $txt.Substring(0, [math]::Min(500, $txt.Length)))
        } catch [System.Net.WebException] {
            $ex = $_.Exception
            $code = 'n/a'; $body = $ex.Message
            if ($ex.Response -ne $null) {
                $code = [int]$ex.Response.StatusCode
                try { $sr2 = New-Object System.IO.StreamReader($ex.Response.GetResponseStream()); $body = $sr2.ReadToEnd(); $sr2.Close() } catch { }
            }
            Write-Host ("[{0}] HTTP {1}: {2}" -f $pr.n, $code, $body.Substring(0, [math]::Min(500, $body.Length)))
        }
    }
} finally {
    Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match '^(qwen38|colibri)$' } | ForEach-Object { try { Stop-Process -Id $_.Id -Force } catch { } }
    try { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue } catch { }
    Start-Sleep -Seconds 3
    if (Lock-Release -mine $mine) { Write-Host 'LOCK RELEASED' }
}
