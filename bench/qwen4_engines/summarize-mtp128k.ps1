# summarize-mtp128k.ps1 -- read every run of the 2026-12-13 128k MTP session into one table.
# Reads logs\<tag>\<tag>.<run>.stderr.log (the engine's own lines) and logs\<tag>.result.json.
# Nothing is retyped: the report line is copied from the stderr file it was measured into.
param([string[]]$Tags = @('b128','b128b','m2a','m2b','m3a','m3b','m4a','m4b','b256','m2_256','fz_b128','fz_m2','fz_m3'))
$root = 'D:\Ai_Progs\Zluda\bench\qwen4_engines'
$rows = @()
foreach ($tag in ($Tags -split ',' | Where-Object { $_.Trim() -ne '' } | ForEach-Object { $_.Trim() })) {
    $j = Join-Path $root ("logs\{0}.result.json" -f $tag)
    if (-not (Test-Path $j)) { continue }
    $r = Get-Content $j -Raw | ConvertFrom-Json
    $err = Join-Path $root ("logs\{0}\{0}.{1}.stderr.log" -f $tag, $r.run)
    $otherHeld = $null; $budgetLine = $null; $ssd = $null; $pool = $null
    if (Test-Path $err) {
        foreach ($l in Get-Content $err) {
            if ($l -match 'other programs hold (\d+) MiB') { $otherHeld = [int]$Matches[1] }
            if ($l -match 'effective reserve (\d+) MiB') { $reserve = [int]$Matches[1] }
            if ($l -match 'collect waited ([\d\.]+) ms') { $ssd = [math]::Round([double]$Matches[1]/1000,1) }
            if ($l -match '(\d+) of (\d+) routed experts in VRAM') { $pool = "$($Matches[1])/$($Matches[2])" }
        }
    }
    $ids = @(); if ($r.ids) { $ids = @($r.ids -split ',') }
    $hash = ''
    if ($ids.Count) { $sha=[System.Security.Cryptography.SHA256]::Create(); $h=$sha.ComputeHash([System.Text.Encoding]::ASCII.GetBytes(($ids -join ','))); $hash=([System.BitConverter]::ToString($h) -replace '-','').Substring(0,16) }
    $rows += [pscustomobject]@{
        tag=$tag; run=$r.run; ctx=$r.ctx; new=$r.max_new; extra=$r.extra; env=$r.env
        rc=$r.rc; wall=[math]::Round($r.wall_s); load=$r.load_s; pp=$r.pp; tg=$r.tg
        acc=$r.accepted; att=$r.attempted; slots=$pool; held=$otherHeld; reserve=$reserve
        swapped=$r.swapped; ded=$r.ded_peak; shr=$r.shr_peak; bgmax=$r.bg_max
        n_ids=$r.n_ids; hash=$hash; ssd_s=$ssd; blockmin=$r.block_minutes; lock=$r.lock_line
    }
}
$rows | Format-Table tag,new,rc,wall,load,pp,tg,acc,att,slots,held,reserve,swapped,ded,shr,bgmax,n_ids,hash,ssd_s,blockmin -AutoSize
$rows | Export-Csv (Join-Path $root 'logs\mtp128k-summary.csv') -NoTypeInformation -Encoding utf8
"rows=$($rows.Count) -> logs\mtp128k-summary.csv"
