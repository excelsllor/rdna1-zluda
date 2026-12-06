param([switch]$selfTest)

# llama.cpp launcher for this box: choose runtime, model and launch flags, start the server, open chat.
#
# LM Studio only offers runtimes it installed itself, and llama-server's web UI cannot switch runtime
# or flags because it is already running. This is that missing control panel.

Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
[System.Windows.Forms.Application]::EnableVisualStyles()

$script:proc = $null
$script:modelMap = @{}
$script:port = 8080

$runtimes = @(
    @{ Name='HIP (gfx1010) - build-scratch'; Exe='D:\Ai_Progs\llama.cpp\build-scratch\srv-msvc\llama-server.exe';
       Env=@{ HIP_PATH='D:\Ai_Progs\rocm-sdk'; ROCBLAS_TENSILE_LIBPATH='F:\rocm\tensile-tuned';
              Prepend=@('D:\Ai_Progs\rocm-sdk\bin\rocblas.stock','D:\Ai_Progs\rocm-sdk\bin','D:\Ai_Progs\llama.cpp\build-scratch\bin') };
       Ngl='99'; Fa='1';
       Note='Q4_K_T, RDNA1 MMQ per-type policy, tuned Tensile. pp512 2049 / tg128 143 on gemma-2b Q4_K.' }
    @{ Name='HIP CPU-only (A/B baseline)'; Exe='D:\Ai_Progs\llama.cpp\build-scratch\srv-msvc\llama-server.exe';
       Env=@{ HIP_PATH='D:\Ai_Progs\rocm-sdk'; ROCBLAS_TENSILE_LIBPATH='F:\rocm\tensile-tuned';
              Prepend=@('D:\Ai_Progs\rocm-sdk\bin\rocblas.stock','D:\Ai_Progs\rocm-sdk\bin','D:\Ai_Progs\llama.cpp\build-scratch\bin') };
       Ngl='0'; Fa='0';
       Note='Same binary without offload, to see what the card actually buys.' }
    @{ Name='ZLUDA (CUDA on AMD) - build-cuda'; Exe='D:\Ai_Progs\llama.cpp\build-cuda\bin\llama-server.exe';
       Env=@{ HIP_PATH='D:\Ai_Progs\rocm-sdk'; ZLUDA_HIP_PATH='D:\Ai_Progs\rocm-sdk';
              Prepend=@('D:\Ai_Progs\Zluda\target\release','D:\Ai_Progs\rocm-sdk\bin\rocblas.stock','D:\Ai_Progs\rocm-sdk\bin','D:\Ai_Progs\llama.cpp\build-cuda\bin') };
       Ngl='99'; Fa='0';
       Note='CUDA build through ZLUDA. -fa 1 works now but measures 0.90x on prefill, so it stays off.' }
)

$presets = @(
    @{ Name='(none)'; Args=@() }
    @{ Name='Qwen4 32k (measured best)'; Args=@('-ncmoe','28','-c','32768','-ctk','q4_0','-ctv','q4_0','-lm','mmap','-fa','1') }
    @{ Name='Qwen4 8k (short chat)';     Args=@('-ncmoe','30','-c','8192','-fa','1','-lm','mmap') }
    @{ Name='Gemma, flash-attn off';     Args=@('-fa','0') }
    @{ Name='Small ctx, max speed';      Args=@('-c','2048','-fa','0') }
)

function Get-Models {
    $list = @()
    foreach ($root in @('D:\models_llm','F:\models_llm')) {
        if (-not (Test-Path $root)) { continue }
        $list += Get-ChildItem $root -Recurse -Filter '*.gguf' -ErrorAction SilentlyContinue |
                 Where-Object { $_.Name -notmatch '-\d{5}-of-\d{5}' -or $_.Name -match '00001-of' }
    }
    return $list | Sort-Object Name
}

$form = New-Object System.Windows.Forms.Form
$form.Text = 'llama.cpp launcher - RX 5700 XT (gfx1010)'
$form.Size = New-Object System.Drawing.Size(1000, 780)
$form.StartPosition = 'CenterScreen'
$form.Font = New-Object System.Drawing.Font('Segoe UI', 9)

function Add-Label($text, $x, $y, $w = 80) {
    $l = New-Object System.Windows.Forms.Label
    $l.Text = $text; $l.Location = New-Object System.Drawing.Point($x, $y); $l.Size = New-Object System.Drawing.Size($w, 20)
    $form.Controls.Add($l); return $l
}

Add-Label 'Runtime' 14 16 | Out-Null
$cbRuntime = New-Object System.Windows.Forms.ComboBox
$cbRuntime.Location = New-Object System.Drawing.Point(110, 13)
$cbRuntime.Size = New-Object System.Drawing.Size(400, 24)
$cbRuntime.DropDownStyle = 'DropDownList'
$runtimes | ForEach-Object { [void]$cbRuntime.Items.Add($_.Name) }
$cbRuntime.SelectedIndex = 0
$form.Controls.Add($cbRuntime)

$lblNote = New-Object System.Windows.Forms.Label
$lblNote.Location = New-Object System.Drawing.Point(525, 16); $lblNote.Size = New-Object System.Drawing.Size(450, 32)
$lblNote.ForeColor = [System.Drawing.Color]::DimGray
$form.Controls.Add($lblNote)

Add-Label 'Model' 14 54 | Out-Null
$cbModel = New-Object System.Windows.Forms.ComboBox
$cbModel.Location = New-Object System.Drawing.Point(110, 51)
$cbModel.Size = New-Object System.Drawing.Size(740, 24)
$cbModel.DropDownStyle = 'DropDownList'
$cbModel.DropDownWidth = 950
$form.Controls.Add($cbModel)

$btnRescan = New-Object System.Windows.Forms.Button
$btnRescan.Text = 'Rescan'; $btnRescan.Location = New-Object System.Drawing.Point(860, 50); $btnRescan.Size = New-Object System.Drawing.Size(115, 26)
$form.Controls.Add($btnRescan)

Add-Label 'Preset' 14 92 | Out-Null
$cbPreset = New-Object System.Windows.Forms.ComboBox
$cbPreset.Location = New-Object System.Drawing.Point(110, 89)
$cbPreset.Size = New-Object System.Drawing.Size(400, 24)
$cbPreset.DropDownStyle = 'DropDownList'
$presets | ForEach-Object { [void]$cbPreset.Items.Add($_.Name) }
$cbPreset.SelectedIndex = 0
$form.Controls.Add($cbPreset)

$gb = New-Object System.Windows.Forms.GroupBox
$gb.Text = 'Launch flags'; $gb.Location = New-Object System.Drawing.Point(14, 125); $gb.Size = New-Object System.Drawing.Size(960, 128)
$form.Controls.Add($gb)

function Add-Flag($label, $x, $y, $value, $width) {
    $l = New-Object System.Windows.Forms.Label
    $l.Text = $label; $l.Location = New-Object System.Drawing.Point($x, $y); $l.Size = New-Object System.Drawing.Size(58, 20)
    $gb.Controls.Add($l)
    $t = New-Object System.Windows.Forms.TextBox
    $t.Location = New-Object System.Drawing.Point(($x + 58), ($y - 2)); $t.Size = New-Object System.Drawing.Size($width, 24); $t.Text = $value
    $gb.Controls.Add($t)
    return $t
}

$txtNgl   = Add-Flag '-ngl'     12  26 '99'   55
$txtCtx   = Add-Flag '-c'       150 26 '4096' 75
$txtFa    = Add-Flag '-fa'      295 26 '1'    45
$txtNcmoe = Add-Flag '-ncmoe'   410 26 ''     55
$txtCtk   = Add-Flag '-ctk'     540 26 ''     65
$txtCtv   = Add-Flag '-ctv'     675 26 ''     65
$txtLm    = Add-Flag '-lm'      810 26 'mmap' 80

$lblExtra = New-Object System.Windows.Forms.Label
$lblExtra.Text = 'extra'; $lblExtra.Location = New-Object System.Drawing.Point(12, 66); $lblExtra.Size = New-Object System.Drawing.Size(58, 20)
$gb.Controls.Add($lblExtra)
$txtExtra = New-Object System.Windows.Forms.TextBox
$txtExtra.Location = New-Object System.Drawing.Point(70, 63); $txtExtra.Size = New-Object System.Drawing.Size(820, 24)
$gb.Controls.Add($txtExtra)

$lblPort = New-Object System.Windows.Forms.Label
$lblPort.Text = 'port'; $lblPort.Location = New-Object System.Drawing.Point(12, 98); $lblPort.Size = New-Object System.Drawing.Size(34, 20)
$gb.Controls.Add($lblPort)
$txtPort = New-Object System.Windows.Forms.TextBox
$txtPort.Location = New-Object System.Drawing.Point(46, 95); $txtPort.Size = New-Object System.Drawing.Size(60, 24); $txtPort.Text = '8080'
$gb.Controls.Add($txtPort)

$btnStart = New-Object System.Windows.Forms.Button
$btnStart.Text = 'Start server'; $btnStart.Location = New-Object System.Drawing.Point(14, 262); $btnStart.Size = New-Object System.Drawing.Size(150, 34)
$btnStop = New-Object System.Windows.Forms.Button
$btnStop.Text = 'Stop'; $btnStop.Location = New-Object System.Drawing.Point(174, 262); $btnStop.Size = New-Object System.Drawing.Size(90, 34); $btnStop.Enabled = $false
$btnChat = New-Object System.Windows.Forms.Button
$btnChat.Text = 'Open chat'; $btnChat.Location = New-Object System.Drawing.Point(274, 262); $btnChat.Size = New-Object System.Drawing.Size(120, 34); $btnChat.Enabled = $false
$btnCopy = New-Object System.Windows.Forms.Button
$btnCopy.Text = 'Copy command'; $btnCopy.Location = New-Object System.Drawing.Point(404, 262); $btnCopy.Size = New-Object System.Drawing.Size(140, 34)
$form.Controls.AddRange(@($btnStart, $btnStop, $btnChat, $btnCopy))

$txtLog = New-Object System.Windows.Forms.TextBox
$txtLog.Location = New-Object System.Drawing.Point(14, 306)
$txtLog.Size = New-Object System.Drawing.Size(960, 420)
$txtLog.Multiline = $true; $txtLog.ScrollBars = 'Vertical'; $txtLog.ReadOnly = $true
$txtLog.Font = New-Object System.Drawing.Font('Consolas', 8)
$txtLog.BackColor = [System.Drawing.Color]::FromArgb(18, 18, 18)
$txtLog.ForeColor = [System.Drawing.Color]::Gainsboro
$form.Controls.Add($txtLog)

function Log($s) {
    $txtLog.AppendText(('{0}  {1}' -f (Get-Date -Format 'HH:mm:ss'), $s) + "`r`n")
    $txtLog.SelectionStart = $txtLog.Text.Length
    $txtLog.ScrollToCaret()
}

function RefreshModels {
    $cbModel.Items.Clear()
    $script:modelMap = @{}
    $models = Get-Models
    foreach ($m in $models) {
        $text = ('{0}   [{1:N1} GiB]' -f $m.Name, ($m.Length / 1GB))
        [void]$cbModel.Items.Add($text)
        $script:modelMap[$text] = $m.FullName
    }
    if ($cbModel.Items.Count -gt 0) {
        $pref = $null
        foreach ($pat in @('gemma-2b-it.*Q4_K_M', 'qwen4.*00001-of', 'gemma', 'Qwen4')) {
            $pref = $models | Where-Object { $_.Name -match $pat } | Select-Object -First 1
            if ($pref) { break }
        }
        if (-not $pref) { $pref = $models[0] }
        $cbModel.SelectedItem = ('{0}   [{1:N1} GiB]' -f $pref.Name, ($pref.Length / 1GB))
    }
    Log ('models found: ' + $models.Count)
}

function RuntimeInfo {
    $rt = $runtimes[$cbRuntime.SelectedIndex]
    $lblNote.Text = $rt.Note
    $txtNgl.Text = $rt.Ngl
    $txtFa.Text = $rt.Fa
    if (-not (Test-Path $rt.Exe)) { Log ('WARNING: exe missing: ' + $rt.Exe) }
}

function ApplyPreset {
    $p = $presets[$cbPreset.SelectedIndex]
    if ($p.Args.Count -eq 0) { return }
    $m = @{}
    for ($i = 0; $i -lt ($p.Args.Count - 1); $i += 2) { $m[$p.Args[$i]] = $p.Args[$i + 1] }
    if ($m.ContainsKey('-ncmoe')) { $txtNcmoe.Text = $m['-ncmoe'] }
    if ($m.ContainsKey('-c'))     { $txtCtx.Text = $m['-c'] }
    if ($m.ContainsKey('-ctk'))   { $txtCtk.Text = $m['-ctk'] }
    if ($m.ContainsKey('-ctv'))   { $txtCtv.Text = $m['-ctv'] }
    if ($m.ContainsKey('-lm'))    { $txtLm.Text = $m['-lm'] }
    if ($m.ContainsKey('-fa'))    { $txtFa.Text = $m['-fa'] }
    Log ('preset: ' + $p.Name)
}

function BuildArgs {
    $a = @()
    if (-not $cbModel.SelectedItem) { return $a }
    $a += @('-m', $script:modelMap[$cbModel.SelectedItem])
    if ($txtNgl.Text.Trim())   { $a += @('-ngl',   $txtNgl.Text.Trim()) }
    if ($txtCtx.Text.Trim())   { $a += @('-c',     $txtCtx.Text.Trim()) }
    if ($txtFa.Text.Trim())    { $a += @('-fa',    $txtFa.Text.Trim()) }
    if ($txtNcmoe.Text.Trim()) { $a += @('-ncmoe', $txtNcmoe.Text.Trim()) }
    if ($txtCtk.Text.Trim())   { $a += @('-ctk',   $txtCtk.Text.Trim()) }
    if ($txtCtv.Text.Trim())   { $a += @('-ctv',   $txtCtv.Text.Trim()) }
    if ($txtLm.Text.Trim())    { $a += @('-lm',    $txtLm.Text.Trim()) }
    $a += @('--ui', '--host', '127.0.0.1', '--port', $txtPort.Text.Trim())
    if ($txtExtra.Text.Trim()) { $a += ($txtExtra.Text.Trim() -split '\s+') }
    return $a
}

function StartServer {
    if (-not $cbModel.SelectedItem) { Log 'no model selected'; return }
    $rt = $runtimes[$cbRuntime.SelectedIndex]
    if (-not (Test-Path $rt.Exe)) { Log ('exe missing: ' + $rt.Exe); return }
    $script:port = [int]$txtPort.Text.Trim()
    $argv = BuildArgs

    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $rt.Exe
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    foreach ($k in $rt.Env.Keys) { if ($k -ne 'Prepend') { $psi.EnvironmentVariables[$k] = $rt.Env[$k] } }
    $psi.EnvironmentVariables['PATH'] = (($rt.Env.Prepend -join ';') + ';' + $env:PATH)
    foreach ($x in $argv) { $psi.ArgumentList.Add([string]$x) }

    Log ('start: ' + $rt.Exe)
    Log ('args : ' + ($argv -join ' '))
    try {
        $script:proc = [System.Diagnostics.Process]::Start($psi)
        $onOut = { param($s, $e) if ($e.Data) { $txtLog.AppendText($e.Data + "`r`n"); $txtLog.SelectionStart = $txtLog.Text.Length; $txtLog.ScrollToCaret() } }
        $script:proc.add_OutputDataReceived($onOut)
        $script:proc.add_ErrorDataReceived($onOut)
        $script:proc.BeginOutputReadLine()
        $script:proc.BeginErrorReadLine()
        $btnStop.Enabled = $true
        $btnChat.Enabled = $true
        $btnStart.Enabled = $false
    } catch {
        Log ('failed: ' + $_.Exception.Message)
    }
}

function StopServer {
    if ($script:proc -and -not $script:proc.HasExited) {
        try { $script:proc.Kill() } catch {}
        Log 'stopped'
    }
    $btnStop.Enabled = $false
    $btnChat.Enabled = $false
    $btnStart.Enabled = $true
}

$cbRuntime.add_SelectedIndexChanged({ RuntimeInfo })
$cbPreset.add_SelectedIndexChanged({ ApplyPreset })
$btnRescan.add_Click({ RefreshModels })
$btnStart.add_Click({ StartServer })
$btnStop.add_Click({ StopServer })
$btnChat.add_Click({ Start-Process ('http://127.0.0.1:' + $script:port + '/') })
$btnCopy.add_Click({
    $rt = $runtimes[$cbRuntime.SelectedIndex]
    $argv = BuildArgs
    $quoted = $argv | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }
    [System.Windows.Forms.Clipboard]::SetText('"' + $rt.Exe + '" ' + ($quoted -join ' '))
    Log 'command copied'
})
$form.add_FormClosing({ StopServer })

RefreshModels
RuntimeInfo

if ($selfTest) {
    'SELF TEST'
    'runtimes: ' + $runtimes.Count
    'models  : ' + $cbModel.Items.Count
    foreach ($i in 0, 2) { 'exe{0}    : {1} exists={2}' -f $i, $runtimes[$i].Exe, (Test-Path $runtimes[$i].Exe) }
    if ($cbModel.Items.Count -gt 0) { 'args    : ' + ((BuildArgs) -join ' ') }
    'selected: ' + $cbModel.SelectedItem
    exit 0
}

[void]$form.ShowDialog()
