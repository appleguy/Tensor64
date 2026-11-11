param(
    [string]$Stage,
    [string]$Revision,
    [string]$DispatchMode = 'static',
    [string]$OutputName,
    [int]$Steps = 150,
    [int]$ProfileStep = 78,
    [int]$ProfileSteps = 2
)

$ErrorActionPreference = 'Stop'
$runnerPath = 'E:\Tensor64\g2b-admission\graphbreak-bisect-runner.ps1'
if ([IO.Path]::GetFileName($PSCommandPath) -like 'wrxps-*.ps1') {
    Copy-Item -LiteralPath $PSCommandPath -Destination $runnerPath -Force
    return
}
if ([string]::IsNullOrWhiteSpace($Stage) -or [string]::IsNullOrWhiteSpace($Revision) -or
    [string]::IsNullOrWhiteSpace($OutputName)) {
    throw 'Stage, Revision and OutputName are required.'
}

$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '0'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'
$env:TORCH_LOGS = 'graph_breaks,recompiles'

$repo = 'E:\z-src\tensor64-g2b-canary'
$python = 'T:\z-scratch\t64q1\torch_upgrade_20261020\venv\Scripts\python.exe'
$checkpoint = 'E:\Tensor64\g2b-runs-compiled\seed-1996-main\final.pt'
$progress = 'E:\Tensor64\g2b-runs-compiled\seed-1996-main\progress.jsonl'
$p2Store = 'E:\Tensor64\g2b-prod-frozen\p2\general.sqlite'
$p2Sha = 'd2ae56fd739d1b77f9deafcce6c8c9517449f03af4320799394342fdfc250721'
$out = Join-Path 'E:\Tensor64\g2b-admission' $OutputName
$archive = Join-Path 'E:\Tensor64\g2b-admission\graphbreak-variant-archives' ($Stage + '.zip')
if (Test-Path $out) { throw "Output already exists: $out" }
if (-not (Test-Path $archive)) { throw "Source snapshot missing: $archive" }
New-Item -ItemType Directory -Force $out | Out-Null
$variantRoot = Join-Path $out 'variant-source'
New-Item -ItemType Directory -Force $variantRoot | Out-Null
$savedArchive = Join-Path $out 'source-snapshot.zip'
Copy-Item -LiteralPath $archive -Destination $savedArchive
Expand-Archive -LiteralPath $savedArchive -DestinationPath $variantRoot

$env:PYTHONPATH = "$variantRoot;$repo"
$diag = Join-Path $repo 'experiments\g2b_sft_design\wrx80\graphbreak_diag.py'
$argv = @($diag, '--checkpoint', $checkpoint, '--out', $out, '--progress', $progress,
    '--p2-store', $p2Store, '--p2-sha', $p2Sha, '--steps', $Steps.ToString(), '--batch-size', '16',
    '--seq-len', '256', '--grad-accum', '32', '--seed', '1996', '--warmup-steps', '20',
    '--profile-step', $ProfileStep.ToString(), '--profile-steps', $ProfileSteps.ToString(),
    '--moe-dispatch', $DispatchMode)
$psi = [Diagnostics.ProcessStartInfo]::new($python)
$psi.WorkingDirectory = $repo
$psi.UseShellExecute = $false
$psi.RedirectStandardOutput = $true
$psi.RedirectStandardError = $true
foreach ($arg in $argv) { $psi.ArgumentList.Add($arg) }
$proc = [Diagnostics.Process]::Start($psi)
$stdout = $proc.StandardOutput.ReadToEndAsync()
$stderr = $proc.StandardError.ReadToEndAsync()
if (-not $proc.WaitForExit(1200000)) {
    $proc.Kill($true)
    $proc.WaitForExit()
    [IO.File]::WriteAllText((Join-Path $out 'trainer.log'), $stdout.GetAwaiter().GetResult())
    [IO.File]::WriteAllText((Join-Path $out 'dynamo.log'), $stderr.GetAwaiter().GetResult())
    throw '150-step job exceeded the 20-minute cap; compile and warmup match every variant.'
}
$proc.WaitForExit()
[IO.File]::WriteAllText((Join-Path $out 'trainer.log'), $stdout.GetAwaiter().GetResult())
[IO.File]::WriteAllText((Join-Path $out 'dynamo.log'), $stderr.GetAwaiter().GetResult())
if ($proc.ExitCode -ne 0) { throw "Diagnostic trainer failed: $($proc.ExitCode)" }

$summaryPath = Join-Path $out 'profiler-summary.json'
$summary = Get-Content -Raw $summaryPath | ConvertFrom-Json
$summary | Add-Member -NotePropertyName source_revision -NotePropertyValue $Revision -Force
$summary | Add-Member -NotePropertyName source_stage -NotePropertyValue $Stage -Force
$summary | Add-Member -NotePropertyName training_log -NotePropertyValue (Join-Path $out 'training.log') -Force
$summary | ConvertTo-Json -Depth 12 | Set-Content -Encoding utf8NoBOM (Join-Path $out 'summary.json')
$training = Get-Content -Raw (Join-Path $out 'training.log') | ConvertFrom-Json
Write-Host ("{0}: stage={1} rev={2} dispatch={3} tok_s={4:N1} graph_breaks={5}" -f
    $OutputName, $Stage, $Revision, $DispatchMode, $training.tok_s, $summary.graph_break_count)
