# GPU0_QUEUE_NEED_BYTES=4294967296
$ErrorActionPreference='Stop'
$env:CUDA_DEVICE_ORDER='PCI_BUS_ID'; $env:CUDA_VISIBLE_DEVICES='0'; $env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONPATH='E:\z-src\tensor64-g2b-canary'
$env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; $env:TORCH_LOGS='graph_breaks,recompiles'
$repo='E:\z-src\tensor64-g2b-canary'
$python='T:\z-scratch\t64q1\torch_upgrade_20261020\venv\Scripts\python.exe'
$source='E:\Tensor64\g2b-runs-compiled\seed-1996-main\final.pt'
$out='E:\Tensor64\g2b-admission\graphbreak-diag-seed1996-117'
$old='E:\Tensor64\g2b-admission\graphbreak-source-backup'
$fixed='E:\Tensor64\g2b-admission\graphbreak-fixed-source'
$rel=@('experiments\t64_quality\t64cs_hybrid.py','experiments\t64_quality\moe_lookahead.py','experiments\t64_quality\engram_v2.py')
if(Test-Path $out){throw "Diagnostic output already exists: $out"}
New-Item -ItemType Directory -Force $out | Out-Null
$checkpoint=Join-Path $out 'final.pt'
Copy-Item -LiteralPath $source -Destination $checkpoint
$swapped=$false
try {
    $swapped=$true
    foreach($r in $rel){
        $live=Join-Path $repo $r; $saved=Join-Path $fixed $r; $prior=Join-Path $old $r
        if(-not (Test-Path $prior)){throw "Missing original source backup: $prior"}
        New-Item -ItemType Directory -Force (Split-Path $saved) | Out-Null
        Copy-Item -LiteralPath $live -Destination $saved -Force
        Copy-Item -LiteralPath $prior -Destination $live -Force
    }
    Set-Location $repo
    $argv=@((Join-Path $repo 'experiments\g2b_sft_design\wrx80\graphbreak_diag.py'),'--checkpoint',$checkpoint,
        '--out',$out,'--progress','E:\Tensor64\g2b-runs-compiled\seed-1996-main\progress.jsonl',
        '--p2-store','E:\Tensor64\g2b-prod-frozen\p2\general.sqlite',
        '--p2-sha','d2ae56fd739d1b77f9deafcce6c8c9517449f03af4320799394342fdfc250721',
        '--steps','300','--batch-size','16','--seq-len','256','--grad-accum','32',
        '--profile-step','120','--profile-steps','2')
    $psi=[Diagnostics.ProcessStartInfo]::new($python); $psi.WorkingDirectory=$repo; $psi.UseShellExecute=$false
    $psi.RedirectStandardOutput=$true; $psi.RedirectStandardError=$true
    foreach($arg in $argv){$psi.ArgumentList.Add($arg)}
    $proc=[Diagnostics.Process]::Start($psi)
    $stdout=$proc.StandardOutput.ReadToEndAsync(); $stderr=$proc.StandardError.ReadToEndAsync()
    if(-not $proc.WaitForExit(900000)){
        $proc.Kill($true); $proc.WaitForExit()
        [IO.File]::WriteAllText((Join-Path $out 'trainer.log'),$stdout.GetAwaiter().GetResult())
        [IO.File]::WriteAllText((Join-Path $out 'dynamo.log'),$stderr.GetAwaiter().GetResult())
        throw 'Job 117 exceeded the 15 minute wall cap; retry profiles 2 optimizer steps to limit trace size.'
    }
    $proc.WaitForExit()
    [IO.File]::WriteAllText((Join-Path $out 'trainer.log'),$stdout.GetAwaiter().GetResult())
    [IO.File]::WriteAllText((Join-Path $out 'dynamo.log'),$stderr.GetAwaiter().GetResult())
    if($proc.ExitCode -ne 0){throw "Diagnostic trainer failed: $($proc.ExitCode)"}
    $summary=Get-Content -Raw (Join-Path $out 'profiler-summary.json') | ConvertFrom-Json
    $summary | Add-Member -NotePropertyName dynamo_log -NotePropertyValue (Join-Path $out 'dynamo.log') -Force
    $summary | ConvertTo-Json -Depth 12 | Set-Content -Encoding utf8NoBOM (Join-Path $out 'summary.json')
} finally {
    if($swapped){foreach($r in $rel){$saved=Join-Path $fixed $r;if(Test-Path $saved){Copy-Item -LiteralPath $saved -Destination (Join-Path $repo $r) -Force}}}
}
exit 0
