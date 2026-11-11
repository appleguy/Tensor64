# GPU0_QUEUE_NEED_BYTES=4294967296
$ErrorActionPreference = 'Stop'
if ([IO.Path]::GetFileName($PSCommandPath) -like 'wrxps-*.ps1') {
    $queue = 'E:\Tensor64\gpu0-queue\pending'
    $target = Join-Path $queue '158-graphbreak-default-300.ps1'
    if (Test-Path $target) { throw "Queue job already exists: $target" }
    $temporary = $target + '.tmp'
    Copy-Item -LiteralPath $PSCommandPath -Destination $temporary
    Move-Item -LiteralPath $temporary -Destination $target
    Write-Host 'Queued 158-graphbreak-default-300.ps1'
    return
}
& 'E:\Tensor64\g2b-admission\graphbreak-bisect-runner.ps1' -Stage stage3 -Revision 6cbea044 -DispatchMode static -OutputName 'graphbreak-default-300-158' -Steps 300 -ProfileStep 120 -ProfileSteps 2
