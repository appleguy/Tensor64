$ErrorActionPreference = 'Stop'
$root = 'E:\Tensor64\runs\t53-qat-benchmark'
$plan = Get-Content -Raw -LiteralPath (Join-Path $root 'full-b8-detached-plan.json') | ConvertFrom-Json
if ([Security.Principal.WindowsIdentity]::GetCurrent().User.Value -ne $plan.ownerSid) { throw 'Detached process owner differs from authenticated launcher' }
$statePath = Join-Path $root 'full-b8-supervisor-state.json'
$startedUtc = [DateTimeOffset]::UtcNow
@{state='running';pid=$PID;startedUtc=$startedUtc.ToString('o');ownerVerified=$true} | ConvertTo-Json | Set-Content -LiteralPath $statePath -Encoding utf8
$failure = $null
try {
    & 'E:\Tensor64\runs\t53-qat-benchmark\run-full-ab-b8.ps1' 1> 'E:\Tensor64\runs\t53-qat-benchmark\full-b8-supervisor-stdout.txt' 2> 'E:\Tensor64\runs\t53-qat-benchmark\full-b8-supervisor-stderr.txt'
} catch {
    $failure = $_.ToString()
    $failure | Add-Content -LiteralPath (Join-Path $root 'full-b8-supervisor-stderr.txt') -Encoding utf8
} finally {
    @{state=$(if ($failure) {'failed'} else {'completed'});pid=$PID;startedUtc=$startedUtc.ToString('o');finishedUtc=[DateTimeOffset]::UtcNow.ToString('o');failure=$failure;ownerVerified=$true} | ConvertTo-Json | Set-Content -LiteralPath $statePath -Encoding utf8
}
if ($failure) { exit 1 }
