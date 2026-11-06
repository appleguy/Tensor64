param([ValidateSet('smoke','benchmark')][string]$Mode = 'smoke')
$ErrorActionPreference = 'Stop'
if ($PSVersionTable.PSVersion.Major -lt 7) { throw 'PowerShell 7 required' }
$root = 'E:\Tensor64\runs\t53-qat-benchmark'
$scratch = 'N:\AI_Agent_Runtime\tmp\t53-wake-triage'
$pwshExe = (Get-Process -Id $PID).Path
if (-not $pwshExe -or -not (Test-Path -LiteralPath $pwshExe) -or $pwshExe.Contains('"')) { throw 'Current native PowerShell executable is not usable' }
if ($Mode -eq 'benchmark') {
    $grant = Get-Content -Raw -LiteralPath (Join-Path $scratch 'execution-grant.json') | ConvertFrom-Json
    if ($grant.executionMode -ne 'full-ab' -or $grant.maxCombinedSeconds -ne 1200 -or [DateTimeOffset]::UtcNow -ge [DateTimeOffset]$grant.expiresUtc) { throw 'Fresh explicit full-pair grant required before detaching' }
    $statePath = Join-Path $root 'full-b8-supervisor-state.json'
    if (Test-Path -LiteralPath $statePath) {
        $prior = Get-Content -Raw -LiteralPath $statePath | ConvertFrom-Json
        if ($prior.state -eq 'running') { throw 'Prior full-pair supervisor reports running; inspect before launching' }
    }
    foreach ($name in @('run-full-ab-b8.ps1','supervise-full-b8.ps1')) { Copy-Item -LiteralPath (Join-Path $scratch $name) -Destination (Join-Path $root $name) }
    $planPath = Join-Path $root 'full-b8-detached-plan.json'
    $commandLine = '"' + $pwshExe + '" -NoLogo -NoProfile -NonInteractive -File E:\Tensor64\runs\t53-qat-benchmark\supervise-full-b8.ps1'
} else {
    Copy-Item -LiteralPath (Join-Path $scratch 'detached-smoke.ps1') -Destination (Join-Path $root 'detached-smoke.ps1')
    $planPath = Join-Path $root 'smoke-b8-detached-plan.json'
    $commandLine = '"' + $pwshExe + '" -NoLogo -NoProfile -NonInteractive -File E:\Tensor64\runs\t53-qat-benchmark\detached-smoke.ps1'
}
@{ownerSid=[Security.Principal.WindowsIdentity]::GetCurrent().User.Value;mode=$Mode;requestedUtc=[DateTimeOffset]::UtcNow.ToString('o')} | ConvertTo-Json | Set-Content -LiteralPath $planPath -Encoding utf8
$startup = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}
$created = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$commandLine;CurrentDirectory=$root;ProcessStartupInformation=$startup}
if ($created.ReturnValue -ne 0 -or -not $created.ProcessId) { throw ('Detached process creation failed: ' + $created.ReturnValue) }
@{mode=$Mode;pid=$created.ProcessId;startedUtc=[DateTimeOffset]::UtcNow.ToString('o');state='created';root=$root} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $scratch ($Mode + '-detached-launch.json')) -Encoding utf8
Write-Output ('Detached ' + $Mode + ' process created, PID ' + $created.ProcessId + '; creation is not proof of completed work.')
