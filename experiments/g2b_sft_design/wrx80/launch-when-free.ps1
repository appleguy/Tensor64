[CmdletBinding()]
param([switch]$CheckOnly)

$ErrorActionPreference = 'Stop'
$taskName = 't64-g2b-branch-when-free'
$ops = 'E:\Tensor64\g2b-admission\ops'
$pointerPath = 'E:\Tensor64\g2b-admission\LAUNCH-DRAFT.json'
$control = 'E:\Tensor64\tok-control-v1\ops'
$controlDone = Join-Path $control 'copy-results-compiled.done'
$controlFailed = Join-Path $control 'copy-results-compiled.failed'
$runnerDone = Join-Path $control 'runner-compiled.done'
$runnerFailed = Join-Path $control 'runner-compiled.failed'
$branch = 'E:\z-src\tensor64-g2b-canary\experiments\g2b_sft_design\wrx80\branch.ps1'
$venvScripts = 'T:\z-scratch\t64q1\torch_upgrade_20261020\venv\Scripts'
$log = 'E:\Tensor64\logs\g2b-branch-seed1996.log'
# Conservative reservation for all projected branch checkpoint generations,
# logs, and scratch. This is in addition to the mandatory 20 GiB E: floor.
$projectedWrites = 100GB
$minimumFree = 20GB + $projectedWrites

function Get-Inputs {
    if (-not (Test-Path -LiteralPath $control -PathType Container)) { throw 'Tokenizer control ops directory missing' }
    if (-not (Test-Path -LiteralPath (Join-Path $control 'runner-compiled.ps1') -PathType Leaf) -or
        -not (Test-Path -LiteralPath (Join-Path $control 'copy-results-compiled.ps1') -PathType Leaf)) {
        throw 'Tokenizer control chain scripts missing'
    }
    if (-not (Test-Path -LiteralPath $branch -PathType Leaf) -or
        -not (Test-Path -LiteralPath (Join-Path $venvScripts 'python.exe') -PathType Leaf)) {
        throw 'Compiled branch script or venv missing'
    }
    $p = Get-Content -Raw -LiteralPath $pointerPath | ConvertFrom-Json
    if ($p.path -isnot [string] -or $p.sha256 -isnot [string] -or
        $p.sha256 -cnotmatch '^[0-9a-f]{64}$') { throw 'Invalid draft pointer' }
    $full = [IO.Path]::GetFullPath($p.path)
    if (-not $full.StartsWith('E:\Tensor64\g2b-admission\', [StringComparison]::OrdinalIgnoreCase) -or
        -not (Test-Path -LiteralPath $full -PathType Leaf)) { throw 'Draft outside admission directory or missing' }
    $hash = (Get-FileHash -LiteralPath $full -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($hash -cne $p.sha256) { throw 'Draft SHA mismatch' }
    $disk = Get-CimInstance Win32_LogicalDisk -Filter "DeviceID='E:'"
    if ($null -eq $disk) { throw 'E: drive not found' }
    $free = [long]$disk.FreeSpace
    $nvidia = (Get-Command nvidia-smi.exe -ErrorAction Stop).Source
    $pids = @(& $nvidia --id=0 --query-compute-apps=pid --format=csv,noheader 2>&1)
    if ($LASTEXITCODE -ne 0) { throw "GPU0 query failed: $pids" }
    $pids = @($pids | ForEach-Object { "$_".Trim() } | Where-Object { $_ })
    if (@($pids | Where-Object { $_ -notmatch '^\d+$' }).Count) { throw "Unexpected GPU0 query output: $pids" }
    return [pscustomobject]@{ draft = $full; sha256 = $hash; free_bytes = $free; minimum_bytes = $minimumFree;
        space_ok = ($free -ge $minimumFree); gpu0_pids = $pids;
        control_done_path = $controlDone; control_failed_path = $controlFailed;
        control_done = (Test-Path -LiteralPath $controlDone); control_failed = (Test-Path -LiteralPath $controlFailed);
        runner_done = (Test-Path -LiteralPath $runnerDone); runner_failed = (Test-Path -LiteralPath $runnerFailed);
        venv_python = (Join-Path $venvScripts 'python.exe'); branch_script = $branch }
}

if ($CheckOnly) { Get-Inputs | ConvertTo-Json -Depth 5; exit 0 }

try {
    if (Test-Path -LiteralPath (Join-Path $ops 'launch-when-free.started')) { throw 'Branch gate already started; refusing duplicate launch' }
    while ($true) {
        $state = Get-Inputs
        # The copy-results job is the last control step; require its final
        # marker AND the runner marker to exclude stale or premature copies.
        $controlFinished = ($state.control_done -or $state.control_failed) -and ($state.runner_done -or $state.runner_failed)
        if ($controlFinished -and $state.space_ok -and $state.gpu0_pids.Count -eq 0) { break }
        Start-Sleep -Seconds 120
    }
    # Re-read and re-hash the pointer immediately before starting, so an atomic
    # v2 swap is honored. Do not create a started marker until every gate passes.
    $state = Get-Inputs
    if (-not $state.space_ok -or $state.gpu0_pids.Count -ne 0 -or
        -not (($state.control_done -or $state.control_failed) -and ($state.runner_done -or $state.runner_failed))) {
        throw 'Gate changed immediately before start'
    }
    $started = Join-Path $ops 'launch-when-free.started'
    $f = [IO.File]::Open($started, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::Read)
    try { $b = [Text.Encoding]::UTF8.GetBytes("$($state.draft)`n$($state.sha256)`n"); $f.Write($b, 0, $b.Length) } finally { $f.Dispose() }
    $env:PATH = "$venvScripts;$env:PATH"
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $global:LASTEXITCODE = 0
    & $branch -StageDir 'E:\Tensor64\g2b-prod-frozen' -RunRoot 'E:\Tensor64\g2b-runs-compiled' `
        -DraftBranch $state.draft -DraftSha $state.sha256 -Seed 1996 -Gpu 0 -Authorized *>> $log
    if (-not $? -or $LASTEXITCODE -ne 0) { throw "branch.ps1 failed with exit code $LASTEXITCODE" }
    [IO.File]::WriteAllText((Join-Path $ops 'launch-when-free.done'), "completed`n")
} catch {
    $_ | Out-String | Add-Content -LiteralPath (Join-Path $ops 'launch-when-free.failed') -Encoding utf8NoBOM
    throw
} finally {
    Unregister-ScheduledTask -TaskName $taskName -Confirm:$false -ErrorAction SilentlyContinue
}
