param(
    [string]$RepoRoot = 'F:\Tensor64',
    [string]$PythonPath = 'F:\Tensor64\tools\g2_venv\Scripts\python.exe',
    [string]$InteractiveUser = "$env:USERDOMAIN\$env:USERNAME",
    [string]$NRoot = 'N:\Tensor64-Data\g2\out\g2_root_a',
    [string]$NView = 'N:\Tensor64-Data\g2\out\g2_view_train\train_general.view_doc_ordinals.npy',
    [string]$FRoot = 'F:\Tensor64\g2\out\g2_root_a',
    [string]$NLinktest = 'N:\AI Agent Runtime\tmp\t64-data\linktest.bin',
    [int]$SequentialMiB = 256,
    [int]$OpsPerSize = 1000,
    [int]$ReplayReads = 100000,
    [int]$ReplayBatchSize = 1,
    [int]$Seed = 1996,
    [int]$WaitMinutes = 240
)

$ErrorActionPreference = 'Stop'
$probePath = Join-Path $RepoRoot 'experiments\t64_quality\prefetch\n_drive_probe.py'
$logsDir = 'F:\Tensor64\g2\logs'
if (-not (Test-Path -LiteralPath $PythonPath -PathType Leaf)) { throw "Python not found: $PythonPath" }
if (-not (Test-Path -LiteralPath $probePath -PathType Leaf)) { throw "Probe not found: $probePath" }
if ([string]::IsNullOrWhiteSpace($InteractiveUser)) { throw 'InteractiveUser is required.' }
New-Item -ItemType Directory -Force -Path $logsDir | Out-Null

$taskName = 'T64-NDriveProbe-' + [Guid]::NewGuid().ToString('N').Substring(0, 8)
$jsonPath = Join-Path $logsDir ($taskName + '.json')
$stdoutPath = Join-Path $logsDir ($taskName + '.stdout.log')
$stderrPath = Join-Path $logsDir ($taskName + '.stderr.log')
$batchPath = Join-Path $logsDir ($taskName + '.cmd')

$command = '"{0}" "{1}" --file "linktest_n={2}" --file "general_n={3}\general.bin" --file "general_f={4}\general.bin" --replay "general_n={3},{5}" --replay "general_f={4},{5}" --sequential-mib {6} --threads 1 4 8 --ops-per-size {7} --seed {8} --replay-reads {9} --replay-seq-len 256 --replay-batch-size {10} --output "{11}" > "{12}" 2> "{13}"' -f `
    $PythonPath, $probePath, $NLinktest, $NRoot, $FRoot, $NView, `
    $SequentialMiB, $OpsPerSize, $Seed, $ReplayReads, $ReplayBatchSize, `
    $jsonPath, $stdoutPath, $stderrPath
$batchText = "@echo off`r`nsetlocal`r`n$command`r`nexit /b %ERRORLEVEL%`r`n"
Set-Content -LiteralPath $batchPath -Value $batchText -Encoding ASCII

$scheduledAt = (Get-Date).AddMinutes(2)
$dateText = $scheduledAt.ToString('yyyy/MM/dd', [Globalization.CultureInfo]::InvariantCulture)
$timeText = $scheduledAt.ToString('HH:mm', [Globalization.CultureInfo]::InvariantCulture)
$taskAction = 'cmd.exe /d /c ""' + $batchPath + '""'
& schtasks.exe /Create /SC ONCE /SD $dateText /ST $timeText /IT /RU $InteractiveUser /TN $taskName /TR $taskAction /F
if ($LASTEXITCODE -ne 0) { throw "schtasks /create failed with exit code $LASTEXITCODE" }
& schtasks.exe /Run /TN $taskName
if ($LASTEXITCODE -ne 0) { throw "schtasks /run failed with exit code $LASTEXITCODE" }

$deadline = (Get-Date).AddMinutes($WaitMinutes)
while ((Get-Date) -lt $deadline) {
    if (Test-Path -LiteralPath $jsonPath -PathType Leaf) { break }
    Start-Sleep -Seconds 5
    $query = (& schtasks.exe /Query /TN $taskName /FO LIST /V 2>$null | Out-String)
    $resultMatch = [regex]::Match($query, '(?im)^Last Result:\s+(0x[0-9a-f]+)')
    $statusMatch = [regex]::Match($query, '(?im)^Status:\s+Ready')
    if ($resultMatch.Success -and $statusMatch.Success) {
        $lastResult = $resultMatch.Groups[1].Value
        if ($lastResult -ne '0x0' -and $lastResult -ne '0x41303') {
            throw "Probe task returned $lastResult. See $stderrPath"
        }
    }
}

if (-not (Test-Path -LiteralPath $jsonPath -PathType Leaf)) {
    throw "Timed out waiting for the interactive probe task '$taskName'. Task and logs remain in $logsDir"
}
$result = Get-Content -LiteralPath $jsonPath -Raw | ConvertFrom-Json
& schtasks.exe /Delete /TN $taskName /F | Out-Null
Write-Output "Probe result: $jsonPath"
Write-Output "stdout: $stdoutPath"
Write-Output "stderr: $stderrPath"
Write-Output "Interactive user: $InteractiveUser"
Write-Output "File cases: $($result.files.Count); replay cases: $($result.sampler_replays.Count)"
