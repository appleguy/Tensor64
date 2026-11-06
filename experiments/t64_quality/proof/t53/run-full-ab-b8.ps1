$ErrorActionPreference = 'Stop'
if ($PSVersionTable.PSVersion.Major -lt 7) { throw 'PowerShell 7 required' }
$pythonExe = 'T:\z-scratch\t64q1\torch_upgrade_20261020\venv\Scripts\python.exe'
$sourceRoot = 'E:\Tensor64\runs\t53-qat-benchmark\source-2700813f'
$resultRoot = 'E:\Tensor64\runs\t53-qat-benchmark'
$expectedGrant = Get-Content -Raw -LiteralPath 'N:\AI_Agent_Runtime\tmp\t53-wake-triage\execution-grant.json' | ConvertFrom-Json
$gpuUuid = $expectedGrant.gpuUuid
$leasePath = 'N:\AI_Agent_Runtime\state\wrx80\gpu-lease.tsv'
$leaseToken = $expectedGrant.token
$leaseHolder = $expectedGrant.holder
# ConvertFrom-Json returns an ISO timestamp as DateTime. Preserve its UTC kind
# and fractional ticks rather than coercing it through culture-dependent text.
$grantExpiry = [DateTimeOffset]$expectedGrant.expiresUtc
if (-not $gpuUuid -or -not $leaseToken -or $leaseHolder -notlike 'T-53/*' -or -not $expectedGrant.sourceComment -or $expectedGrant.recipe -ne 'B8-S256-A64' -or $expectedGrant.executionMode -ne 'full-ab' -or $expectedGrant.maxCombinedSeconds -ne 1200) { throw 'Explicit T-53 full-pair 1200-second B8 grant required' }
New-Item -ItemType Directory -Path $sourceRoot -Force | Out-Null
Copy-Item -LiteralPath 'N:\AI_Agent_Runtime\tmp\t53-wake-triage\source-2700813f.tar' -Destination (Join-Path $resultRoot 'source-2700813f.tar')
& tar -xf (Join-Path $resultRoot 'source-2700813f.tar') -C $sourceRoot
if ($LASTEXITCODE -ne 0) { throw 'Source snapshot extraction failed' }
$outputDir = Join-Path $resultRoot ('full-ab-b8-' + [DateTimeOffset]::UtcNow.ToString('yyyyMMddTHHmmssZ'))
New-Item -ItemType Directory -Path $outputDir | Out-Null
@{ source = '2700813f+harness-8e8341df'; outputDir = $outputDir; state = 'starting'; evidenceClass = 'HOST / UNCLEAN'; gpu = 'GPU0 RTX4090' } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $resultRoot 'active-run.json') -Encoding utf8
$env:CUDA_VISIBLE_DEVICES = $gpuUuid
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPATH = $sourceRoot
$env:OMP_NUM_THREADS = '8'
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:False'
$env:TORCHINDUCTOR_CACHE_DIR = 'E:\Tensor64\cache\t53-inductor'
$env:TRITON_CACHE_DIR = 'E:\Tensor64\cache\t53-triton'
$env:TEMP = 'E:\Tensor64\runs\t53-qat-benchmark\tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Path $env:TEMP -Force | Out-Null
$stopwatch = [Diagnostics.Stopwatch]::StartNew()
$budgetSeconds = 1195
$currentChild = $null
$failure = $null
function Assert-Admission {
    $rows = @(Import-Csv -LiteralPath $leasePath -Delimiter "`t" | Where-Object gpu -eq '0')
    @{checkedUtc=[DateTimeOffset]::UtcNow.ToString('o'); grant=$expectedGrant; leaseRows=$rows} | ConvertTo-Json -Depth 5 | Add-Content -LiteralPath (Join-Path $outputDir 'grant-preflight.jsonl') -Encoding utf8
    if ($rows.Count -ne 1 -or $rows[0].holder -ne $leaseHolder -or -not $rows[0].notes.Contains($leaseToken)) { throw 'Lease ownership changed' }
    if ($rows[0].notes -notmatch 'expiry ([^;]+)') { throw 'Explicit lease-row expiry required for B8 grant' }
    $leaseExpiry = [DateTimeOffset]::Parse($Matches[1])
    if ($leaseExpiry -ne $grantExpiry) { throw ('Lease and recorded grant expiry disagree: row=' + $leaseExpiry.ToString('o') + '; grant=' + $grantExpiry.ToString('o')) }
    $script:currentExpiry = $leaseExpiry
    if ([DateTimeOffset]::UtcNow -ge $leaseExpiry) { throw 'Lease expired' }
    $gpu = & nvidia-smi -i $gpuUuid --query-gpu=index,uuid,name,memory.used,memory.free,utilization.gpu,temperature.gpu --format=csv,noheader,nounits
    if ($LASTEXITCODE -ne 0) { throw 'GPU check failed' }
    @{checkedUtc=[DateTimeOffset]::UtcNow.ToString('o');gpu=@($gpu)} | ConvertTo-Json -Depth 3 | Add-Content -LiteralPath (Join-Path $outputDir 'gpu-readiness.jsonl') -Encoding utf8
    $gpuRows = @($gpu | ConvertFrom-Csv -Header index,uuid,name,used,free,util,temp)
    if ($gpuRows.Count -ne 1 -or $gpuRows[0].uuid.Trim() -ne $gpuUuid -or [int]$gpuRows[0].used -ne 0 -or [int]$gpuRows[0].util -ne 0) { throw 'GPU0 is not idle and clear' }
    $apps = & nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader,nounits
    if ($LASTEXITCODE -ne 0) { throw 'Process ownership check failed' }
    if (@($apps | Where-Object { $_.StartsWith($gpuUuid + ',') }).Count -ne 0) { throw 'GPU0 occupied' }
    $os = Get-CimInstance Win32_OperatingSystem
    if ($os.FreePhysicalMemory / 1MB -lt 32 -or (Get-PSDrive E).Free / 1GB -lt 20) { throw 'Host reserve check failed' }
    if (Test-Path -LiteralPath 'E:\Tensor64\runs\PAUSE_ALL') { throw 'Training pause present' }
    @{ checkedUtc = [DateTimeOffset]::UtcNow.ToString('o'); leaseHolder = $rows[0].holder; expiresUtc = $leaseExpiry.ToString('o'); expirySourceComment = $expectedGrant.sourceComment; gpu = $gpu; computeApps = @($apps); hostFreeGiB = [math]::Round($os.FreePhysicalMemory / 1MB,1) } | ConvertTo-Json -Depth 4 | Add-Content -LiteralPath (Join-Path $outputDir 'admission.jsonl') -Encoding utf8
}
try {
    $probePlan = Get-Content -Raw -LiteralPath 'N:\AI_Agent_Runtime\tmp\t53-wake-triage\b8-probe-summary.json' | ConvertFrom-Json
    if ($probePlan.recipe -ne 'B8-S256-A64' -or $probePlan.active.source -ne '2700813f+harness-8e8341df' -or -not [double]::IsFinite($probePlan.projectedFullPairSeconds) -or $probePlan.projectedFullPairSeconds -le 0 -or $probePlan.projectedFullPairSeconds -gt $budgetSeconds - 10) { throw 'Saved projection does not fit the explicitly granted full-pair budget' }
    $probePlan | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $outputDir 'planning-probes.json') -Encoding utf8
    $arms = @(
        @{name='A-fp32';scale='fp32';warmup=3;steps=50;probe=$false},
        @{name='B-q15-helper';scale='q15';warmup=3;steps=50;probe=$false}
    )
    foreach ($arm in $arms) {
        # A fixed settling interval permits the just-exited process to unload;
        # admission still requires the same idle memory/utilization values.
        Start-Sleep -Seconds 3
        Assert-Admission
        $remaining = [math]::Min($budgetSeconds - $stopwatch.Elapsed.TotalSeconds, ($script:currentExpiry - [DateTimeOffset]::UtcNow).TotalSeconds - 5)
        if ($remaining -lt 30) { throw 'Insufficient remaining GPU budget' }
        if ($arm.name -eq 'A-fp32' -and $probePlan.projectedFullPairSeconds -gt $remaining) { throw 'Saved full-pair projection exceeds remaining grant time' }
        $armName = $arm.name
        $argList = @('experiments/t64_quality/bench_step.py','--arch-file','experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json','--device','cuda:0','--batch-size','8','--seq-len','256','--grad-accum','64','--seed','1996','--warmup',[string]$arm.warmup,'--steps',[string]$arm.steps,'--qat','--flags','qat_fast','--compile','off','--qat-scale',$arm.scale,'--out',(Join-Path $outputDir ($armName + '.json')),'--samples-jsonl',(Join-Path $outputDir ($armName + '.jsonl')))
        @{ arm=$armName; python=$pythonExe; source='2700813f+harness-8e8341df'; args=$argList; allocator=$env:PYTORCH_CUDA_ALLOC_CONF; ompThreads=$env:OMP_NUM_THREADS; probe=$arm.probe; recipe='B8-S256-A64'; startedUtc=[DateTimeOffset]::UtcNow.ToString('o') } | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $outputDir ($armName + '-launch.json')) -Encoding utf8
        $psi = [Diagnostics.ProcessStartInfo]::new()
        $psi.FileName = $pythonExe
        $psi.WorkingDirectory = $sourceRoot
        $psi.UseShellExecute = $false
        $psi.RedirectStandardOutput = $true
        $psi.RedirectStandardError = $true
        foreach ($arg in $argList) { $psi.ArgumentList.Add($arg) }
        $currentChild = [Diagnostics.Process]::new()
        $currentChild.StartInfo = $psi
        if (-not $currentChild.Start()) { throw 'Could not start benchmark' }
        $stdoutTask = $currentChild.StandardOutput.ReadToEndAsync()
        $stderrTask = $currentChild.StandardError.ReadToEndAsync()
        Write-Output ("Started " + $armName + ' PID ' + $currentChild.Id)
        if (-not $currentChild.WaitForExit([int]($remaining * 1000))) {
            $currentChild.Kill($true)
            $currentChild.WaitForExit()
            [IO.File]::WriteAllText((Join-Path $outputDir ($armName + '-stdout.txt')), $stdoutTask.GetAwaiter().GetResult())
            [IO.File]::WriteAllText((Join-Path $outputDir ($armName + '-stderr.txt')), $stderrTask.GetAwaiter().GetResult())
            throw 'Combined benchmark GPU-time budget exhausted; owned benchmark stopped'
        }
        [IO.File]::WriteAllText((Join-Path $outputDir ($armName + '-stdout.txt')), $stdoutTask.GetAwaiter().GetResult())
        [IO.File]::WriteAllText((Join-Path $outputDir ($armName + '-stderr.txt')), $stderrTask.GetAwaiter().GetResult())
        if ($currentChild.ExitCode -ne 0) { throw ("Benchmark " + $armName + ' failed with exit ' + $currentChild.ExitCode) }
        $receipt = Get-Content -Raw -LiteralPath (Join-Path $outputDir ($armName + '.json')) | ConvertFrom-Json
        if ($receipt.timed_steps -ne $arm.steps -or @($receipt.step_times_ms).Count -ne $arm.steps -or -not [double]::IsFinite($receipt.median_step_ms) -or $receipt.median_step_ms -le 0) { throw 'Incomplete benchmark receipt' }
        Write-Output ("Completed " + $armName + ' median_ms=' + $receipt.median_step_ms)
        $currentChild = $null
    }
} catch {
    $failure = $_.ToString()
    $failure | Set-Content -LiteralPath (Join-Path $outputDir 'failure.txt') -Encoding utf8
} finally {
    if ($null -ne $currentChild -and -not $currentChild.HasExited) { $currentChild.Kill($true); $currentChild.WaitForExit() }
    $finalApps = & nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader,nounits
    if ($LASTEXITCODE -ne 0 -or @($finalApps | Where-Object { $_.StartsWith($gpuUuid + ',') }).Count -ne 0) { throw 'GPU0 not proven clear; retaining lease' }
    $leaseRows = @(Import-Csv -LiteralPath $leasePath -Delimiter "`t")
    $releaseRow = @($leaseRows | Where-Object gpu -eq '0')
    if ($releaseRow.Count -ne 1 -or $releaseRow[0].holder -ne $leaseHolder -or -not $releaseRow[0].notes.Contains($leaseToken)) { throw 'Lease changed; cannot release another holder' }
    $releaseRow[0].holder = 'free'
    $releaseRow[0].purpose = ''
    $releaseRow[0].since_utc = [DateTimeOffset]::UtcNow.ToString('o')
    $releaseRow[0].notes = 'T-53 released after full B8 matched QAT benchmark completion or failure; token ' + $leaseToken + '; GPU0 verified clear; receipt ' + $outputDir
    $leaseRows | Export-Csv -LiteralPath $leasePath -Delimiter "`t" -NoTypeInformation -Encoding utf8
    @{source='2700813f+harness-8e8341df'; outputDir=$outputDir; state=$(if ($failure) {'failed'} else {'completed'}); elapsedSeconds=$stopwatch.Elapsed.TotalSeconds; leaseReleased=$true; failure=$failure; evidenceClass='HOST / UNCLEAN'} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $resultRoot 'active-run.json') -Encoding utf8
    Write-Output ('Lease released; receipts: ' + $outputDir)
}
if ($failure) { throw $failure }
