$ErrorActionPreference = 'Stop'
if ($PSVersionTable.PSVersion.Major -lt 7) { throw 'PowerShell 7 required' }
$scratch = 'N:\AI_Agent_Runtime\tmp\t53-wake-triage'
$root = 'E:\Tensor64\runs\t53-qat-benchmark'
$leasePath = 'N:\AI_Agent_Runtime\state\wrx80\gpu-lease.tsv'
$grant = Get-Content -Raw -LiteralPath (Join-Path $scratch 'execution-grant.json') | ConvertFrom-Json
$slot = Get-Content -Raw -LiteralPath (Join-Path $scratch 'q15-qualified-slot.json') | ConvertFrom-Json
$bundle = Get-Content -Raw -LiteralPath (Join-Path $scratch 'q15-candidate-bundle.json') | ConvertFrom-Json
$integration = Get-Content -Raw -LiteralPath (Join-Path $scratch 'q15-integration-bundle.json') | ConvertFrom-Json
$uuid = 'GPU-2032d9d2-0a99-8395-db50-f6351549c1e2'
$expiry = [DateTimeOffset]$grant.expiresUtc
$started = [DateTimeOffset]$slot.startedUtc
$output = Join-Path $root ('C-q15-triton-b8-' + [DateTimeOffset]::UtcNow.ToString('yyyyMMddTHHmmssZ'))
$source = Join-Path $output 'source'
New-Item -ItemType Directory -Path $source -Force | Out-Null
$child = $null
$failure = $null
$released = $false
try {
    if ($grant.gpuUuid -ne $uuid -or $grant.holder -ne 'T-53/t54-q15-bench' -or -not $grant.token -or $grant.executionMode -ne 'q15-qualification-c' -or $grant.recipe -ne 'B8-S256-A64' -or $grant.maxCombinedSeconds -ne 1200) { throw 'Explicit qualification/C grant required' }
    if (-not $slot.qualified -or $slot.leaseReleased -or $slot.token -ne $grant.token -or $slot.holder -ne $grant.holder) { throw 'Qualified held slot must match grant' }
    $qualification = Get-Content -Raw -LiteralPath (Join-Path $slot.outputDir 'qualification.json') | ConvertFrom-Json
    if (-not $qualification.success -or @($qualification.cases).Count -ne 116 -or $qualification.device -ne 'cuda:0' -or $qualification.fixture_state_hash -ne $integration.fixtureStateHash) { throw 'Full CUDA qualification required' }
    foreach ($pair in @(@{name='source-2700813f.tar';hash=$integration.baselineSha256},@{name='q15-candidate-overlay.tar';hash=$bundle.overlaySha256},@{name='q15-integration-overlay.tar';hash=$integration.overlaySha256})) {
        $archive = Join-Path $scratch $pair.name
        if (-not $pair.hash -or (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant() -ne $pair.hash) { throw ('Archive hash mismatch: ' + $pair.name) }
        & tar -xf $archive -C $source
        if ($LASTEXITCODE -ne 0) { throw ('Archive extraction failed: ' + $pair.name) }
    }
    $rows = @(Import-Csv -LiteralPath $leasePath -Delimiter "`t" | Where-Object gpu -eq '0')
    $gpu = & nvidia-smi -i $uuid --query-gpu=index,uuid,memory.used,memory.free,utilization.gpu,temperature.gpu --format=csv,noheader,nounits
    if ($LASTEXITCODE -ne 0) { throw 'GPU snapshot failed' }
    $apps = & nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader,nounits
    if ($LASTEXITCODE -ne 0) { throw 'Process snapshot failed' }
    $os = Get-CimInstance Win32_OperatingSystem
    @{grant=$grant;slot=$slot;bundle=$bundle;integration=$integration;rows=$rows;gpu=@($gpu);apps=@($apps);hostFreeGiB=($os.FreePhysicalMemory / 1MB);checkedUtc=[DateTimeOffset]::UtcNow.ToString('o')} | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $output 'admission.json') -Encoding utf8
    if ($rows.Count -ne 1 -or $rows[0].holder -ne $grant.holder -or -not $rows[0].notes.Contains($grant.token) -or $rows[0].notes -notmatch 'expiry ([^;]+)') { throw 'Canonical ownership/expiry absent' }
    if ([DateTimeOffset]::Parse($Matches[1]) -ne $expiry) { throw 'Grant expiry mismatch' }
    $device = @($gpu | ConvertFrom-Csv -Header index,uuid,used,free,util,temp)
    if ($device.Count -ne 1 -or $device[0].uuid.Trim() -ne $uuid -or [int]$device[0].used -ne 0 -or [int]$device[0].util -ne 0 -or @($apps | Where-Object { $_.StartsWith($uuid + ',') }).Count) { throw 'GPU0 not idle and clear' }
    if ($os.FreePhysicalMemory / 1MB -lt 32 -or (Get-PSDrive E).Free / 1GB -lt 20 -or (Test-Path -LiteralPath 'E:\Tensor64\runs\PAUSE_ALL')) { throw 'Host readiness failed' }
    $remaining = [math]::Min(1195 - ([DateTimeOffset]::UtcNow - $started).TotalSeconds, ($expiry - [DateTimeOffset]::UtcNow).TotalSeconds - 5)
    if ($remaining -lt 550) { throw ('Insufficient C budget: ' + $remaining) }
    $env:CUDA_VISIBLE_DEVICES = $uuid
    $env:PYTHONPATH = $source
    $env:PYTHONUNBUFFERED = '1'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:OMP_NUM_THREADS = '8'
    $env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:False'
    $env:TRITON_CACHE_DIR = 'E:\Tensor64\cache\t53-triton'
    $env:TORCHINDUCTOR_CACHE_DIR = 'E:\Tensor64\cache\t53-inductor'
    $env:TEMP = Join-Path $root 'tmp'
    $env:TMP = $env:TEMP
    $argList = @('experiments/t64_quality/bench_step.py','--arch-file','experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json','--device','cuda:0','--batch-size','8','--seq-len','256','--grad-accum','64','--seed','1996','--warmup','3','--steps','50','--qat','--flags','qat_fast','--compile','off','--qat-scale','q15','--out',(Join-Path $output 'C-q15-triton.json'),'--samples-jsonl',(Join-Path $output 'C-q15-triton.jsonl'))
    @{arm='C-q15-triton';args=$argList;integration=$integration;candidate=$bundle;source='2700813f+harness-8e8341df+qualified-210b73b7+integration-07e663ba';recipe='B8-S256-A64';allocator=$env:PYTORCH_CUDA_ALLOC_CONF;ompThreads=8;combinedStartedUtc=$started.ToString('o');startedUtc=[DateTimeOffset]::UtcNow.ToString('o');remainingSeconds=$remaining} | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $output 'launch.json') -Encoding utf8
    $psi = [Diagnostics.ProcessStartInfo]::new()
    $psi.FileName = 'T:\z-scratch\t64q1\torch_upgrade_20261020\venv\Scripts\python.exe'
    $psi.WorkingDirectory = $source
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    foreach ($arg in $argList) { $psi.ArgumentList.Add($arg) }
    $child = [Diagnostics.Process]::new()
    $child.StartInfo = $psi
    if (-not $child.Start()) { throw 'Arm C process did not start' }
    $stdout = $child.StandardOutput.ReadToEndAsync()
    $stderr = $child.StandardError.ReadToEndAsync()
    Write-Output ('Arm C started; owned PID ' + $child.Id + '; output ' + $output)
    $exited = $child.WaitForExit([int]([math]::Min($remaining,595) * 1000))
    if (-not $exited) { $child.Kill($true); $child.WaitForExit() }
    [IO.File]::WriteAllText((Join-Path $output 'stdout.txt'),$stdout.GetAwaiter().GetResult())
    [IO.File]::WriteAllText((Join-Path $output 'stderr.txt'),$stderr.GetAwaiter().GetResult())
    if (-not $exited) { throw 'Arm C bounded execution expired; owned process stopped' }
    if ($child.ExitCode -ne 0) { throw ('Arm C failed with exit ' + $child.ExitCode) }
    $receipt = Get-Content -Raw -LiteralPath (Join-Path $output 'C-q15-triton.json') | ConvertFrom-Json
    $samples = @($receipt.step_times_ms | Sort-Object)
    if ($receipt.timed_steps -ne 50 -or $samples.Count -ne 50 -or @($samples | Where-Object { -not [double]::IsFinite($_) -or $_ -le 0 }).Count) { throw 'Incomplete C timing receipt' }
    $median = ([double]$samples[24] + [double]$samples[25]) / 2
    Write-Output ('Arm C complete; median_ms=' + $median)
} catch {
    $failure = $_.ToString()
    $failure | Set-Content -LiteralPath (Join-Path $output 'failure.txt') -Encoding utf8
} finally {
    if ($null -ne $child -and -not $child.HasExited) { $child.Kill($true); $child.WaitForExit() }
    $apps = & nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader,nounits
    if ($LASTEXITCODE -ne 0 -or @($apps | Where-Object { $_.StartsWith($uuid + ',') }).Count) { throw 'GPU0 not proven clear; retaining lease' }
    $all = @(Import-Csv -LiteralPath $leasePath -Delimiter "`t")
    $row = @($all | Where-Object gpu -eq '0')
    if ($row.Count -ne 1 -or $row[0].holder -ne $grant.holder -or -not $row[0].notes.Contains($grant.token)) { throw 'Lease changed; cannot release another holder' }
    $row[0].holder = 'free'
    $row[0].purpose = ''
    $row[0].since_utc = [DateTimeOffset]::UtcNow.ToString('o')
    $row[0].notes = 'T-53 released after Q15 qualification/C; token ' + $grant.token + '; GPU0 clear; receipt ' + $output
    $all | Export-Csv -LiteralPath $leasePath -Delimiter "`t" -NoTypeInformation -Encoding utf8
    $verify = @(Import-Csv -LiteralPath $leasePath -Delimiter "`t" | Where-Object gpu -eq '0')
    if ($verify.Count -ne 1 -or $verify[0].holder -ne 'free' -or -not $verify[0].notes.Contains($grant.token)) { throw 'Release readback failed' }
    $released = $true
    $completion = @{outputDir=$output;success=(-not $failure);failure=$failure;leaseReleased=$released;combinedElapsedSeconds=([DateTimeOffset]::UtcNow - $started).TotalSeconds;completedUtc=[DateTimeOffset]::UtcNow.ToString('o');gpuApps=@($apps);holder=$verify[0].holder;token=$grant.token;medianMs=$median;evidenceClass='HOST / UNCLEAN'}
    $json = $completion | ConvertTo-Json -Depth 5
    [IO.File]::WriteAllText((Join-Path $output 'completion.json'),$json,[Text.UTF8Encoding]::new($false))
    $temporary = Join-Path $scratch ('C-completion-' + [Guid]::NewGuid().ToString('N') + '.json')
    [IO.File]::WriteAllText($temporary,$json,[Text.UTF8Encoding]::new($false))
    Move-Item -LiteralPath $temporary -Destination (Join-Path $scratch 'C-completion.json') -Force
    $check = Get-Content -Raw -LiteralPath (Join-Path $scratch 'C-completion.json') | ConvertFrom-Json
    if (-not $check.leaseReleased -or $check.outputDir -ne $output) { throw 'Completion cursor readback failed' }
    Write-Output ('Lease released and verified; receipts ' + $output)
}
if ($failure) { throw $failure }
