# GPU qualification only. Success retains the current grant for immediate arm C;
# failure releases it only after the owned process exits and GPU0 is proven clear.
$ErrorActionPreference = 'Stop'
if ($PSVersionTable.PSVersion.Major -lt 7) { throw 'PowerShell 7 required' }
$scratch = 'N:\AI_Agent_Runtime\tmp\t53-wake-triage'
$root = 'E:\Tensor64\runs\t53-qat-benchmark'
$source = Join-Path $root 'source-q15-candidate'
$leasePath = 'N:\AI_Agent_Runtime\state\wrx80\gpu-lease.tsv'
$grant = Get-Content -Raw -LiteralPath (Join-Path $scratch 'execution-grant.json') | ConvertFrom-Json
$bundle = Get-Content -Raw -LiteralPath (Join-Path $scratch 'q15-candidate-bundle.json') | ConvertFrom-Json
$expiry = [DateTimeOffset]$grant.expiresUtc
$uuid = 'GPU-2032d9d2-0a99-8395-db50-f6351549c1e2'
if ($grant.gpuUuid -ne $uuid -or $grant.holder -ne 'T-53/t54-q15-bench' -or -not $grant.token -or -not $grant.sourceComment -or $grant.executionMode -ne 'q15-qualification-c' -or $grant.recipe -ne 'B8-S256-A64' -or $grant.maxCombinedSeconds -ne 1200) { throw 'Fresh explicit Q15 qualification/C grant required' }
$started = [DateTimeOffset]::UtcNow
$output = Join-Path $root ('q15-qualification-' + $started.ToString('yyyyMMddTHHmmssZ'))
New-Item -ItemType Directory -Path $output -Force | Out-Null
$child = $null
$failure = $null
$released = $false
try {
    $overlay = Join-Path $scratch 'q15-candidate-overlay.tar'
    if (-not $bundle.commit -or (Get-FileHash -LiteralPath $overlay -Algorithm SHA256).Hash.ToLowerInvariant() -ne $bundle.overlaySha256) { throw 'Candidate overlay hash mismatch' }
    New-Item -ItemType Directory -Path $source -Force | Out-Null
    & tar -xf (Join-Path $scratch 'source-2700813f.tar') -C $source
    if ($LASTEXITCODE -ne 0) { throw 'Pinned baseline extraction failed' }
    & tar -xf $overlay -C $source
    if ($LASTEXITCODE -ne 0) { throw 'Candidate extraction failed' }
    foreach ($relative in @('scripts/test_export_cdb3_x5v6_v1.py','scripts/export_cdb3_x5v6_v1.py','scripts/build_heldout_x5_pingpong_v3.py','scripts/x5v6_moe.py','docs/research_notes/t64-training/proof/t49-qat-q15/fixture.json')) {
        if (-not (Test-Path -LiteralPath (Join-Path $source $relative))) { throw ('Incomplete frozen-fixture bundle: ' + $relative) }
    }
    $fixture = Join-Path $root 'q15-frozen-fixture.pt'
    Copy-Item -LiteralPath (Join-Path $scratch 'q15-frozen-fixture.pt') -Destination $fixture
    if (-not $bundle.fixtureSha256 -or (Get-FileHash -LiteralPath $fixture -Algorithm SHA256).Hash.ToLowerInvariant() -ne $bundle.fixtureSha256) { throw 'Frozen fixture file hash mismatch' }
    $rows = @(Import-Csv -LiteralPath $leasePath -Delimiter "`t" | Where-Object gpu -eq '0')
    $gpu = & nvidia-smi -i $uuid --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits
    if ($LASTEXITCODE -ne 0) { throw 'Device snapshot failed' }
    $apps = & nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader,nounits
    if ($LASTEXITCODE -ne 0) { throw 'Process snapshot failed' }
    $os = Get-CimInstance Win32_OperatingSystem
    @{grant=$grant;bundle=$bundle;rows=$rows;gpu=@($gpu);apps=@($apps);hostFreeGiB=($os.FreePhysicalMemory / 1MB);checkedUtc=[DateTimeOffset]::UtcNow.ToString('o')} | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $output 'admission.json') -Encoding utf8
    if ($rows.Count -ne 1 -or $rows[0].holder -ne $grant.holder -or -not $rows[0].notes.Contains($grant.token) -or $rows[0].notes -notmatch 'expiry ([^;]+)') { throw 'Canonical grant ownership/expiry absent' }
    if ([DateTimeOffset]::Parse($Matches[1]) -ne $expiry -or ($expiry - [DateTimeOffset]::UtcNow).TotalSeconds -lt 700) { throw 'Grant expiry mismatch or inadequate qualification/C time' }
    $device = @($gpu | ConvertFrom-Csv -Header index,uuid,used,util)
    if ($device.Count -ne 1 -or $device[0].uuid.Trim() -ne $uuid -or [int]$device[0].used -ne 0 -or [int]$device[0].util -ne 0 -or @($apps | Where-Object { $_.StartsWith($uuid + ',') }).Count) { throw 'GPU0 is not idle and clear' }
    if ($os.FreePhysicalMemory / 1MB -lt 32 -or (Get-PSDrive E).Free / 1GB -lt 20 -or (Test-Path -LiteralPath 'E:\Tensor64\runs\PAUSE_ALL')) { throw 'Host readiness failed' }
    $env:CUDA_VISIBLE_DEVICES = $uuid
    $env:PYTHONPATH = $source
    $env:PYTHONUNBUFFERED = '1'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:OMP_NUM_THREADS = '2'
    $env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:False'
    $env:TRITON_CACHE_DIR = 'E:\Tensor64\cache\t53-triton'
    $env:TEMP = Join-Path $root 'tmp'
    $env:TMP = $env:TEMP
    $psi = [Diagnostics.ProcessStartInfo]::new()
    $psi.FileName = 'T:\z-scratch\t64q1\torch_upgrade_20261020\venv\Scripts\python.exe'
    $psi.WorkingDirectory = $source
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    foreach ($arg in @('-m','experiments.t64_quality.test_triton_q15','--device','cuda:0','--fixture-state',$fixture,'--out',(Join-Path $output 'qualification.json'))) { $psi.ArgumentList.Add($arg) }
    $child = [Diagnostics.Process]::new()
    $child.StartInfo = $psi
    if (-not $child.Start()) { throw 'Qualification process did not start' }
    $stdout = $child.StandardOutput.ReadToEndAsync()
    $stderr = $child.StandardError.ReadToEndAsync()
    $exited = $child.WaitForExit(180000)
    if (-not $exited) { $child.Kill($true); $child.WaitForExit() }
    [IO.File]::WriteAllText((Join-Path $output 'stdout.txt'), $stdout.GetAwaiter().GetResult())
    [IO.File]::WriteAllText((Join-Path $output 'stderr.txt'), $stderr.GetAwaiter().GetResult())
    if (-not $exited) { throw 'GPU numerical qualification timed out' }
    if ($child.ExitCode -ne 0) { throw ('GPU numerical qualification failed with exit ' + $child.ExitCode + '; see qualification.json and stderr.txt in ' + $output) }
    $receipt = Get-Content -Raw -LiteralPath (Join-Path $output 'qualification.json') | ConvertFrom-Json
    if (-not $receipt.success -or $receipt.device -ne 'cuda:0' -or $receipt.tests_run -ne 3 -or @($receipt.cases).Count -ne 116) { throw 'Incomplete qualification receipt' }
    $receipt | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $scratch 'q15-gpu-qualification.json') -Encoding utf8
} catch {
    $failure = $_.ToString()
} finally {
    if ($null -ne $child -and -not $child.HasExited) { $child.Kill($true); $child.WaitForExit() }
    $apps = & nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader,nounits
    if ($LASTEXITCODE -ne 0 -or @($apps | Where-Object { $_.StartsWith($uuid + ',') }).Count) { throw 'GPU0 not proven clear; retain lease for ownership review' }
    $all = @(Import-Csv -LiteralPath $leasePath -Delimiter "`t")
    $row = @($all | Where-Object gpu -eq '0')
    if ($row.Count -ne 1 -or $row[0].holder -ne $grant.holder -or -not $row[0].notes.Contains($grant.token)) { throw 'Lease changed; cannot release or retain as owned' }
    if ($failure) {
        $row[0].holder = 'free'
        $row[0].purpose = ''
        $row[0].since_utc = [DateTimeOffset]::UtcNow.ToString('o')
        $row[0].notes = 'T-53 released after Q15 qualification failure; token ' + $grant.token + '; GPU0 clear; receipt ' + $output
        $all | Export-Csv -LiteralPath $leasePath -Delimiter "`t" -NoTypeInformation -Encoding utf8
        $released = $true
    }
    $slot = @{startedUtc=$started.ToString('o');finishedUtc=[DateTimeOffset]::UtcNow.ToString('o');holder=$grant.holder;token=$grant.token;expiresUtc=$expiry.ToString('o');outputDir=$output;qualified=($null -eq $failure);leaseReleased=$released;failure=$failure;bundle=$bundle}
    $slotJson = $slot | ConvertTo-Json -Depth 6
    # The unique local receipt is authoritative. Publish the shared cursor by
    # replacement and read it back: a reused SMB path previously contained two
    # concatenated JSON objects after a Set-Content update.
    [IO.File]::WriteAllText((Join-Path $output 'slot.json'), $slotJson, [Text.UTF8Encoding]::new($false))
    $cursorPath = Join-Path $scratch 'q15-qualified-slot.json'
    $cursorTemp = Join-Path $scratch ('q15-slot-' + [Guid]::NewGuid().ToString('N') + '.json')
    [IO.File]::WriteAllText($cursorTemp, $slotJson, [Text.UTF8Encoding]::new($false))
    Move-Item -LiteralPath $cursorTemp -Destination $cursorPath -Force
    $savedSlot = Get-Content -Raw -LiteralPath $cursorPath | ConvertFrom-Json
    if ($savedSlot.token -ne $grant.token -or $savedSlot.outputDir -ne $output -or $savedSlot.leaseReleased -ne $released) { throw 'Shared slot cursor verification failed; inspect unique local slot.json' }
}
if ($failure) { throw $failure }
Write-Output ('Q15 CUDA qualification passed. Lease retained for immediate arm C; output ' + $output)
