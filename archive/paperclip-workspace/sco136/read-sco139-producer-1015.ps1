$base = 'E:\Tensor64\sco139'
$cache = Join-Path $base 'cache8_v2'
$manifestPath = Join-Path $cache 'MANIFEST.json'
$qualificationPath = Join-Path $cache 'QUALIFICATION.json'
$manifest = Get-Content -Raw -LiteralPath $manifestPath | ConvertFrom-Json
$qualification = Get-Content -Raw -LiteralPath $qualificationPath | ConvertFrom-Json
$chunks = @($manifest.chunks)
$newChunks = @($chunks | Where-Object { [int]($_.chunk_id -replace '^chunk-', '') -ge 14 })
$payloadChecks = @()
foreach ($chunk in $newChunks) {
    $id = $chunk.chunk_id
    $payloadPath = Join-Path $cache "$id.npz"
    $metaPath = Join-Path $cache "$id.meta.json"
    $payloadSha = (Get-FileHash -LiteralPath $payloadPath -Algorithm SHA256).Hash.ToLowerInvariant()
    $metaSha = (Get-FileHash -LiteralPath $metaPath -Algorithm SHA256).Hash.ToLowerInvariant()
    $meta = Get-Content -Raw -LiteralPath $metaPath | ConvertFrom-Json
    $payloadChecks += [ordered]@{
        chunk_id = $id
        payload_sha256 = $payloadSha
        metadata_sha256 = $metaSha
        manifest_sha256 = $chunk.npz_sha256
        metadata_payload_sha256 = $meta.npz_sha256
        payload_matches_manifest = ($payloadSha -eq $chunk.npz_sha256)
        payload_matches_metadata = ($payloadSha -eq $meta.npz_sha256)
        rows = $meta.rows
        valid_positions = $meta.run.valid_positions
        attempted_positions = $meta.run.attempted_positions
        tok_per_s = $meta.run.tok_per_s
        topk_mass_percentiles = $meta.run.topk_mass_percentiles
        drops_by_reason = $meta.run.drops_by_reason
    }
}
$leaseRows = @(Get-Content -LiteralPath 'N:\AI_Agent_Runtime\state\wrx80\gpu-lease.tsv' | Where-Object { $_ -match '^1\t' })
$samplerLines = @(Get-Content -LiteralPath (Join-Path $base 'cache8_v2.vram.jsonl'))
$sampler = @($samplerLines | ForEach-Object { try { $_ | ConvertFrom-Json } catch { $null } } | Where-Object { $null -ne $_ })
$relatedProcesses = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^(python|pythonw|pwsh|powershell)' -and $_.CommandLine -match 'Tensor64.sco139|lfm25_distillation_cache_v1' } | Select-Object ProcessId,Name,CreationDate,CommandLine)
$gpus = @(& nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader -i 0,1)
$r = [ordered]@{
    utc = [DateTime]::UtcNow.ToString('o')
    gpus_0_1 = $gpus
    gpu1_lease_row = $leaseRows
    e_free_bytes = (Get-PSDrive -Name E).Free
    pause_file_present = (Test-Path -LiteralPath 'E:\Tensor64\runs\PAUSE_ALL')
    processes = $relatedProcesses
    outputs = @(Get-ChildItem -LiteralPath $cache | Select-Object Name,Length,LastWriteTimeUtc)
    stdout_tail = @(Get-Content -LiteralPath (Join-Path $base 'cache8_v2.stdout') -Tail 12)
    stderr_tail = @(Get-Content -LiteralPath (Join-Path $base 'cache8_v2.stderr') -Tail 4)
    manifest_sha256 = (Get-FileHash -LiteralPath $manifestPath -Algorithm SHA256).Hash.ToLowerInvariant()
    manifest = [ordered]@{
        label = $manifest.label
        evidence = $manifest.evidence
        role = $manifest.role
        attempted_positions = $manifest.attempted_positions
        valid_positions = $manifest.valid_positions
        complete = $manifest.complete
        chunk_count = $chunks.Count
        first_chunk = $chunks[0].chunk_id
        last_chunk = $chunks[-1].chunk_id
        plan_sha256 = $manifest.plan_sha256
        projection_sha256 = $manifest.projection_sha256
        source_bundle_sha256 = $manifest.source_bundle_sha256
        admission_sha256 = $manifest.admission_sha256
        residuals = $manifest.residuals
    }
    qualification_sha256 = (Get-FileHash -LiteralPath $qualificationPath -Algorithm SHA256).Hash.ToLowerInvariant()
    qualification = [ordered]@{
        label = $qualification.label
        evidence = $qualification.evidence
        role = $qualification.role
        attempted_positions = $qualification.attempted_positions
        valid_positions = $qualification.valid_positions
        chunk_count = @($qualification.chunks).Count
        parity16_sha256 = $qualification.parity16_sha256
        source_bundle_sha256 = $qualification.source_bundle_sha256
        admission_sha256 = $qualification.admission_sha256
    }
    payload_checks_new_since_0950 = $payloadChecks
    vram_sampler = [ordered]@{
        sample_count = $sampler.Count
        first_utc = if ($sampler.Count) { $sampler[0].utc } else { $null }
        last_utc = if ($sampler.Count) { $sampler[-1].utc } else { $null }
        peak_memory_used_mib = if ($sampler.Count) { ($sampler | Measure-Object -Property memoryUsedMiB -Maximum).Maximum } else { $null }
        tail = @($sampler | Select-Object -Last 3)
    }
}
$exitPath = Join-Path $base 'SUPERVISOR_EXIT_v2.json'
if (Test-Path -LiteralPath $exitPath) { $r.supervisor_exit = Get-Content -Raw -LiteralPath $exitPath }
$r | ConvertTo-Json -Depth 10 -Compress
