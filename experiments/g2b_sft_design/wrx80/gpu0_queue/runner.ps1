[CmdletBinding()]
param([string]$Root='E:\Tensor64\gpu0-queue', [switch]$TestMode)
$ErrorActionPreference='Stop'
if ($TestMode -and -not $Root.StartsWith('E:\Tensor64\gpu0-queue-test-', [StringComparison]::OrdinalIgnoreCase)) { throw 'TestMode requires isolated test root' }
$mutex=[Threading.Mutex]::new($false, 'Global\Tensor64Gpu0QueueRunner')
if (-not $mutex.WaitOne(0)) { $mutex.Dispose(); return }
try {
    foreach($dir in 'pending','running','done','failed') { New-Item -ItemType Directory -Force -Path (Join-Path $Root $dir) | Out-Null }
    function Log([string]$message) { Add-Content -LiteralPath (Join-Path $Root 'runner.log') -Value ("$(Get-Date -Format o) $message") }
    if (@(Get-ChildItem (Join-Path $Root 'running') -Filter '*.ps1' -File).Count -gt 0) { Log 'running job exists; manual recovery required'; return }
    $job=Get-ChildItem (Join-Path $Root 'pending') -File | Where-Object { $_.Name -match '^\d{3,}-[A-Za-z0-9][A-Za-z0-9._-]*\.ps1$' } | Sort-Object { [long](($_.Name -split '-')[0]) },Name | Select-Object -First 1
    if (-not $job) { return }
    $decl=@(Get-Content -LiteralPath $job.FullName -TotalCount 10 | Where-Object { $_ -match '^# GPU0_QUEUE_NEED_BYTES=([0-9]+)$' })
    if ($decl.Count -ne 1 -or $decl[0] -notmatch '^# GPU0_QUEUE_NEED_BYTES=([0-9]+)$') { Log "invalid space declaration: $($job.Name)"; return }
    $need=[long]$Matches[1]
    for($i=0;$i -lt 3;$i++) {
        if (-not $TestMode) {
            if ((Get-PSDrive E).Free -lt (20GB + $need)) { Log "space gate: $($job.Name)"; return }
            $apps=@(& nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits)
            if ($LASTEXITCODE -ne 0) { throw 'nvidia-smi failed' }
            if (@($apps | Where-Object { $_.Trim() }).Count -gt 0) { Log "GPU0 busy: $($job.Name)"; return }
            if ($i -lt 2) { Start-Sleep -Seconds 20 }
        }
    }
    $running=Join-Path (Join-Path $Root 'running') $job.Name
    Move-Item -LiteralPath $job.FullName -Destination $running
    $stem=[IO.Path]::GetFileNameWithoutExtension($job.Name); $log=Join-Path (Join-Path $Root 'running') "$stem.log"
    Log "starting $($job.Name)"
    Start-Transcript -Path $log | Out-Null
    try { & (Get-Process -Id $PID).Path -NoProfile -NonInteractive -File $running; $code=$LASTEXITCODE; if ($null -eq $code) { $code=1 } }
    catch { Write-Error -ErrorAction Continue $_; $code=1 }
    finally { Stop-Transcript | Out-Null }
    $dest=Join-Path $Root $(if($code -eq 0){'done'}else{'failed'})
    Set-Content -LiteralPath (Join-Path $dest "$stem.exitcode") -Value "$code" -NoNewline
    Move-Item -LiteralPath $running -Destination $dest
    Move-Item -LiteralPath $log -Destination $dest
    Log "finished $($job.Name) exit=$code"
} finally { $mutex.ReleaseMutex(); $mutex.Dispose() }
