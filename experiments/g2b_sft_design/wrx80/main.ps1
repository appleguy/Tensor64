[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$SourceBundle,
    [Parameter(Mandatory)][string]$SourceSha,
    [Parameter(Mandatory)][string]$StageDir,
    [Parameter(Mandatory)][string]$RunRoot,
    [Parameter(Mandatory)][int]$Seed,
    [Parameter(Mandatory)][int]$Gpu,
    [string[]]$SourceMap = @(),
    [int]$MaxIdleMiB = 32,
    [switch]$Authorized
)
. "$PSScriptRoot/common.ps1"
Set-Location (Resolve-Path (Join-Path $PSScriptRoot "../../.."))
if (-not $Authorized) { throw 'Explicit owner/lease authorization required' }
New-Item -ItemType Directory -Force -Path $RunRoot | Out-Null
$lock = [System.IO.File]::Open((Join-Path $RunRoot "gpu-$Gpu.lock"),[System.IO.FileMode]::OpenOrCreate,[System.IO.FileAccess]::ReadWrite,[System.IO.FileShare]::None)
try {
    $metadata = Join-Path $StageDir 'stage-result.json'
    if (-not (Test-Path $metadata)) {
        if ((File-Sha $SourceBundle) -ne $SourceSha.ToLowerInvariant()) { throw 'Source bundle SHA mismatch' }
        $a = @('-m','experiments.g2b_sft_design.stage_wrx80','--bundle',$SourceBundle,'--bundle-sha',$SourceSha,'--destination',$StageDir)
        foreach ($m in $SourceMap) { $a += @('--source-map',$m) }
        $staged = & python @a
        if ($LASTEXITCODE -ne 0) { throw 'Staging failed; inspect destination before retry' }
        $v = $staged | ConvertFrom-Json
        $v | Add-Member -NotePropertyName source_sha256 -NotePropertyValue $SourceSha.ToLowerInvariant()
        $v | ConvertTo-Json | Set-Content -Encoding utf8NoBOM -LiteralPath $metadata
    }
    $ref = Get-Content -Raw -LiteralPath $metadata | ConvertFrom-Json
    if ($ref.source_sha256 -ne $SourceSha.ToLowerInvariant() -or $ref.pending -or (File-Sha $ref.path) -ne $ref.sha256) { throw 'Staged bundle is pending or hash changed' }
    $bundle = Get-Content -Raw -LiteralPath $ref.path | ConvertFrom-Json
    if ($Seed -notin $bundle.schedule.seeds) { throw 'Seed is not in frozen bundle; owner chooses the seed list before staging' }
    $save = Join-Path $RunRoot "seed-$Seed-main"
    $hold = Join-Path $save 'HOLD.json'
    if (Test-Path $hold) {
        $null = Checkpoint (Join-Path $save 'latest.pt') $ref.sha256 $Seed $bundle.schedule.branch_step 'stable'
        Write-Host "Already held: $hold"; return
    }
    # Recover a crash after writing the stable hold but before the marker.
    if ((Test-Path (Join-Path $save 'g2b_production_branch.pt')) -and (Test-Path (Join-Path $save 'latest.pt'))) {
        $ck = Checkpoint (Join-Path $save 'latest.pt') $ref.sha256 $Seed $bundle.schedule.branch_step 'stable'
        $ck | ConvertTo-Json | Set-Content -Encoding utf8NoBOM -LiteralPath $hold
        Write-Host "Recovered HOLD: $hold"; return
    }
    Assert-GpuIdle $Gpu $MaxIdleMiB
    $args = @(Base-Args $bundle $ref.path $ref.sha256 $Seed) + @('--steps',"$($bundle.schedule.updates)",
        '--warmup',"$($bundle.schedule.warmup)",'--lr','0.002','--wsd-cooldown-frac','0.15')
    Invoke-Resumable $save $args $Gpu $MaxIdleMiB
    $ck = Checkpoint (Join-Path $save 'latest.pt') $ref.sha256 $Seed $bundle.schedule.branch_step 'stable'
    $ck | ConvertTo-Json | Set-Content -Encoding utf8NoBOM -LiteralPath $hold
    Write-Host "HOLD: pinned branch checkpoint at step $($ck.step): $hold"
} finally { $lock.Dispose() }
