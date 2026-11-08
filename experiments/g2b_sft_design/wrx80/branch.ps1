[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$StageDir,
    [Parameter(Mandatory)][string]$RunRoot,
    [Parameter(Mandatory)][string]$DraftBranch,
    [Parameter(Mandatory)][string]$DraftSha,
    [Parameter(Mandatory)][int]$Seed,
    [Parameter(Mandatory)][int]$Gpu,
    [int]$MaxIdleMiB = 32,
    [switch]$Authorized
)
. "$PSScriptRoot/common.ps1"
Set-Location (Resolve-Path (Join-Path $PSScriptRoot "../../.."))
if (-not $Authorized) { throw 'Explicit owner/lease and branch admission authorization required' }
$lock = [System.IO.File]::Open((Join-Path $RunRoot "gpu-$Gpu.lock"),[System.IO.FileMode]::OpenOrCreate,[System.IO.FileAccess]::ReadWrite,[System.IO.FileShare]::None)
try {
    $ref = Get-Content -Raw -LiteralPath (Join-Path $StageDir 'stage-result.json') | ConvertFrom-Json
    if ($ref.pending -or (File-Sha $ref.path) -ne $ref.sha256) { throw 'Staged bundle changed' }
    $bundle = Get-Content -Raw -LiteralPath $ref.path | ConvertFrom-Json
    if ($bundle.sft_policy -ne 'chat-scaled' -or $Seed -notin $bundle.schedule.seeds) { throw 'Expected frozen chat-scaled bundle and admitted seed' }
    if ((File-Sha $DraftBranch) -ne $DraftSha.ToLowerInvariant()) { throw 'Draft branch SHA mismatch' }
    $main = Join-Path $RunRoot "seed-$Seed-main"
    $holdFile = Join-Path $main 'HOLD.json'
    if (-not (Test-Path $holdFile)) { throw 'Main run has not held' }
    $hold = Get-Content -Raw -LiteralPath $holdFile | ConvertFrom-Json
    $out = Join-Path $RunRoot "seed-$Seed-frozen-branch"
    $branchFile = Join-Path $out 'branch-bundle.json'
    if (-not (Test-Path $branchFile)) {
        $ck = Checkpoint (Join-Path $main 'latest.pt') $ref.sha256 $Seed $bundle.schedule.branch_step 'stable'
        if ($ck.sha256 -ne $hold.sha256) { throw 'Hold checkpoint changed' }
        & python -m experiments.g2b_sft_design.scaled_branch_finalize --stable $ref.path --stable-sha $ref.sha256 --draft $DraftBranch --draft-sha $DraftSha --hold $ck.path --hold-sha $ck.sha256 --tokenizer $bundle.tokenizer.path --seed $Seed --out $out
        if ($LASTEXITCODE -ne 0) { throw 'Branch finalization failed' }
    }
    $branchSha = File-Sha $branchFile
    $branch = Get-Content -Raw -LiteralPath $branchFile | ConvertFrom-Json
    if ($branch.scaled_sft.seed -ne $Seed -or $branch.scaled_sft.hold_checkpoint_sha256 -ne $hold.sha256 -or $branch.scaled_sft.draft_branch_sha256 -ne $DraftSha) { throw 'Finalized branch binding mismatch' }
    $args = @(Base-Args $bundle $ref.path $ref.sha256 $Seed) + @('--g2b-branch-bundle',$branchFile,'--g2b-branch-bundle-sha',$branchSha,
        '--steps',"$($bundle.schedule.updates)",'--warmup',"$($bundle.schedule.warmup)",'--lr','0.002','--wsd-cooldown-frac','0.15')
    $done = Join-Path $main 'MAIN_COMPLETE.json'
    if (-not (Test-Path $done)) {
        Assert-GpuIdle $Gpu $MaxIdleMiB
        Invoke-Resumable $main $args $Gpu $MaxIdleMiB
        $origin = Checkpoint (Join-Path $main 'latest.pt') $ref.sha256 $Seed $bundle.schedule.updates 'decay' $branchSha
        $origin | ConvertTo-Json | Set-Content -Encoding utf8NoBOM -LiteralPath $done
    }
    $origin = Checkpoint (Join-Path $main 'latest.pt') $ref.sha256 $Seed $bundle.schedule.updates 'decay' $branchSha
    $savedOrigin = Get-Content -Raw -LiteralPath $done | ConvertFrom-Json
    if ($origin.sha256 -ne $savedOrigin.sha256) { throw 'Main completion checkpoint changed' }
    $sft = Join-Path $RunRoot "seed-$Seed-sft"
    $finished = Join-Path $sft 'SFT_COMPLETE.json'
    if (Test-Path $finished) { Write-Host "Already complete: $finished"; return }
    $plan = $branch.scaled_sft.plan
    $skipPath = Join-Path $sft 'g2b_sft_skipped.json'
    if ($plan.status -eq 'skipped' -and (Test-Path $skipPath)) {
        $skip = Get-Content -Raw -LiteralPath $skipPath | ConvertFrom-Json
        if ($skip.main_checkpoint_sha256 -ne $origin.sha256 -or $skip.branch_bundle_sha256 -ne $branchSha) { throw 'Invalid SFT skip' }
        $skip | ConvertTo-Json -Depth 20 | Set-Content -Encoding utf8NoBOM -LiteralPath $finished
        return
    }
    Assert-GpuIdle $Gpu $MaxIdleMiB
    $sftArgs = @(Base-Args $bundle $ref.path $ref.sha256 $Seed) + @('--g2b-branch-bundle',$branchFile,'--g2b-branch-bundle-sha',$branchSha,
        '--g2b-sft-from',$origin.path,'--g2b-sft-from-sha',$origin.sha256,'--steps',"$($plan.updates)",
        '--warmup',"$($plan.warmup)",'--lr','0.0001','--wsd-cooldown-frac','0.1')
    Invoke-Resumable $sft $sftArgs $Gpu $MaxIdleMiB
    if ($plan.status -eq 'skipped') {
        $skip = Get-Content -Raw -LiteralPath (Join-Path $sft 'g2b_sft_skipped.json') | ConvertFrom-Json
        if ($skip.main_checkpoint_sha256 -ne $origin.sha256 -or $skip.branch_bundle_sha256 -ne $branchSha) { throw 'Invalid SFT skip' }
        $skip | ConvertTo-Json -Depth 20 | Set-Content -Encoding utf8NoBOM -LiteralPath $finished
    } else {
        $last = Checkpoint (Join-Path $sft 'latest.pt') $ref.sha256 $Seed $plan.updates 'sft' $branchSha $origin.sha256
        $last | ConvertTo-Json | Set-Content -Encoding utf8NoBOM -LiteralPath $finished
    }
    Write-Host "SFT complete or explicitly skipped: $finished"
} finally { $lock.Dispose() }
