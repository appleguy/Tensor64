Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
# Set before launching CUDA/PyTorch, for both main and branch processes.
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'
# Make CUDA device indices match nvidia-smi indices (CUDA defaults to fastest-first).
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
function Assert-GpuIdle([int]$Gpu, [int]$MaxMemoryMiB) {
    $rows = @(& nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)
    if ($LASTEXITCODE -ne 0) { throw 'nvidia-smi failed' }
    $matched = @($rows | Where-Object { ($_ -split ',')[0].Trim() -eq "$Gpu" })
    if ($matched.Count -ne 1) { throw 'GPU index missing or ambiguous' }
    $used = [int](($matched[0] -split ',')[1].Trim())
    if ($used -gt $MaxMemoryMiB) { throw "GPU $Gpu is not idle ($used MiB); WSL also consumes GPU memory" }
    $env:CUDA_VISIBLE_DEVICES = "$Gpu"
}
function File-Sha([string]$Path) { (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToLowerInvariant() }
function Checkpoint([string]$Path,[string]$Stable,[int]$Seed,[int]$Step,[string]$Phase,[string]$Branch = '',[string]$Origin = '') {
    $a = @('-m','experiments.g2b_sft_design.wrx80.checkpoint','--path',$Path,'--stable',$Stable,'--seed',"$Seed",'--step',"$Step",'--phase',$Phase)
    if ($Branch) { $a += @('--branch',$Branch) }
    if ($Origin) { $a += @('--origin',$Origin) }
    $result = & python @a
    if ($LASTEXITCODE -ne 0) { throw 'Checkpoint verification failed' }
    return ($result | ConvertFrom-Json)
}
function Invoke-Resumable([string]$Save, [string[]]$Arguments, [int]$Gpu, [int]$MaxMemoryMiB) {
    New-Item -ItemType Directory -Force -Path $Save | Out-Null
    $started = Join-Path $Save 'RUN_STARTED'
    $pause = Join-Path $Save 'REQUEST_PAUSE'
    if (Test-Path $pause) { throw "Explicit pause present: $pause" }
    $first = -not (Test-Path $started)
    if ($first) {
        if (@('latest.pt','latest.prev.pt','latest.pt.tmp') | Where-Object { Test-Path (Join-Path $Save $_) }) { throw 'Untracked checkpoints: refusing fresh start' }
        # Create-new before the first launch: a crash before checkpoint fails closed.
        $f = [System.IO.File]::Open($started,[System.IO.FileMode]::CreateNew,[System.IO.FileAccess]::Write,[System.IO.FileShare]::Read); $f.Dispose()
    }
    for ($attempt = 1; $attempt -le 3; $attempt++) {
        if (-not $first -and -not (@('latest.pt','latest.prev.pt','latest.pt.tmp') | Where-Object { Test-Path (Join-Path $Save $_) })) {
            throw 'No checkpoint after start; refusing to restart from step zero'
        }
        Assert-GpuIdle $Gpu $MaxMemoryMiB
        $log = Join-Path $Save ("launch-{0}-{1}.log" -f (Get-Date -Format 'yyyyMMdd-HHmmss'), $attempt)
        $a = @($Arguments) + @('--save-dir',$Save,'--pause-file',$pause)
        if ($first) { $a += '--no-resume' }
        $first = $false
        & python @a *>&1 | Tee-Object -FilePath $log
        $code = $LASTEXITCODE
        if ($code -eq 0) { return }
        # Python exceptions and deliberate finite/admission stops are not crashes to retry.
        if (Select-String -Quiet -LiteralPath $log -Pattern 'Traceback \(most recent call last\)|nonfinite|hash mismatch|replay exhaustion|KeyboardInterrupt') {
            throw "Trainer failed closed; inspect $log"
        }
        if (Test-Path $pause) { throw 'Explicit pause requested' }
        Start-Sleep -Seconds 15
    }
    throw 'Repeated native crashes; manual investigation required'
}
function Base-Args($Bundle,[string]$BundlePath,[string]$BundleSha,[int]$Seed) {
    $s = $Bundle.schedule
    return @('-m','experiments.t64_quality.train_t64cs','--data-dir',$Bundle.p2.root,'--tokenizer',$Bundle.tokenizer.path,
        '--arch-file',$Bundle.architecture.path,'--g2b-production-bundle',$BundlePath,'--g2b-production-bundle-sha',$BundleSha,
        '--seed',"$Seed",'--device','cuda','--no-persona-eval','--mix','general=1','--batch-size',"$($s.batch_size)",'--seq-len',"$($s.seq_len)",
        '--grad-accum',"$($s.grad_accum)",'--lr-schedule','wsd','--min-lr-frac','0.1','--qat-bits','4','--qat-scale','q15',
        '--finite-guard','abort','--ckpt-every','500','--ckpt-every-minutes','20','--latest-generations','2',
        '--ckpt-at-tokens','500000000,1500000000')
}
