# GPU0_QUEUE_NEED_BYTES=10737418240
$ErrorActionPreference='Stop'; $env:CUDA_DEVICE_ORDER='PCI_BUS_ID'; $env:CUDA_VISIBLE_DEVICES='0'; $env:PYTHONDONTWRITEBYTECODE='1'; $env:PYTHONPATH='E:\z-src\tensor64-g2b-canary'
$python='T:\z-scratch\t64q1\torch_upgrade_20261020\venv\Scripts\python.exe'; $root='E:\Tensor64\g2b-admission\dev-eval-seed1996'; $run='E:\Tensor64\g2b-runs-compiled'; $stage='E:\Tensor64\g2b-prod-frozen'; $repo='E:\z-src\tensor64-g2b-canary'
Set-Location $repo
$f=Get-Content "$root\final.json" -Raw | ConvertFrom-Json; $h=Get-Content "$root\18615.json" -Raw | ConvertFrom-Json
if($f.step -ne 21900 -or $h.step -ne 18615 -or $f.role -ne 'DEV' -or $h.role -ne 'DEV' -or $f.dev_manifest_sha256 -ne $h.dev_manifest_sha256) { throw 'DEV identity mismatch' }
$metrics=[ordered]@{schema='g2b-dev-bpb-v1'; role='DEV'; seed=1996; arm='seed-1996'; dev_manifest_sha256=$f.dev_manifest_sha256; final_main=@{checkpoint_sha256=$f.checkpoint_sha256; dev=$f.metrics}; stable_hold=@{checkpoint_sha256=$h.checkpoint_sha256; dev=$h.metrics}}
$metricsPath="$root\selection-input.json"; if(Test-Path $metricsPath){throw 'selection input exists'}; $metrics | ConvertTo-Json -Depth 20 | Set-Content -Encoding utf8NoBOM $metricsPath
$branch="$run\seed-1996-frozen-branch\branch-bundle.json"
$branchsha=(& 'C:\Users\Tech\.local\bin\zhash.cmd' $branch | Select-Object -First 1).Split(' ')[0].ToLowerInvariant()
& $python -m experiments.g2b_sft_design.dev_checkpoint_selection --metrics $metricsPath --dev-manifest "$stage\p2\DEV.jsonl" --branch $branch --branch-sha $branchsha --output "$root\selection.json"
if($LASTEXITCODE -ne 0){throw 'checkpoint selection failed'}
$selected=(Get-Content "$root\selection.json" -Raw | ConvertFrom-Json).selected.checkpoint_sha256
if ($selected -eq $h.checkpoint_sha256) {
    $env:CUDA_VISIBLE_DEVICES=''
    & $python -m experiments.g2b_sft_design.export_g3_checkpoint --checkpoint "$run\seed-1996-main\g2b_production_branch.pt" --checkpoint-sha $h.checkpoint_sha256 --architecture "$stage\architecture.json" --tokenizer "$stage\tokenizer.json" --tokenizer-sha '21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c' --out 'E:\Tensor64\g2b-admission\seed1996-hold-g3'
    if($LASTEXITCODE -ne 0){throw 'hold export failed'}
} elseif ($selected -ne $f.checkpoint_sha256) {throw 'selected unknown checkpoint'}
exit 0
