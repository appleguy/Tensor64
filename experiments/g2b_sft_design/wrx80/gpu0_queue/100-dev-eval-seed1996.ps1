# GPU0_QUEUE_NEED_BYTES=21474836480
$ErrorActionPreference='Stop'
$env:CUDA_DEVICE_ORDER='PCI_BUS_ID'; $env:CUDA_VISIBLE_DEVICES='0'; $env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONPATH='E:\z-src\tensor64-g2b-canary'
$python='T:\z-scratch\t64q1\torch_upgrade_20261020\venv\Scripts\python.exe'
$ops='E:\Tensor64\g2b-admission\ops'; $out='E:\Tensor64\g2b-admission\dev-eval-seed1996'
$main='E:\Tensor64\g2b-runs-compiled\seed-1996-main'; $stage='E:\Tensor64\g2b-prod-frozen'
New-Item -ItemType Directory -Force $out | Out-Null
Set-Location 'E:\z-src\tensor64-g2b-canary'
$stable='5c44a0d53e36e1a57ff82fa547ebb565499bf00640192265a9e8caf4fb2e01fc'
$hold=Join-Path $main 'g2b_production_branch.pt'
# Verify the separately saved stable boundary's provenance before using it.
& $python -m experiments.g2b_sft_design.wrx80.checkpoint --path $hold --stable $stable --seed 1996 --step 18615 --phase stable
if($LASTEXITCODE -ne 0){throw 'stable hold checkpoint validation failed'}
$holdsha=(& 'C:\Users\Tech\.local\bin\zhash.cmd' $hold | Select-Object -First 1).Split(' ')[0].ToLowerInvariant()
$jobs=@(@('final', (Join-Path $main 'final.pt'), '81bf07a6c02f0086c2978d7c758e6ee64e724da0b8bacd165f2ede053d15d221', '21900'), @('18615',$hold,$holdsha,'18615'))
foreach($j in $jobs) {
    & $python (Join-Path $ops 'eval_checkpoint_dev.py') --checkpoint $j[1] --checkpoint-sha $j[2] --step $j[3] --dev-root "$stage\p2" --tokenizer "$stage\tokenizer.json" --profile-dir "$out\profile-$($j[0])" --output "$out\$($j[0]).json" --device cuda:0
    if($LASTEXITCODE -ne 0){throw "DEV evaluation failed: $($j[0])"}
}
exit 0
