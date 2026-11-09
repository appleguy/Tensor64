# Lead supplies the compiled optimization flags, e.g. @('--compile','block',...). Do not use unadmitted flags.
$Flags = @()
$ErrorActionPreference = 'Stop'
$root = 'E:\Tensor64\kd-p1v1-20261109'
$repo = 'E:\z-src\tensor64-g2b-canary'
$source = Join-Path $root 'pilot-source'
$env:PYTHONPATH = "$source;$repo"
if ((Get-FileHash -Algorithm SHA256 "$source\experiments\t64_quality\train_t64cs.py").Hash.ToLower() -ne 'f1a7f41b743ddb5dfa09b48fab6196b8067c4ccb817a9ae08a8f82318d9af797') { throw 'Pilot trainer source hash mismatch' }
if ((Get-FileHash -Algorithm SHA256 "$source\experiments\g2b_sft_design\g2b_window_replay_binding.py").Hash.ToLower() -ne '9fa24d7be483630fe3fdbb109b42246d15eabd09e77becf6a5c2420a5e93bd88') { throw 'Pilot binding source hash mismatch' }
$py = 'T:\z-scratch\t64q1\torch_upgrade_20261020\venv\Scripts\python.exe'
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '0'
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'
if ($Flags.Count -eq 0) { throw 'Lead must fill $Flags before running' }
if (!(Test-Path "$root\cache.json") -or !(Test-Path "$root\record\val.npz")) { throw 'Frozen cache and recorded validation required' }
$arms = @('ce-1996','kd-1996','ce-1997','kd-1997')
foreach ($arm in $arms) { if (Test-Path "$root\pilot\$arm") { throw "Refusing non-fresh arm $arm" } }
Set-Location $source
foreach ($arm in $arms) {
    $kind,$seed = $arm.Split('-')
    $a = @('-m','experiments.t64_quality.train_t64cs','--data-dir',"$root\record",'--tokenizer','E:\Tensor64\g2b\tokenizer.json',
        '--arch-file','E:\Tensor64\g2b-prod-frozen\architecture.json','--window-replay',"$root\record",'--save-dir',"$root\pilot\$arm",
        '--g2b-window-replay-sha','c8ec69ac3baeba53dfdadf69914c2af4f090f6aef7531f4745c954f62db722f8',
        '--seed',$seed,'--device','cuda','--no-persona-eval','--mix','general=1','--steps','190',
        '--batch-size','16','--seq-len','256','--grad-accum','32','--lr','0.002','--lr-schedule','wsd',
        '--warmup','13','--wsd-cooldown-frac','0.1','--min-lr-frac','0.1','--optimizer','adamw','--weight-decay','0.1',
        '--qat-bits','4','--qat-scale','q15','--qat-start-frac','0.2','--finite-guard','abort',
        '--log-every','10','--val-every','190','--val-seqs','128','--ckpt-every','190','--no-resume') + $Flags
    if ($kind -eq 'kd') { $a += @('--kd-cache',"$root\cache.json",'--kd-semantics','per-position','--kd-lambda','0.5','--kd-lambda-schedule','ramp-10-90-v1') }
    else { $a += @('--kd-lambda','0','--kd-lambda-schedule','constant') }
    & $py @a
    if ($LASTEXITCODE -ne 0) { throw "Arm $arm failed with $LASTEXITCODE" }
}
$rows = @{}
foreach ($arm in $arms) {
    $records = @(Get-Content "$root\pilot\$arm\progress.jsonl" | ForEach-Object { $_ | ConvertFrom-Json } | Where-Object { $_.step -eq 190 })
    if ($records.Count -ne 1 -or $null -eq $records[0].val_nll_general) { throw "Missing final general held-out loss: $arm" }
    $rows[$arm] = [double]$records[0].val_nll_general
}
$d1 = $rows['kd-1996'] - $rows['ce-1996']; $d2 = $rows['kd-1997'] - $rows['ce-1997']
$spread = [math]::Abs($rows['ce-1996'] - $rows['ce-1997'])
$win = ($d1 -le -0.02 -and $d2 -le -0.02 -and -$d1 -gt $spread -and -$d2 -gt $spread)
$result = @{ losses=$rows; kd_minus_ce_1996=$d1; kd_minus_ce_1997=$d2; ce_spread=$spread; kd_better=$win; decision=$(if ($win) {'KD better'} else {'not resolved'}) }
$result | ConvertTo-Json -Depth 5 | Tee-Object -FilePath "$root\pilot\comparison.json"
