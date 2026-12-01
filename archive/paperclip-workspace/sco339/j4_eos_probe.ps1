$p='E:\Tensor64\cache\sco139\lightning16k_seed1996_snapshot_v1.json'
$o='E:\Tensor64\sco339_eval_20261101\UNCLEAN_J4_TRAIN_EOS_AUDIT_V1.json'
[ordered]@{manifest_sha=(Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLowerInvariant();output_exists=(Test-Path -LiteralPath $o)} | ConvertTo-Json -Compress
