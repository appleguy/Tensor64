$p='E:\Tensor64\sco165\source_v2\experiments\t64_quality'
@('test_train_t64cs_accum_ramp_v1.py','test_train_t64cs_kd_resume_v1.py','test_kd_shards_v1.py') | ForEach-Object { [ordered]@{name=$_;exists=(Test-Path -LiteralPath (Join-Path $p $_))} } | ConvertTo-Json -Compress
