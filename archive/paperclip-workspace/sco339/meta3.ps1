$m=Get-Content 'T:\z-scratch\t64q1\runs\t64lead_a2_cdb3moe\run_meta.json' -Raw | ConvertFrom-Json
$m.args | Select-Object tokenizer,data_dir,general_root,steps,seed | ConvertTo-Json -Compress
