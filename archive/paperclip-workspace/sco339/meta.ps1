$ErrorActionPreference='Stop'
$m=Get-Content 'T:\z-scratch\t64q1\runs\t64lead_a2_cdb3moe\run_meta.json' -Raw | ConvertFrom-Json
$m | Select-Object tokenizer,tokenizer_path,tokenizer_sha256,arch,steps,seed | ConvertTo-Json -Depth 4 -Compress
Get-FileHash 'T:\z-scratch\t64q1\repo\experiments\t64_quality\tokenizer.json','E:\Tensor64\sco165\inputs_v3_UNCLEAN\tokenizer.json' -Algorithm SHA256 | Select-Object Path,Hash | ConvertTo-Json -Compress
