$ErrorActionPreference='Stop'
Get-ChildItem -LiteralPath 'T:\z-scratch\t64q1\runs\t64lead_a2_cdb3moe' | Select-Object Name,Length,LastWriteTimeUtc | ConvertTo-Json -Compress
Get-ChildItem -LiteralPath 'T:\z-scratch\t64q1' -Filter '*tokenizer*' -File | Select-Object FullName,Length | ConvertTo-Json -Compress
Get-ChildItem -LiteralPath 'T:\z-scratch\t64q1\repo\experiments\t64_quality' -Filter 'tokenizer*.json' -File | Select-Object FullName,Length | ConvertTo-Json -Compress
