$ErrorActionPreference='Stop'
$p='E:\Tensor64\sco339_j4_20261102\EVAL_GPU1_V1\1996_CE_TEXT.json'
if((Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLowerInvariant() -ne '2656987419e04ea7a061b348736c8a5f43eb09756feeecf113bebadd0f1bd7d6'){throw 'source hash mismatch'}
$x=Get-Content $p -Raw -Encoding utf8|ConvertFrom-Json
$x.results | ForEach-Object { [ordered]@{id=$_.prompt_id;condition=$_.condition;text=$_.text} } | ConvertTo-Json -Compress -Depth 4
