$ErrorActionPreference='Stop'
$m=Get-Content 'E:\Tensor64\sco266\eval_stagea_20261030T0500Z\data\selection_manifest.json' -Raw | ConvertFrom-Json
$m | Select-Object label,data_role,documents,unique_utf8_bytes | ConvertTo-Json -Compress
$m.documents_manifest[0].PSObject.Properties.Name
Get-FileHash 'E:\Tensor64\corpus-cache\frozen8k_tokenizer_with_metadata_v1\tokenizer.json' -Algorithm SHA256 | Select-Object Path,Hash | ConvertTo-Json -Compress
