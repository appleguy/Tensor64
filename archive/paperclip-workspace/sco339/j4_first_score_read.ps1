$ErrorActionPreference='Stop'
$p='E:\Tensor64\sco339_j4_20261102\EVAL_GPU1_V1\1996_CE_BPB.json'
$x=Get-Content -LiteralPath $p -Raw -Encoding UTF8|ConvertFrom-Json
[ordered]@{sha256=(Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLowerInvariant();arm=$x.arm;checkpoint=$x.checkpoint_sha256;panel=$x.panel_manifest_sha256;documents=@($x.documents).Count;bytes=$x.bytes;bpb=$x.bits_per_byte;bootstrap=$x.bootstrap_95_percent;policy=$x.policy}|ConvertTo-Json -Compress
