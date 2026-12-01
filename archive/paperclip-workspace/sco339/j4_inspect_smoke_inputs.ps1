$ErrorActionPreference='Stop'
$p='E:\Tensor64\sco339_eval_20261101\UNCLEAN_J4_ARM_SPECS_V1.json'
$j=Get-Content -LiteralPath $p -Raw -Encoding UTF8 | ConvertFrom-Json
$a=$j.arms[1]
[ordered]@{arm=$a.arm;seed=$a.seed;trainer_argv=$a.trainer_argv;save_dir=$a.save_dir} | ConvertTo-Json -Depth 8 -Compress
