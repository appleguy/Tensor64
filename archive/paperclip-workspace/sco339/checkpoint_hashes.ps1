$ErrorActionPreference='Stop'
$paths=@('T:\z-scratch\t64q1\runs\t64lead_a2_cdb3moe\final.pt','E:\Tensor64\runs\lightning16k_ce_control_seed1996_20261029\final.pt','E:\Tensor64\runs\lfm8b_lightning16k_kd_seed1996_20261029_v1\final.pt')
foreach($p in $paths){$h=Get-FileHash -LiteralPath $p -Algorithm SHA256;[ordered]@{path=$p;sha256=$h.Hash.ToLowerInvariant()}|ConvertTo-Json -Compress}
