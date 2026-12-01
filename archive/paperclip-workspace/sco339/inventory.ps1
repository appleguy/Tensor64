$ErrorActionPreference='Stop'
$paths=@('F:\t64q1','T:\z-scratch\t64q1','E:\Tensor64\sco165\inputs_v3_UNCLEAN\tokenizer.json','E:\Tensor64\runs\lightning16k_ce_control_seed1996_20261029\final.pt','E:\Tensor64\runs\lfm8b_lightning16k_kd_seed1996_20261029_v1\final.pt')
foreach($p in $paths){if(Test-Path -LiteralPath $p){$i=Get-Item -LiteralPath $p;[ordered]@{path=$p;type=if($i.PSIsContainer){'dir'}else{'file'};bytes=if($i.PSIsContainer){$null}else{$i.Length}}|ConvertTo-Json -Compress}else{[ordered]@{path=$p;missing=$true}|ConvertTo-Json -Compress}}
foreach($p in @('F:\t64q1\runs','T:\z-scratch\t64q1\runs')){if(Test-Path $p){Get-ChildItem -LiteralPath $p -Directory -Filter '*cdb3*' | Select-Object -ExpandProperty FullName}}
