$ErrorActionPreference='Stop'
$paths=[ordered]@{
 'replay_x'='E:\Tensor64\sco165\inputs_v3_UNCLEAN\replay\x.npy'
 'replay_y'='E:\Tensor64\sco165\inputs_v3_UNCLEAN\replay\y.npy'
 'replay_left'='E:\Tensor64\sco165\inputs_v3_UNCLEAN\replay\left.npy'
 'tokenizer'='E:\Tensor64\sco165\inputs_v3_UNCLEAN\tokenizer.json'
 'architecture'='E:\Tensor64\sco165\source_v2\experiments\teacher_transfer_v1\lightning16k_moe_engram_rank128_arch_draft_v1.json'
 'python'='E:\z-build\venv-teacher-bakeoff\Scripts\python.exe'
}
$result=[ordered]@{}
foreach($key in $paths.Keys){$p=$paths[$key];$item=Get-Item -LiteralPath $p;$result[$key]=[ordered]@{path=$p;bytes=$item.Length;sha256=(Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLowerInvariant()}}
$result | ConvertTo-Json -Depth 4 -Compress
