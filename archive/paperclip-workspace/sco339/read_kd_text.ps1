$ErrorActionPreference='Stop'
$p='E:\Tensor64\sco339_eval_20261101\GPU2_KD_GENERATION_V2_20261102_01\KD_20PROMPT_TEXT.json'
$d=Get-Content -LiteralPath $p -Raw -Encoding utf8 | ConvertFrom-Json
[ordered]@{arm=$d.arm;label=$d.label;checkpoint=$d.checkpoint_sha256;prompts=$d.prompt_rubric_sha256;count=@($d.results).Count;results=@($d.results | Select-Object prompt_id,prompt,condition,text,ended_eos)} | ConvertTo-Json -Depth 5 -Compress
