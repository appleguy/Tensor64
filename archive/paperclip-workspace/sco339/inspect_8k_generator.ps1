$ErrorActionPreference = 'Stop'
$root = 'E:\Tensor64\sco339_eval_20261101'
$src = Join-Path $root '8K_TEXT_CONTROL_SOURCE_V1_20261101\student_generate_8k_control_v1.py'
$original = Join-Path $root 'GPU2_KD_GENERATION_V2_20261102_01\student_generate_v1.py'
$control = Join-Path $root 'GPU2_8K_TEXT_CONTROL_V1_20261102_01'
$hash = (Get-FileHash -LiteralPath $src -Algorithm SHA256).Hash.ToLowerInvariant()
$lines = @(Select-String -LiteralPath $src -Pattern 'temperature|seed|greedy|max_new|prompt|load_checkpoint' | ForEach-Object { '{0}:{1}' -f $_.LineNumber,$_.Line.Trim() })
$result = [ordered]@{source_sha256=$hash; original_exists=(Test-Path -LiteralPath $original); config_lines=$lines; exit_exists=(Test-Path -LiteralPath (Join-Path $control 'EXIT.json'))}
ConvertTo-Json -InputObject $result -Depth 5 -Compress
