$ErrorActionPreference = 'Stop'
$repo = '\\10.77.0.2\NVM\AI_Coding_Projects\Tensor64'
$rel = 'missions/headrank-english-tokenizer-20261103/study-v2/qualification/'
$launch = 'F:\Tensor64\teacher_candidates\sco513-rankpair-20261103-execute-v1'
$result = Join-Path $launch 'result'
$r = Get-Content -LiteralPath (Join-Path $result 'RUN_RECEIPT.json') -Raw | ConvertFrom-Json
$pins = Get-Content -LiteralPath (Join-Path $repo ($rel + 'SOURCE_PINS_v1.json')) -Raw | ConvertFrom-Json
$actual = @()
foreach ($name in @('rank_pair_v1.py','rank_pair_core.py')) {
  $file = Join-Path 'F:\Tensor64\teacher_candidates\sco513-rank-cpu-tests-20261103-v2' ($rel + $name)
  $digest = (Get-FileHash -Algorithm SHA256 -LiteralPath $file).Hash.ToLower()
  $expected = $pins.files.($rel + $name)
  $actual += [ordered]@{path=$file; sha256=$digest; expected_sha256=$expected; equal=($digest -eq $expected)}
}
$artifacts = @()
foreach ($name in @('PREFLIGHT.json','RUN_RECEIPT.json','INITIAL_PRIVATE.pt','RANK128_PRIVATE.pt','RANK192_PRIVATE.pt')) {
  $file = Join-Path $result $name
  $digest = if ($name -eq 'INITIAL_PRIVATE.pt') {$r.initial_checkpoint_sha256} elseif ($name -eq 'RANK128_PRIVATE.pt') {$r.arms[0].checkpoint_sha256} elseif ($name -eq 'RANK192_PRIVATE.pt') {$r.arms[1].checkpoint_sha256} else {(Get-FileHash -Algorithm SHA256 -LiteralPath $file).Hash.ToLower()}
  $artifacts += [ordered]@{name=$name; bytes=(Get-Item -LiteralPath $file).Length; sha256=$digest}
}
$doc = [ordered]@{schema='sco513-rankpair-aggregate-v1'; evidence='HOST'; accepted_quality=$false; physical_n64=$false; collected_at_utc=[DateTime]::UtcNow.ToString('o'); private_root=$launch; started_at_utc=$r.started_at_utc; finished_at_utc=$r.finished_at_utc; elapsed_s=$r.elapsed_s; lease_holder=$r.lease_holder; lease_acquired_at_utc=$r.lease_acquired_at_utc; lease_released_at_utc=$r.lease_released_at_utc; canonical_lease_released=$r.canonical_lease_released; source_manifest_sha256=(Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $repo ($rel+'SOURCE_PINS_v1.json'))).Hash.ToLower(); executed_file_audit=$actual; historical_mellum16k=$r.source_tokenizer_is_historical_mellum16k_not_lightning_or_new_ascii; original_architecture=$r.original_architecture; training_graph_parameters=$r.training_graph_parameters; training_graph_buffers_bytes=$r.training_graph_buffers_bytes; vram_estimate_bytes=$r.vram_estimate_bytes; original_answer_bytes_per_arm=$r.per_arm_original_answer_bytes; original_prompt_bytes_per_arm=$r.per_arm_original_prompt_bytes; target_gpu=$r.target_gpu; target_uuid=$r.target_uuid; initial_state_sha256=$r.initial_state_sha256; initial_body_sha256=$r.initial_body_sha256; raw_byte_and_order_match=$r.raw_byte_and_order_match; head_operations_shape_matched=$r.head_operations_shape_matched; torch_version=$r.torch_version; arms=$r.arms; artifacts=$artifacts; failure_file_exists=(Test-Path -LiteralPath (Join-Path $result 'FAILURE.json')); log_hashes=[ordered]@{stdout=(Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $launch 'stdout.txt')).Hash.ToLower(); stderr=(Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $launch 'stderr.txt')).Hash.ToLower()}}
$out = Join-Path $launch 'AGGREGATE_v1.json'
if (Test-Path -LiteralPath $out) { throw 'Aggregate already exists; preserve original' }
$doc | ConvertTo-Json -Depth 18 | Set-Content -LiteralPath $out -Encoding utf8NoBOM
$doc | ConvertTo-Json -Depth 18
