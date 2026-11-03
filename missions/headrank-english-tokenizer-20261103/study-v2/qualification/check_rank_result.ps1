$ErrorActionPreference = 'Stop'
$base = 'F:\Tensor64\teacher_candidates'
$roots = @(Get-ChildItem -LiteralPath $base -Directory | Where-Object {$_.Name -like 'sco513-rankpair-*'})
foreach ($root in $roots) {
  $out = Join-Path $root.FullName 'result'
  [ordered]@{root=$root.FullName; files=@(Get-ChildItem -LiteralPath $root.FullName -File | Select-Object Name,Length); result_exists=(Test-Path -LiteralPath $out)} | ConvertTo-Json -Depth 3
  foreach ($name in @('PREFLIGHT.json','FAILURE.json','RUN_RECEIPT.json')) {
    $file = Join-Path $out $name
    if (Test-Path -LiteralPath $file) {
      $doc = Get-Content -LiteralPath $file -Raw | ConvertFrom-Json
      $doc | Select-Object schema,type,message,target_gpu,training_graph_parameters,vram_estimate_bytes,per_arm_original_answer_bytes,accepted_quality,canonical_lease_released,started_at_utc,finished_at_utc | ConvertTo-Json
    }
  }
  if (Test-Path -LiteralPath (Join-Path $root.FullName 'stdout.txt')) { Get-Content -LiteralPath (Join-Path $root.FullName 'stdout.txt') -Tail 12 }
  if (Test-Path -LiteralPath (Join-Path $root.FullName 'stderr.txt')) { Get-Content -LiteralPath (Join-Path $root.FullName 'stderr.txt') -Tail 10 }
}
@(Get-CimInstance Win32_Process | Where-Object {$_.Name -like 'python*' -and $_.CommandLine -match 'rank_pair_v1'} | Select-Object ProcessId,Name) | ConvertTo-Json
[ordered]@{observed_at_utc=[DateTime]::UtcNow.ToString('o'); run_roots=$roots.Count; readonly=$true} | ConvertTo-Json
