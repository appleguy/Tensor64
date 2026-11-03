# Metadata-only read of known original SCO-396 artifact directories.
$ErrorActionPreference = 'Stop'
$roots = @(
 'F:\Tensor64\teacher_candidates\t64-sco396-gpu1-source-aligned-train-20261103-run03',
 'F:\Tensor64\teacher_candidates\t64-sco396-mellum-student258-20261103-run01',
 'F:\Tensor64\teacher_candidates\t64-sco396-gpu2-real-byte-KD-paired-20261103-run02'
)
foreach ($root in $roots) {
  [ordered]@{root=$root; files=@(Get-ChildItem -LiteralPath $root -File | Select-Object Name,Length)} | ConvertTo-Json -Depth 3
}
$tc = 'F:\Tensor64\teacher_candidates'
@(Get-ChildItem -LiteralPath $tc -Directory | Where-Object {$_.Name -match 'tokenizer|mellum|selected'} | Select-Object Name) | ConvertTo-Json -Depth 2
