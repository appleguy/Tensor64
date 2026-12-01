$ErrorActionPreference = 'Stop'
$root = 'E:\Tensor64\sco339_eval_20261101'
$dirs = @(Get-ChildItem -LiteralPath $root -Directory | Where-Object { $_.Name -match '8K|CONTROL' } | Select-Object -ExpandProperty FullName)
$out = foreach ($dir in $dirs) {
  $files = @(Get-ChildItem -LiteralPath $dir -File | Select-Object Name,Length,LastWriteTimeUtc)
  [ordered]@{ directory = $dir; files = $files }
}
ConvertTo-Json -InputObject @($out) -Depth 5 -Compress
