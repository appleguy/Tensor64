$ErrorActionPreference = 'Stop'
$sourceFile = 'T:\z-scratch\t64q1\runs\t64lead_a2_cdb3moe\final.pt'
$destinationFile = 'N:\Tensor64-Private\working\head_rank_v1\inputs\a2-final.pt'
if (Test-Path -LiteralPath $destinationFile) { throw 'Destination exists; no overwrite' }
Copy-Item -LiteralPath $sourceFile -Destination $destinationFile -ErrorAction Stop
Get-Item -LiteralPath $destinationFile | Select-Object Length | ConvertTo-Json -Compress
