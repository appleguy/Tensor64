$ErrorActionPreference='Stop'
$m=Get-Content 'T:\z-scratch\t64q1\runs\t64lead_a2_cdb3moe\run_meta.json' -Raw | ConvertFrom-Json
$m.PSObject.Properties.Name
Get-Content 'T:\z-scratch\t64q1\runs\t64lead_a2_cdb3moe\receipt.json' -Raw
