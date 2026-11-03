# Native Windows CPU-only tests, isolated source snapshot. No CUDA or lease mutation.
$ErrorActionPreference = 'Stop'
$repo = '\\10.77.0.2\NVM\AI_Coding_Projects\Tensor64'
$rel = 'missions\headrank-english-tokenizer-20261103\study-v2\qualification'
$manifest = Get-Content -LiteralPath (Join-Path $repo "$rel\SOURCE_PINS_v1.json") -Raw | ConvertFrom-Json
$dest = 'F:\Tensor64\teacher_candidates\sco513-rank-cpu-tests-20261103-v2'
if (Test-Path -LiteralPath $dest) { throw 'Never overwrite prior CPU test evidence' }
New-Item -ItemType Directory -Path $dest | Out-Null
foreach ($prop in $manifest.files.PSObject.Properties) {
  $relative = $prop.Name.Replace('/', '\')
  $src = Join-Path $repo $relative
  if ((Get-FileHash -Algorithm SHA256 -LiteralPath $src).Hash.ToLower() -ne $prop.Value) { throw "Source drift $relative" }
  $dst = Join-Path $dest $relative
  New-Item -ItemType Directory -Force -Path (Split-Path $dst) | Out-Null
  Copy-Item -LiteralPath $src -Destination $dst
}
foreach ($relative in @('experiments\__init__.py','experiments\t64_quality\__init__.py')) {
  [IO.File]::WriteAllText((Join-Path $dest $relative), '')
}
$env:CUDA_VISIBLE_DEVICES = ''
$env:PYTHONDONTWRITEBYTECODE = '1'
$python = 'C:\Users\Tech\AppData\Local\Programs\Python\Python312\python.exe'
$test = Join-Path $dest "$rel\test_rank_pair_v1.py"
& $python -B $test --repo $dest 1> (Join-Path $dest 'tests.stdout.txt') 2> (Join-Path $dest 'tests.stderr.txt')
$code = $LASTEXITCODE
Get-Content -LiteralPath (Join-Path $dest 'tests.stderr.txt') -Tail 36
[ordered]@{schema='sco513-rank-cpu-tests-v1'; exit_code=$code; finished_at_utc=[DateTime]::UtcNow.ToString('o'); root=$dest; no_gpu_launch=$true; stderr_sha256=(Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $dest 'tests.stderr.txt')).Hash.ToLower()} | ConvertTo-Json -Depth 3
exit $code
