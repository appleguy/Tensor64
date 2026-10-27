param(
  [Parameter(Mandatory=$true)][string]$WriterExe,
  [Parameter(Mandatory=$true)][string]$ModelPath,
  [Parameter(Mandatory=$true)][string]$PreparedInputDir,
  [Parameter(Mandatory=$true)][string]$OutputPath,
  [string]$FullQPath = '',
  [ValidateRange(1,16384)][int]$TopK = 64,
  [ValidateRange(1,4)][int]$Threads = 4,
  [ValidateRange(0,999)][int]$GpuLayers = 999
)
$ErrorActionPreference = 'Stop'
$ExpectedP1 = 'c4400d846b23324cdbfe814af77fa44d677428b6497f811d23c400158a27572f'
$ManifestPath = Join-Path $PreparedInputDir 'manifest.json'
if (-not (Test-Path -LiteralPath $ManifestPath)) { throw "Prepared input manifest missing: $ManifestPath" }
$Manifest = Get-Content -LiteralPath $ManifestPath -Raw | ConvertFrom-Json
if ($Manifest.schema -ne 't64-lightning-cache-inputs-v2' -or $Manifest.source_p1_sha256 -ne $ExpectedP1) {
  throw 'Prepared inputs are not pinned to the frozen Lightning P1 map.'
}
if ([int]$Manifest.teacher_vocab -ne 131072 -or [int]$Manifest.student_vocab -ne 16384) {
  throw 'Prepared vocabulary widths do not match Lightning 131072 -> rebuilt-16K.'
}
foreach ($Name in @('projection.i32le','teacher_flags.u8','drop_reasons.u8','requests.bin')) {
  $Path = Join-Path $PreparedInputDir $Name
  $Expected = $Manifest.files.$Name
  if (-not $Expected) { throw "Manifest does not pin $Name" }
  $Actual = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
  if ($Actual -ne $Expected) { throw "Prepared input hash mismatch: $Name" }
}
foreach ($Path in @($OutputPath,($OutputPath + '.jsonl'),($OutputPath + '.run.log'),($OutputPath + '.receipt.json'))) {
  if (Test-Path -LiteralPath $Path) { throw "Refusing to overwrite existing cache output: $Path" }
}
if ($FullQPath) {
  $FullQAbs = [System.IO.Path]::GetFullPath($FullQPath)
  foreach ($Reserved in @($OutputPath,($OutputPath + '.jsonl'),($OutputPath + '.run.log'),($OutputPath + '.receipt.json'))) {
    if ($FullQAbs -ieq [System.IO.Path]::GetFullPath($Reserved)) { throw 'Full-q path collides with another run output.' }
  }
  if (Test-Path -LiteralPath $FullQAbs) { throw "Refusing to overwrite existing full-q output: $FullQAbs" }
  $FullQPath = $FullQAbs
}
$OutDir = Split-Path -Parent $OutputPath
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$RunLog = $OutputPath + '.run.log'
$WriterArgs = @(
  $ModelPath,
  (Join-Path $PreparedInputDir 'requests.bin'),
  (Join-Path $PreparedInputDir 'projection.i32le'),
  (Join-Path $PreparedInputDir 'teacher_flags.u8'),
  (Join-Path $PreparedInputDir 'drop_reasons.u8'),
  $Manifest.source_p1_sha256,
  [string]$Manifest.student_vocab,
  $OutputPath,
  [string]$TopK,
  [string]$Threads,
  [string]$GpuLayers
)
if ($FullQPath) { $WriterArgs += @('--full-q', $FullQPath) }
& $WriterExe @WriterArgs 2>&1 | Tee-Object -LiteralPath $RunLog
if ($LASTEXITCODE -ne 0) { throw "cache_writer failed: exit $LASTEXITCODE; log: $RunLog" }
$Sidecar = $OutputPath + '.jsonl'
if (-not (Test-Path -LiteralPath $Sidecar)) { throw "cache sidecar missing: $Sidecar" }
if ($FullQPath -and -not (Test-Path -LiteralPath $FullQPath)) { throw "full-q output missing: $FullQPath" }
$Route = 'llama.cpp backend; record exact backend/device from run log'
if ($GpuLayers -eq 0) { $Route = 'CPU' }
$Receipt = [ordered]@{
  schema = 't64-lightning-cache-run-receipt-v1'
  route = $Route
  top_k = $TopK
  payload_bytes_per_position = 4 * $TopK + 3
  threads = $Threads
  gpu_layers = $GpuLayers
  projection_sha256 = $Manifest.source_p1_sha256
  projection_meta_sha256 = $Manifest.projection_meta_sha256
  request_sha256 = $Manifest.request_sha256
  model_path = (Resolve-Path -LiteralPath $ModelPath).Path
  model_sha256 = (Get-FileHash -LiteralPath $ModelPath -Algorithm SHA256).Hash.ToLowerInvariant()
  writer_sha256 = (Get-FileHash -LiteralPath $WriterExe -Algorithm SHA256).Hash.ToLowerInvariant()
  cache_path = (Resolve-Path -LiteralPath $OutputPath).Path
  cache_sha256 = (Get-FileHash -LiteralPath $OutputPath -Algorithm SHA256).Hash.ToLowerInvariant()
  cache_bytes = (Get-Item -LiteralPath $OutputPath).Length
  sidecar_path = (Resolve-Path -LiteralPath $Sidecar).Path
  sidecar_sha256 = (Get-FileHash -LiteralPath $Sidecar -Algorithm SHA256).Hash.ToLowerInvariant()
  sidecar_bytes = (Get-Item -LiteralPath $Sidecar).Length
  run_log = (Resolve-Path -LiteralPath $RunLog).Path
}
if ($FullQPath) {
  $Receipt['full_q_path'] = (Resolve-Path -LiteralPath $FullQPath).Path
  $Receipt['full_q_sha256'] = (Get-FileHash -LiteralPath $FullQPath -Algorithm SHA256).Hash.ToLowerInvariant()
  $Receipt['full_q_bytes'] = (Get-Item -LiteralPath $FullQPath).Length
}
$ReceiptPath = $OutputPath + '.receipt.json'
$Receipt | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $ReceiptPath -Encoding utf8
Write-Output "cache receipt: $ReceiptPath"
