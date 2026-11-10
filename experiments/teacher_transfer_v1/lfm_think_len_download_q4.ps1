$ErrorActionPreference = 'Stop'
$modelRoot = 'E:\z-models\LFM2.5-8B-A1B-GGUF'
$destination = Join-Path $modelRoot 'LFM2.5-8B-A1B-Q4_K_M.gguf'
$partial = "$destination.partial"
$expectedBytes = [int64]5155564768
$expectedSha256 = '4923ec14f06b968b74d663e5949867d2d9c3bf13a20b8be1a9f9af39989b2bb0'
$url = 'https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/49c14831707011e64d70b2ebd8462ba08d608434/LFM2.5-8B-A1B-Q4_K_M.gguf?download=true'
$reserveBytes = [int64](20 * 1GB)

if ((Get-PSDrive E).Free -lt ($expectedBytes + $reserveBytes)) {
    throw 'Insufficient E: free space to download while preserving the 20 GiB reserve.'
}
New-Item -ItemType Directory -Path $modelRoot -Force | Out-Null
if (Test-Path -LiteralPath $destination) {
    $existing = Get-Item -LiteralPath $destination
    $hash = (Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($existing.Length -ne $expectedBytes -or $hash -ne $expectedSha256) {
        throw 'Destination exists but does not match the vendor-pinned artifact; refusing to overwrite.'
    }
} else {
    & curl.exe --fail --location --retry 6 --retry-all-errors --connect-timeout 30 --continue-at - --output $partial $url
    if ($LASTEXITCODE -ne 0) { throw "curl.exe failed with exit code $LASTEXITCODE; partial download retained." }
    $download = Get-Item -LiteralPath $partial
    if ($download.Length -ne $expectedBytes) { throw "Unexpected downloaded size: $($download.Length). Partial retained." }
    $hash = (Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($hash -ne $expectedSha256) { throw "Unexpected SHA-256: $hash. Partial retained." }
    Move-Item -LiteralPath $partial -Destination $destination
}
$final = Get-Item -LiteralPath $destination
[pscustomobject]@{
    path = $destination
    bytes = $final.Length
    sha256 = $hash
    E_free_bytes = (Get-PSDrive E).Free
    reserve_bytes = $reserveBytes
} | ConvertTo-Json -Compress
