param(
    [Parameter(Mandatory = $true)][int]$ProcessId,
    [Parameter(Mandatory = $true)][string]$ProgressPath,
    [ValidateRange(1, 86400)][int]$WindowSeconds = 60
)

$ErrorActionPreference = 'Stop'

function Get-TokenCount {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "Progress file not found: $Path"
    }
    $last = Get-Content -LiteralPath $Path -Tail 1 | ConvertFrom-Json
    if ($null -eq $last.tokens_seen) {
        throw "Last progress record has no tokens_seen: $Path"
    }
    return [long]$last.tokens_seen
}

function Get-ProcessSample {
    param([int]$Id)
    $process = Get-Process -Id $Id
    return [pscustomobject]@{
        cpu_seconds = [double]$process.CPU
        threads = [int]$process.Threads.Count
    }
}

$start = Get-ProcessSample -Id $ProcessId
$tokensStart = Get-TokenCount -Path $ProgressPath
Start-Sleep -Seconds $WindowSeconds
$end = Get-ProcessSample -Id $ProcessId
$tokensEnd = Get-TokenCount -Path $ProgressPath

$cpuSeconds = $end.cpu_seconds - $start.cpu_seconds
$tokens = $tokensEnd - $tokensStart
$cpuPerMillion = $null
if ($tokens -gt 0) {
    $cpuPerMillion = $cpuSeconds * 1000000.0 / $tokens
}

[pscustomobject]@{
    pid = $ProcessId
    window_seconds = $WindowSeconds
    cpu_seconds_start = $start.cpu_seconds
    cpu_seconds_end = $end.cpu_seconds
    cpu_seconds_delta = $cpuSeconds
    threads_start = $start.threads
    threads_end = $end.threads
    tokens_start = $tokensStart
    tokens_end = $tokensEnd
    tokens_delta = $tokens
    cpu_seconds_per_1m_tokens = $cpuPerMillion
} | ConvertTo-Json -Depth 3
