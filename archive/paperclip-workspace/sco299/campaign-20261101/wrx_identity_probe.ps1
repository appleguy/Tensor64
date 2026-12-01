$ErrorActionPreference = 'Stop'
try {
  $key = [IO.File]::ReadAllText('N:\AI_Agent_Runtime\state\runpod\api_key').Trim()
  $headers = @{ Authorization = "Bearer $key" }
  $body = @{query='query { myself { id } }'} | ConvertTo-Json -Compress
  $identity = Invoke-RestMethod -Uri 'https://api.runpod.io/graphql' -Method Post -Headers $headers -ContentType 'application/json' -Body $body -TimeoutSec 15
  if ($identity.errors -or -not $identity.data.myself.id) { throw 'identity_unavailable' }
  $sha = [Security.Cryptography.SHA256]::Create()
  $bytes = [Text.Encoding]::UTF8.GetBytes([string]$identity.data.myself.id)
  $digest = ([BitConverter]::ToString($sha.ComputeHash($bytes))).Replace('-','').ToLowerInvariant()
  $pods = Invoke-RestMethod -Uri 'https://api.runpod.io/v2/pods' -Headers $headers -TimeoutSec 15
  if ($null -eq $pods -or $pods -isnot [array]) { throw 'pod_list_shape_unverified' }
  @{ identity_sha256=$digest; pod_list_read='ok'; pod_count=$pods.Count; label='UNCLEAN'; utc=[DateTime]::UtcNow.ToString('o') } | ConvertTo-Json -Compress
} catch {
  @{ status='read_failed'; category=$_.Exception.GetType().Name; label='UNCLEAN' } | ConvertTo-Json -Compress
  exit 1
}
