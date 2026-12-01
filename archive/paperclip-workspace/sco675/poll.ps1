try { $m = (Invoke-WebRequest -UseBasicParsing -TimeoutSec 10 "http://127.0.0.1:19120/metrics").Content | ConvertFrom-Json; $l = $m.live; Write-Output ("DS state=" + $l.state + " active=" + $l.active + " queued=" + $l.queued + " elapsed=" + [int]$l.elapsed_s + " gen=" + $l.generated + " pt=" + $l.prompt_tokens) } catch { Write-Output "DS ERR" }
foreach ($p in 19127,19128) {
  try {
    $sl = (Invoke-WebRequest -UseBasicParsing -TimeoutSec 10 "http://127.0.0.1:$p/slots").Content | ConvertFrom-Json
    foreach ($s in $sl) { Write-Output ("SLOT $p " + $s.id + " proc=" + $s.is_processing + " task=" + $s.id_task + " pt=" + $s.n_prompt_tokens + " pp=" + $s.n_prompt_tokens_processed + " cache=" + $s.n_prompt_tokens_cache + " mt=" + $s.params.max_tokens) }
  } catch { Write-Output "SLOT $p ERR" }
}
Get-ChildItem F:\z-tools\qwen-pool\logs\st-*-resp.json | ForEach-Object { Write-Output ("RESP " + $_.Name + " " + $_.Length) }
