$path = 'C:\Users\Tech\.local\share\z-agent-inference-v2\config.json'
$raw = [System.IO.File]::ReadAllText($path)
$before3090 = '--metrics --alias qwen3.8-27b-3090'
$after3090  = '--metrics --slot-save-path E:\\z-kvcache\\qwen --alias qwen3.8-27b-3090'
$before4090 = '--metrics --alias qwen3.8-27b-4090'
$after4090  = '--metrics --slot-save-path E:\\z-kvcache\\qwen --alias qwen3.8-27b-4090'
$c3 = ([regex]::Matches($raw, [regex]::Escape($before3090))).Count
$c4 = ([regex]::Matches($raw, [regex]::Escape($before4090))).Count
"matches 3090=$c3 4090=$c4"
if ($c3 -ne 1 -or $c4 -ne 1) { "ABORT: unexpected match counts"; exit 1 }
$raw = $raw.Replace($before3090, $after3090).Replace($before4090, $after4090)
# validate JSON before writing
try { $null = $raw | ConvertFrom-Json; "json valid" } catch { "JSON INVALID: $($_.Exception.Message)"; exit 1 }
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText($path, $raw, $utf8NoBom)
"written OK"
$check = (Get-Content $path -Raw | ConvertFrom-Json)
foreach ($m in @('qwen3.8-27b-3090','qwen3.8-27b-4090')) {
  $cmd = $check.models.$m.cmd
  if ($cmd -match 'slot-save-path') { "$m : slot-save-path PRESENT -> $($cmd.Substring($cmd.IndexOf('slot-save-path')-10,60))" } else { "$m : MISSING" }
}
