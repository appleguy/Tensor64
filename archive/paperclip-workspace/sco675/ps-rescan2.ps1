(Get-Content C:\Users\Tech\.local\share\z-agent-inference-v2\native_windows_entry.py)[260..300]
"===EXE STRINGS==="
$bytes = [System.IO.File]::ReadAllBytes('C:\Users\Tech\.local\share\z-agent-inference-v2\llama-swap.exe')
$text = [System.Text.Encoding]::ASCII.GetString($bytes)
foreach ($pat in 'respawn','restart','exited','restarting','process died','crashed','relaunch') {
  $i = $text.IndexOf($pat)
  if ($i -ge 0) { "FOUND: $pat" } else { "absent: $pat" }
}
