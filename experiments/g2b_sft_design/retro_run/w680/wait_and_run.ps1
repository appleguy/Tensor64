# Start the D512 resume the moment the W680 teacher job (nemogen.bat) exits and the 3090 is free. Never touches the teacher.
$log = 'C:\w680\t52\nemo_gen.log'
$out = 'C:\w680\d512\run.log'
while ($true) {
  $done = (Get-Content $log -ErrorAction SilentlyContinue | Select-String -Pattern '^exit ' -Quiet)
  $mem = [int](nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits)
  if ($done -and $mem -lt 2000) { break }
  Start-Sleep -Seconds 15
}
Add-Content 'C:\w680\d512\wait.log' ("started " + (Get-Date -Format o) + " gpu0_mem=" + $mem)
cmd /c "C:\w680\d512\run_retro_w680.bat >> $out 2>&1"
