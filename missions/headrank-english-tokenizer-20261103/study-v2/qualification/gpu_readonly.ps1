# Read-only resource snapshot; does not reserve, launch CUDA, stop, or change a device.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$gpuRaw = & nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.free,utilization.gpu,temperature.gpu,driver_version --format=csv,noheader,nounits
if ($LASTEXITCODE -ne 0) { throw 'nvidia-smi GPU query failed' }
$gpus = @($gpuRaw | ConvertFrom-Csv -Header index,uuid,name,used_mib,free_mib,util_pct,temp_c,driver | ForEach-Object {
  [ordered]@{index=[int]$_.index.Trim(); uuid=$_.uuid.Trim(); name=$_.name.Trim(); used_mib=[int]$_.used_mib.Trim(); free_mib=[int]$_.free_mib.Trim(); util_pct=[int]$_.util_pct.Trim(); temp_c=[int]$_.temp_c.Trim(); driver=$_.driver.Trim()}
})
$leasePath = '\\10.77.0.2\NVM\AI_Agent_Runtime\state\wrx80\gpu-lease.tsv'
$leases = @(Get-Content -LiteralPath $leasePath | ForEach-Object {
  $v = $_.Split([char]9)
  if ($v.Count -eq 5 -and $v[0] -in @('1','2')) {
    [ordered]@{index=[int]$v[0]; holder=$v[1]; purpose=$v[2]; updated_at=$v[3]}
  }
})
$queues = @('T:\z-scratch\t64q1\queue\pending','T:\z-scratch\t64q1\queue\running') | ForEach-Object {
  [ordered]@{path=$_; exists=(Test-Path -LiteralPath $_ -PathType Container); count=@(Get-ChildItem -LiteralPath $_ -Force -ErrorAction Stop).Count}
}
$appsRaw = & nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory --format=csv,noheader
if ($LASTEXITCODE -ne 0) { throw 'nvidia-smi process query failed' }
$targetUUIDs = @($gpus | Where-Object {$_.index -in @(1,2)} | ForEach-Object {$_.uuid})
$apps = @($appsRaw | ConvertFrom-Csv -Header uuid,pid,name,used | Where-Object {$_.uuid.Trim() -in $targetUUIDs} | ForEach-Object {
  [ordered]@{uuid=$_.uuid.Trim(); pid=$_.pid.Trim(); name=[IO.Path]::GetFileName($_.name.Trim()); used=$_.used.Trim()}
})
$dev = @(Get-CimInstance Win32_PnPEntity | Where-Object { $_.PNPDeviceID -like 'PCI\VEN_10DE*' -and $_.PNPClass -eq 'Display' } | Select-Object Name,Status,ConfigManagerErrorCode)
[ordered]@{
  schema='sco513-readonly-gpu-snapshot-v1'
  observed_at_utc=[DateTime]::UtcNow.ToString('o')
  computer=$env:COMPUTERNAME
  gpus=$gpus
  target_gpu_leases=$leases
  target_compute_processes=$apps
  queues=@($queues)
  pause_all_present=(Test-Path -LiteralPath 'E:\Tensor64\runs\PAUSE_ALL')
  e_free_bytes=(Get-PSDrive -Name E).Free
  pnp_display_devices=$dev
  mutated_state=$false
} | ConvertTo-Json -Depth 6
