$ErrorActionPreference='Stop'
$p='E:\Tensor64\cache\sco139\lightning16k_seed1996_snapshot_v1.json'
$expected='f00bbabb8bd2e18406cd3552286b89af5570191392709fcd6432bbd2ad2ab634'
if((Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expected){throw 'snapshot hash mismatch'}
$s=Get-Content -LiteralPath $p -Raw -Encoding utf8 | ConvertFrom-Json
if($s.role -ne 'train' -or $s.label -ne 'UNCLEAN'){throw 'role mismatch'}
$count=0;$bad=@();$total=0;$cursor=0
foreach($sh in $s.shards){
 if($sh.micro_lo -ne $cursor){throw 'non-contiguous shards'}
 foreach($entry in @($sh.meta,$sh.payload)){
  $file=[IO.Path]::GetFullPath((Join-Path (Split-Path $p) $entry.path))
  if(!(Test-Path -LiteralPath $file)){$bad+=@{path=$file;error='missing'};continue}
  $h=(Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLowerInvariant()
  if($h -ne $entry.sha256){$bad+=@{path=$file;error='sha mismatch'}}
  $total+=(Get-Item -LiteralPath $file).Length;$count++
 }
 $cursor=$sh.micro_hi
}
[ordered]@{label='UNCLEAN';snapshot_sha256=$expected;role=$s.role;shards=@($s.shards).Count;filesChecked=$count;totalBytes=$total;firstMicro=0;lastMicroExclusive=$cursor;bad=$bad;utc=[DateTime]::UtcNow.ToString('o')} | ConvertTo-Json -Depth 5 -Compress
if($bad.Count -gt 0){exit 1}
