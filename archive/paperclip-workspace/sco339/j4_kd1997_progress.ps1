$ErrorActionPreference='Stop'
$root='E:\Tensor64\sco339_j4_20261102\1997_KD'
$out=[ordered]@{time_utc=[datetime]::UtcNow.ToString('o');initial=$null;last_progress=$null;latest_present=$false;final_present=$false}
$p=Join-Path $root 'UNCLEAN_INITIAL_STATE.json'
if(Test-Path -LiteralPath $p){$out.initial=Get-Content -LiteralPath $p -Raw -Encoding UTF8 | ConvertFrom-Json}
$p=Join-Path $root 'progress.jsonl'
if(Test-Path -LiteralPath $p){$lines=@(Get-Content -LiteralPath $p -Tail 1);if($lines.Count -gt 0){$out.last_progress=$lines[-1] | ConvertFrom-Json}}
$out.latest_present=Test-Path -LiteralPath (Join-Path $root 'latest.pt')
$out.final_present=Test-Path -LiteralPath (Join-Path $root 'final.pt')
$out | ConvertTo-Json -Depth 10 -Compress
