$ErrorActionPreference='Stop'
$root='E:\Tensor64\sco339_eval_20261101\GPU1_STAGEA_V1_20261101_01'
foreach($name in @('CE','KD','8K')){
 $d=Get-Content (Join-Path $root ($name+'_BPB.json')) -Raw -Encoding utf8 | ConvertFrom-Json
 [ordered]@{arm=$name;bits_per_byte=$d.bits_per_byte;interval=$d.bootstrap_95_percent;docs=@($d.documents).Count;bytes=$d.bytes;tokens=(@($d.documents|Measure-Object -Property tokens -Sum)[0].Sum);policy=$d.policy;checkpoint=$d.checkpoint_sha256;tokenizer=$d.tokenizer_sha256} | ConvertTo-Json -Compress
}
