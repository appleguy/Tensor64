$ErrorActionPreference='Stop'
$root='E:\Tensor64\sco339_j4_20261102\EVAL_GPU1_V1'
$ce=Join-Path $root '1997_CE_BPB.json';$kd=Join-Path $root '1997_KD_BPB.json'
$pre='N:\Paperclip\workspaces\tensor64\sco339\j4_selection_preflight_v1.py'
$analyzer='N:\AI_Coding_Projects\Tensor64\experiments\teacher_transfer_v1\paired_student_selection_delta_v1.py'
$py='E:\z-build\venv-teacher-bakeoff\Scripts\python.exe'
if((Get-FileHash -LiteralPath $analyzer -Algorithm SHA256).Hash.ToLowerInvariant() -ne '0aa863eed4fb7a458102cbbc78fd61987f36d22fe082132035700d31873f974c'){throw 'analyzer drift'}
$cehash='a187ffd03f9f802900862ee81a8b2f942c5794cea51fb34254c6fd76e1ad2769';$kdhash='2b99bb6d9c649045ff771510f7e76b5a5e6907b5b2964df32bdc555a107156d8'
$out=Join-Path $root '1997_PAIRED_BPB.json'
if(Test-Path -LiteralPath $out){throw 'paired result exists'}
& $py $pre --ce $ce --ce-sha $cehash --kd $kd --kd-sha $kdhash
if($LASTEXITCODE -ne 0){throw 'receipt preflight failed'}
& $py $analyzer --ce $ce --kd $kd --expect-ce-sha $cehash --expect-kd-sha $kdhash --resamples 10000 --seed 20261101 --out $out
if($LASTEXITCODE -ne 0){throw 'paired analysis failed'}
[ordered]@{paired_receipt_sha256=(Get-FileHash -LiteralPath $out -Algorithm SHA256).Hash.ToLowerInvariant()} | ConvertTo-Json -Compress
