$ErrorActionPreference='Stop'
$root='E:\Tensor64\sco339_j4_20261102\EVAL_GPU1_V1'
$ce=Join-Path $root '1996_CE_BPB.json';$kd=Join-Path $root '1996_KD_BPB.json'
$pre='N:\Paperclip\workspaces\tensor64\sco339\j4_selection_preflight_v1.py'
$analyzer='N:\AI_Coding_Projects\Tensor64\experiments\teacher_transfer_v1\paired_student_selection_delta_v1.py'
$py='E:\z-build\venv-teacher-bakeoff\Scripts\python.exe'
if((Get-FileHash -LiteralPath $analyzer -Algorithm SHA256).Hash.ToLowerInvariant() -ne '0aa863eed4fb7a458102cbbc78fd61987f36d22fe082132035700d31873f974c'){throw 'analyzer drift'}
$cehash='13395acdf5752e36db8127a348ae64d6a85dbad3cb48c4f3fc81af45cec8fcfb';$kdhash='54595501e3802c7072e752b744f97a2a9fb245d7240b2c545312e6095d787cc7'
$out=Join-Path $root '1996_PAIRED_BPB.json'
if(Test-Path -LiteralPath $out){throw 'paired result exists'}
& $py $pre --ce $ce --ce-sha $cehash --kd $kd --kd-sha $kdhash
if($LASTEXITCODE -ne 0){throw 'receipt preflight failed'}
& $py $analyzer --ce $ce --kd $kd --expect-ce-sha $cehash --expect-kd-sha $kdhash --resamples 10000 --seed 20261101 --out $out
if($LASTEXITCODE -ne 0){throw 'paired analysis failed'}
[ordered]@{paired_receipt_sha256=(Get-FileHash -LiteralPath $out -Algorithm SHA256).Hash.ToLowerInvariant()} | ConvertTo-Json -Compress
