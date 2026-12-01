$ErrorActionPreference='Stop'
$script='N:\Paperclip\workspaces\tensor64\sco339\text_repetition_audit_v2.py'
if((Get-FileHash -LiteralPath $script -Algorithm SHA256).Hash.ToLowerInvariant() -ne '56986c792b5b60313b755dd748ce0b3838ba69a13cf605685f9f6508bc806fe3'){throw 'audit source hash mismatch'}
$root='E:\Tensor64\sco339_j4_20261102\EVAL_GPU1_V1'
$out=Join-Path $root '1997_KD_REPETITION_AUDIT.json'
if(Test-Path -LiteralPath $out){throw 'audit already exists'}
& 'E:\z-build\venv-teacher-bakeoff\Scripts\python.exe' $script --input (Join-Path $root '1997_KD_TEXT.json') --expect-sha256 '327d923cbfa7cd8b6a89591df3dde842229618710ef55116240e8030b6c409c0' --arm KD --out $out
if($LASTEXITCODE -ne 0){throw 'audit failed'}
[ordered]@{audit_sha256=(Get-FileHash -LiteralPath $out -Algorithm SHA256).Hash.ToLowerInvariant()}|ConvertTo-Json -Compress
