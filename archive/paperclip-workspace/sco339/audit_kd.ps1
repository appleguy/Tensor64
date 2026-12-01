$ErrorActionPreference='Stop'
$script='N:\Paperclip\workspaces\tensor64\sco339\text_repetition_audit_v2.py'
$root='E:\Tensor64\sco339_eval_20261101\GPU2_KD_GENERATION_V2_20261102_01'
& 'C:\Users\Tech\AppData\Local\Programs\Python\Python312\python.exe' $script --input (Join-Path $root 'KD_20PROMPT_TEXT.json') --expect-sha256 '3acb46c82eb2c743dfd3f04a085c7b10982fc79055809b3d9607c8c86bcd12c6' --arm KD --out (Join-Path $root 'KD_REPETITION_AUDIT_V2.json')
if($LASTEXITCODE -ne 0){throw "Audit exit $LASTEXITCODE"}
Get-FileHash (Join-Path $root 'KD_REPETITION_AUDIT_V2.json') -Algorithm SHA256 | Select-Object Path,Hash | ConvertTo-Json -Compress
