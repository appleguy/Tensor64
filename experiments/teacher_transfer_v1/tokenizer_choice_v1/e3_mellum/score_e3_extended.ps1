param([Parameter(Mandatory=$true)][string]$TrainerJob, [Parameter(Mandatory=$true)][string]$TrainerQueue, [Parameter(Mandatory=$true)][string]$Checkpoint, [Parameter(Mandatory=$true)][string]$Arm, [Parameter(Mandatory=$true)][string]$OutputName)
$ErrorActionPreference='Stop'
$root='E:\Tensor64\e3-mellum-v1'
$env:PYTHONPATH='E:\z-src\tensor64-g2b-canary'
$env:PYTHONDONTWRITEBYTECODE='1'
$py='T:\z-scratch\t64q1\torch_upgrade_20261020\venv\Scripts\python.exe'
$receipt="E:\Tensor64\$TrainerQueue-queue\done\$TrainerJob.exitcode"
if (!(Test-Path -LiteralPath $receipt) -or (Get-Content -LiteralPath $receipt -Raw).Trim() -ne '0') { throw "Training receipt missing or failed: $TrainerJob" }
if (!(Test-Path -LiteralPath $Checkpoint -PathType Leaf) -or (Get-Item -LiteralPath $Checkpoint).Length -eq 0) { throw "Final checkpoint missing: $Checkpoint" }
$out=Join-Path $root "answer-bpb-extended\$OutputName"
if (Test-Path -LiteralPath $out) { throw "Output already exists: $out" }
New-Item -ItemType Directory -Path $out | Out-Null
Set-Location $env:PYTHONPATH
& $py (Join-Path $root 'answer-bpb-code\answer_bpb.py') score --panel (Join-Path $root 'answer-bpb-panel.jsonl') --panel-sha256 '5593b9d1ff926eaf3ad2ce0ed2e963d77a026144e80fa6c045985a5380aaecd1' --checkpoint $Checkpoint --tokenizer (Join-Path $root "inputs\$Arm\tokenizer.json") --out (Join-Path $out 'answer-bpb.json') --profile (Join-Path $out 'answer-bpb-profile.json')
if ($LASTEXITCODE -ne 0) { throw "Scoring failed: $OutputName" }
