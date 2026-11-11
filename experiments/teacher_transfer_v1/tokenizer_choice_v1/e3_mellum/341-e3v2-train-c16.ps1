# GPU1_QUEUE_NEED_BYTES=0
$ErrorActionPreference='Stop'
$env:CUDA_DEVICE_ORDER='PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$code='C:\Tensor64\e3v2-resume-code'
$oldcode='C:\Tensor64\e3v2-run-code'
$repo='E:\z-src\tensor64-g2b-canary'
$env:PYTHONPATH="$code;$oldcode;$repo"
$py='T:\z-scratch\t64q1\torch_upgrade_20261020\venv\Scripts\python.exe'
$trainer=Join-Path $code 'experiments\t64_quality\train_t64cs.py'
$folder=Join-Path $code 'experiments\teacher_transfer_v1\tokenizer_choice_v1\e3_mellum'
$spec=Join-Path $oldcode 'spec.json'
$sha='4d35238bc2317d0ccd05e58410f99d20b714aa096c0a65628a62f81356eb21af'
$checks=@{
 $spec=$sha
 $trainer='9254b3b4e06d5478b7a51da592c73b13959f393537d3edd198a75d25b1d6836f'
 (Join-Path $folder 'paired_sampler.py')='2ba79c6cba9f345cb788752ad02b6f4d146c95136d4171548bbff3ea08ea186f'
 (Join-Path $folder 'paired_schedule.py')='a1e07ffa8f518b43e78c9be824db07c4d7d202382161049a2341567f0e33ec0e'
 (Join-Path $folder 'stream_documents.py')='77b7bca2cf6da2d31f45a9bfa0854a282a2c73585b1c2023a1a02e3b8f19e2c0'
 (Join-Path $folder 'replay_cursor.py')='7281c2f362a351c473617ea342be1f1cde546b34d99529b5348e9d85ceae9848'
 (Join-Path $folder 'one_ahead.py')='5b863d849fbad2dbecadc329b3ff950a86ec886a37083fb23be99275be4d9fa1'
 (Join-Path $folder 'resume_log.py')='b912dc6371c2e61793f2c9701578d7e1086db6862695aae03666d023780a86c6'
 (Join-Path $folder 'tokenizer_identity.py')='85cb495c0623e08c64af69f22abc9ee6b6d073d19bf118e7d62fd73d85be8bc0'
}
foreach($path in $checks.Keys) { if((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant() -ne $checks[$path]) { throw "hash mismatch: $path" } }
if((Get-PSDrive E).Free -lt 20GB) { throw 'E: reserve unavailable' }
if((Get-PSDrive C).Free -lt 20GB) { throw 'C: reserve unavailable' }
$save='C:\Tensor64\e3v2-relaunch-1996-c16'
$final=Join-Path $save 'final.pt'
if(Test-Path -LiteralPath $final -PathType Leaf) {
 & $py -c 'import sys,torch; c=torch.load(sys.argv[1],map_location="cpu",weights_only=False); assert c["step"]==2000 and c["e3v2_spec_sha256"]==sys.argv[2] and c["e3v2_arm"]==sys.argv[3] and c["model_state_dict"]' $final $sha 'c16'
 if($LASTEXITCODE -ne 0) { throw 'existing final failed validation' }
 foreach($name in @('latest.pt','latest.prev.pt')) { $path=Join-Path $save $name; if(Test-Path -LiteralPath $path -PathType Leaf) { Remove-Item -LiteralPath $path } }
 exit 0
}
Set-Location $repo
& $py $trainer --data-dir 'T:\z-scratch\t64q1\data_nr' --save-dir $save --tokenizer 'E:\Tensor64\e3-mellum-v1\inputs\c16' --arch-file 'E:\Tensor64\e3-mellum-v1\inputs\architecture-c16.json' --e3v2-spec $spec --e3v2-spec-sha $sha --e3v2-arm c16 --e3v2-resume --e3v2-checkpoint-every 250 --e3v2-prefetch --e3v2-global-target-ce --seed 1996 --steps 2000 --batch-size 16 --seq-len 256 --grad-accum 64 --mix general=1 --no-persona-eval --device cuda --lr 0.002 --lr-schedule wsd --wsd-cooldown-frac 0.15 --min-lr-frac 0.1 --warmup 100 --qat-start-frac 0.85 --qat-bits 4 --qat-scale q15 --log-every 1 --val-every 999999 --ckpt-every 999999 --finite-guard abort --step-timing --torch-profile-dir (Join-Path $save 'profile') --torch-profile-step 20 --compile model --defer-telemetry --fused-ce chunked --pinned-prefetch --moe-fast compact --engram-vector-hash --device-telemetry --defer-stats --moe-telemetry-log-only --s2-no-sync --moe-dispatch static
if($LASTEXITCODE -ne 0) { throw "training failed: $LASTEXITCODE" }
$final=Join-Path $save 'final.pt'
if(!(Test-Path -LiteralPath $final -PathType Leaf) -or (Get-Item -LiteralPath $final).Length -eq 0) { throw 'final checkpoint missing' }
$latest=Join-Path $save 'latest.pt'
if(Test-Path -LiteralPath $latest -PathType Leaf) { Remove-Item -LiteralPath $latest }
$previous=Join-Path $save 'latest.prev.pt'
if(Test-Path -LiteralPath $previous -PathType Leaf) { Remove-Item -LiteralPath $previous }
exit 0
