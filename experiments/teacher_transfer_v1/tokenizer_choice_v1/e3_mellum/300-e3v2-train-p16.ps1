# GPU0_QUEUE_NEED_BYTES=0
$ErrorActionPreference='Stop'
$env:CUDA_DEVICE_ORDER='PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES='0'
$env:PYTHONDONTWRITEBYTECODE='1'
$code='C:\Tensor64\e3v2-run-code'
$repo='E:\z-src\tensor64-g2b-canary'
$env:PYTHONPATH="$code;$repo"
$py='T:\z-scratch\t64q1\torch_upgrade_20261020\venv\Scripts\python.exe'
$trainer=Join-Path $code 'experiments\t64_quality\train_t64cs.py'
$folder=Join-Path $code 'experiments\teacher_transfer_v1\tokenizer_choice_v1\e3_mellum'
$spec=Join-Path $code 'spec.json'
$sha='4d35238bc2317d0ccd05e58410f99d20b714aa096c0a65628a62f81356eb21af'
$checks=@{
 $spec=$sha
 $trainer='53dabc71d2e636f2bec3bfe89a408f95c0657eaf35c00ea7986835cc17dd5c2b'
 (Join-Path $folder 'paired_sampler.py')='7d3592116ddafa6709b3c3f081d4f2441d6aca600286f981d052762770a3ce28'
 (Join-Path $folder 'paired_schedule.py')='a1e07ffa8f518b43e78c9be824db07c4d7d202382161049a2341567f0e33ec0e'
 (Join-Path $folder 'stream_documents.py')='77b7bca2cf6da2d31f45a9bfa0854a282a2c73585b1c2023a1a02e3b8f19e2c0'
}
foreach($path in $checks.Keys) { if((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant() -ne $checks[$path]) { throw "hash mismatch: $path" } }
if((Get-PSDrive E).Free -lt 20GB) { throw 'E: reserve unavailable' }
if((Get-PSDrive C).Free -lt 20GB) { throw 'C: reserve unavailable' }
$save='C:\Tensor64\e3v2-train-1996-p16'
if(Test-Path -LiteralPath $save) { throw 'output already exists' }
Set-Location $repo
& $py $trainer --data-dir 'T:\z-scratch\t64q1\data_nr' --save-dir $save --tokenizer 'E:\Tensor64\e3-mellum-v1\inputs\p16' --arch-file 'E:\Tensor64\e3-mellum-v1\inputs\architecture-p16.json' --e3v2-spec $spec --e3v2-spec-sha $sha --e3v2-arm p16 --no-resume --seed 1996 --steps 2000 --batch-size 16 --seq-len 256 --grad-accum 64 --mix general=1 --no-persona-eval --device cuda --lr 0.002 --lr-schedule wsd --wsd-cooldown-frac 0.15 --min-lr-frac 0.1 --warmup 100 --qat-start-frac 0.85 --qat-bits 4 --qat-scale q15 --log-every 1 --val-every 999999 --ckpt-every 999999 --finite-guard abort --step-timing --torch-profile-dir (Join-Path $save 'profile') --torch-profile-step 20 --compile model --defer-telemetry --fused-ce chunked --pinned-prefetch --moe-fast compact --engram-vector-hash --device-telemetry --defer-stats --moe-telemetry-log-only --s2-no-sync --moe-dispatch static
if($LASTEXITCODE -ne 0) { throw "training failed: $LASTEXITCODE" }
$final=Join-Path $save 'final.pt'
if(!(Test-Path -LiteralPath $final -PathType Leaf) -or (Get-Item -LiteralPath $final).Length -eq 0) { throw 'final checkpoint missing' }
$latest=Join-Path $save 'latest.pt'
if(Test-Path -LiteralPath $latest -PathType Leaf) { Remove-Item -LiteralPath $latest }
exit 0
