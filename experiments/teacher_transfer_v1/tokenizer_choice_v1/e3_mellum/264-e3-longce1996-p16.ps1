# GPU0_QUEUE_NEED_BYTES=2147483648
$ErrorActionPreference='Stop'
$env:CUDA_DEVICE_ORDER='PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES='0'
$env:PYTHONDONTWRITEBYTECODE='1'
$seed=1996
$arm='p16'
$root='E:\Tensor64\e3-mellum-v1'
$repo='E:\z-src\tensor64-g2b-canary'
$python='T:\z-scratch\t64q1\torch_upgrade_20261020\venv\Scripts\python.exe'
$trainer='E:\z-src\tensor64-g2b-canary\experiments\t64_quality\train_t64cs.py'
$replay=Join-Path 'C:\Tensor64\e3-mellum-v1' "ce-only-seed1996-long2000\$arm"
$tok=Join-Path $root "inputs\$arm"
$arch=Join-Path $root "inputs\architecture-$arm.json"
$saveRoot='C:\Tensor64\e3-mellum-v1'
New-Item -ItemType Directory -Force -Path $saveRoot | Out-Null
if ((Get-PSDrive C).Free -lt 20GB) { throw 'C: reserve unavailable' }
$save=Join-Path $saveRoot "train-ce-only-seed1996-long2000-$arm"
if ((Get-PSDrive E).Free -lt (22GB)) { throw 'E: reserve unavailable' }
if (Test-Path $save) { throw 'Output already exists' }
$m=Get-Content -LiteralPath (Join-Path $replay 'summary.json') -Raw | ConvertFrom-Json
if ((Get-FileHash -LiteralPath (Join-Path $replay 'g2b_replay_manifest.json') -Algorithm SHA256).Hash.ToLowerInvariant() -ne $m.replay_manifest_sha256) { throw 'Replay hash mismatch' }
if ($m.replay_manifest_sha256 -ne '481ece8b1934eea1e926c1c5bba99e6c86215552d92584e20a83925500c10a51') { throw 'Unexpected frozen replay' }
if ([int]$m.seed -ne $seed -or [int]$m.steps -le 0) { throw 'Invalid replay seed or steps' }
$baselineTokS=21325 # Prior E3 130-133 run, final reported padded tok/s.
Write-Output "Prior E3 baseline tok/s: $baselineTokS"
Set-Location $repo
& $python $trainer --data-dir $replay --save-dir $save --tokenizer $tok --arch-file $arch --window-replay $replay --g2b-window-replay-sha $m.replay_manifest_sha256 --seed $seed --steps $m.steps --batch-size 16 --seq-len 256 --grad-accum 32 --mix general=1 --no-persona-eval --device cuda --lr 0.002 --lr-schedule wsd --wsd-cooldown-frac 0.15 --min-lr-frac 0.1 --warmup 1117 --qat-start-frac 0.85 --qat-bits 4 --qat-scale q15 --log-every 1 --val-every 999999 --ckpt-every 999999 --finite-guard abort --step-timing --torch-profile-dir (Join-Path $save 'profile') --torch-profile-step 20 --compile model --defer-telemetry --fused-ce chunked --pinned-prefetch --moe-fast compact --engram-vector-hash --device-telemetry --defer-stats --moe-telemetry-log-only --s2-no-sync --moe-dispatch static
if ($LASTEXITCODE -ne 0) { throw "Training failed: $LASTEXITCODE" }
$final=Join-Path $save 'final.pt'
if (-not (Test-Path -LiteralPath $final -PathType Leaf) -or (Get-Item -LiteralPath $final).Length -eq 0) { throw 'Final checkpoint missing or empty' }
$latest=Join-Path $save 'latest.pt'
if (Test-Path -LiteralPath $latest -PathType Leaf) { Remove-Item -LiteralPath $latest }
$progress=Join-Path $save 'progress.jsonl'
if (Test-Path -LiteralPath $progress) { $last=Get-Content -LiteralPath $progress -Tail 1 | ConvertFrom-Json; Write-Output "Throughput comparison: current=$($last.tok_s) tok/s prior=$baselineTokS tok/s" }
exit 0
