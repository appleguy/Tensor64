# GPU1_QUEUE_NEED_BYTES=1073741824
$ErrorActionPreference='Stop'
$env:CUDA_DEVICE_ORDER='PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$root='E:\Tensor64\e3-mellum-v1'
$python='T:\z-scratch\t64q1\torch_upgrade_20261020\venv\Scripts\python.exe'
$server='E:\z-build\llama-b12086-cuda124\llama-server.exe'
$model='E:\Tensor64\teacher_candidates\mellum2_12b_instruct_q8_v1\Mellum2-12B-A2.5B-Instruct-Q8_0.gguf'
$kept='E:\Tensor64\e3-mellum-v1\inputs\kept.jsonl'
$script='E:\Tensor64\e3-mellum-v1\inputs\generate_seqkd-retry.py'
$prior='E:\Tensor64\e3-mellum-v1\generation-v1\generated.jsonl'
$priorSha='fa81f945effc871cb90bf555c157dc2ae467171081bc8e153d02db2d62212430'
$out='E:\Tensor64\e3-mellum-v1\generation-v2-retry640'
if ((Get-PSDrive E).Free -lt (20GB + 1GB)) { throw 'E: reserve unavailable' }
foreach ($f in @($python,$server,$model,$kept,$script,$prior)) { if (-not (Test-Path -LiteralPath $f -PathType Leaf)) { throw "Missing input: $f" } }
$modelSha=(Get-FileHash -LiteralPath $model -Algorithm SHA256).Hash.ToLowerInvariant()
if ($modelSha -ne '273d13d353607111534c5c2beace7d89b8f0ebe259db56ee0878e5c5bb79e7a2') { throw 'Model hash mismatch' }
if ((Get-FileHash -LiteralPath $kept -Algorithm SHA256).Hash.ToLowerInvariant() -ne 'f3d14657583c5ca6028a4629a0854b9c9fa306634bc59b7fc55e5756cc6b1491') { throw 'Prompt hash mismatch' }
if ((Get-FileHash -LiteralPath $script -Algorithm SHA256).Hash.ToLowerInvariant() -ne '99010f0396cfbfc7511560dcd96b588f8460c76155a1a07191459290abd29b26') { throw 'Generation script hash mismatch' }
if ((Get-FileHash -LiteralPath $prior -Algorithm SHA256).Hash.ToLowerInvariant() -ne $priorSha) { throw 'Prior generation hash mismatch' }
$serverSha=(Get-FileHash -LiteralPath $server -Algorithm SHA256).Hash.ToLowerInvariant()
& $python $script --kept $kept --model $model --server $server --out $out --model-sha $modelSha --server-sha $serverSha --parallel 4 --prior $prior --prior-sha $priorSha --max-tokens 640
if ($LASTEXITCODE -ne 0) { throw "Generation failed: $LASTEXITCODE" }
exit 0
