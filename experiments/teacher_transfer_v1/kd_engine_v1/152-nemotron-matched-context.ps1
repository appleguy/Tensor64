# GPU1_QUEUE_NEED_BYTES=2147483648
$ErrorActionPreference='Stop'
$source='E:\Tensor64\kd-scorer-batch'
$root='E:\Tensor64\kd-scorer-batch-matched-152'
if (Test-Path $root) { throw "diagnostic directory already exists: $root" }
New-Item -ItemType Directory -Path $root | Out-Null
Copy-Item (Join-Path $source 'kd_engine_v1') $root -Recurse
Copy-Item (Join-Path $source 'lightning30b_package') $root -Recurse
$native=Join-Path $root 'kd_engine_v1\batched_teacher_native.cpp'
$text=[IO.File]::ReadAllText($native)
$old='cp.n_ctx=uint32_t(max_prompt); cp.n_batch=uint32_t(max_prompt);'
if (-not $text.Contains($old) -or -not $text.Contains('cp.n_seq_max=1; cp.kv_unified=true;')) { throw 'native context settings changed' }
$text=$text.Replace($old,'cp.n_ctx=512; cp.n_batch=512;').Replace('cp.n_ubatch=uint32_t(max_prompt);','cp.n_ubatch=512;').Replace('cp.n_seq_max=1; cp.kv_unified=true;','cp.n_seq_max=1; cp.kv_unified=false;')
[IO.File]::WriteAllText($native,$text)
$verify=Join-Path $root 'kd_engine_v1\verify_batched_teacher.py'
$text=[IO.File]::ReadAllText($verify)
if (-not $text.Contains("'cache_prompt':True")) { throw 'server cache setting changed' }
[IO.File]::WriteAllText($verify,$text.Replace("'cache_prompt':True","'cache_prompt':False"))
& (Join-Path $source 'build-wrx.ps1') -Root $root
$env:CUDA_DEVICE_ORDER='PCI_BUS_ID'; $env:CUDA_VISIBLE_DEVICES='1'
$runtime='E:\z-build\llama-b12086-cuda124'
$env:PATH="$runtime;$env:PATH"; $env:T64_GGML_BACKEND_DIR=$runtime
$python='E:\z-build\tensor64-g2b-canary-venv\Scripts\python.exe'
$model='E:\z-models\Nemotron35-Lightning30B-POST-IQ4XS-bartowski-f0eec226\NVIDIA-Nemotron-3.5-Lightning-30B-A3B-IQ4_XS.gguf'
& $python $verify --server-exe (Join-Path $runtime 'llama-server.exe') --native (Join-Path $root 'batched_teacher_native.exe') --model $model --input 'E:\Tensor64\kd-teacher-speed-pass3\input.jsonl' --out (Join-Path $root 'nemotron-diagnostic-152.json') --gpu-index 1
if ($LASTEXITCODE -ne 0) { throw "matched-context comparison failed: $LASTEXITCODE" }
