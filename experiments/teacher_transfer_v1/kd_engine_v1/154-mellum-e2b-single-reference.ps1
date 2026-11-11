# GPU1_QUEUE_NEED_BYTES=2147483648
$ErrorActionPreference='Stop'
$source='E:\Tensor64\kd-scorer-batch'
$root='E:\Tensor64\e2b-mellum-single-154'
if (Test-Path $root) { throw "output directory exists: $root" }
New-Item -ItemType Directory -Path $root | Out-Null
Copy-Item (Join-Path $source 'kd_engine_v1') $root -Recurse
Copy-Item (Join-Path $source 'lightning30b_package') $root -Recurse
$native=Join-Path $root 'kd_engine_v1\batched_teacher_native.cpp'
$text=[IO.File]::ReadAllText($native)
$old='cp.n_ctx=uint32_t(max_prompt); cp.n_batch=uint32_t(max_prompt);'
if (-not $text.Contains($old) -or -not $text.Contains('cp.n_seq_max=1; cp.kv_unified=true;')) { throw 'native context settings changed' }
$text=$text.Replace($old,'cp.n_ctx=uint32_t(std::max<size_t>(512,max_prompt)); cp.n_batch=uint32_t(std::max<size_t>(512,max_prompt));').Replace('cp.n_ubatch=uint32_t(max_prompt);','cp.n_ubatch=uint32_t(std::max<size_t>(512,max_prompt));').Replace('cp.n_seq_max=1; cp.kv_unified=true;','cp.n_seq_max=1; cp.kv_unified=false;')
[IO.File]::WriteAllText($native,$text)
& (Join-Path $source 'build-wrx.ps1') -Root $root
$env:CUDA_DEVICE_ORDER='PCI_BUS_ID'; $env:CUDA_VISIBLE_DEVICES='1'
$runtime='E:\z-build\llama-b12086-cuda124'; $env:PATH="$runtime;$env:PATH"; $env:T64_GGML_BACKEND_DIR=$runtime
$python='E:\z-build\tensor64-g2b-canary-venv\Scripts\python.exe'
$model='E:\Tensor64\teacher_candidates\mellum2_12b_instruct_q8_v1\Mellum2-12B-A2.5B-Instruct-Q8_0.gguf'
if ((Get-FileHash -Algorithm SHA256 $model).Hash.ToLowerInvariant() -ne '273d13d353607111534c5c2beace7d89b8f0ebe259db56ee0878e5c5bb79e7a2') { throw 'Mellum model hash mismatch' }
& $python (Join-Path $root 'kd_engine_v1\nemotron_single_reference.py') --server-exe (Join-Path $runtime 'llama-server.exe') --native (Join-Path $root 'batched_teacher_native.exe') --model $model --input 'E:\Tensor64\e2b-mellum\stratified-windows.jsonl' --out (Join-Path $root 'mellum-e2b-single-results.json') --chat-template-check mellum
if ($LASTEXITCODE -ne 0) { throw "Mellum single scorer failed: $LASTEXITCODE" }
