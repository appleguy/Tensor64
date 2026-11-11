# GPU1_QUEUE_NEED_BYTES=12290628576
$ErrorActionPreference='Stop'
$source='E:\Tensor64\kd-scorer-qwen36'
$root='E:\Tensor64\kd-scorer-single-qwen36-35b-a3b'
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
$model='E:\Tensor64\teacher_candidates\qwen3.6-35b-a3b-instruct-ud-q2-k-xl-v1\Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf'
if ((Get-FileHash -Algorithm SHA256 $model).Hash.ToLowerInvariant() -ne '96b9c0af5c77a4ecaabe3983175112b5ece763261c1ece12b2494b692a70dad7') { throw 'Qwen model hash mismatch' }
$input='E:\Tensor64\kd-teacher-speed-pass3\input.jsonl'
if ((Get-Content -LiteralPath $input).Count -ne 2500) { throw 'Qwen input window count mismatch' }
& $python (Join-Path $root 'kd_engine_v1\nemotron_single_reference.py') --server-exe (Join-Path $runtime 'llama-server.exe') --native (Join-Path $root 'batched_teacher_native.exe') --model $model --input $input --out (Join-Path $root 'qwen36-35b-a3b-single-results.json') --port 19742 --chat-template-check qwen
if ($LASTEXITCODE -ne 0) { throw "Qwen single scorer failed: $LASTEXITCODE" }
