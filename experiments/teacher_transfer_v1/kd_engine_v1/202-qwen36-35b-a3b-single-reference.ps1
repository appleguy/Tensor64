# GPU1_QUEUE_NEED_BYTES=2147483648
$ErrorActionPreference='Stop'
$source='E:\Tensor64\kd-scorer-qwen36'
$root='E:\Tensor64\kd-scorer-single-qwen36-35b-a3b-q4-k-m-202'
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
$model='E:\Tensor64\teacher_candidates\qwen3.6-35b-a3b-instruct-q4-k-m-v1\Qwen3.6-35B-A3B-UD-Q4_K_M.gguf'
if ((Get-FileHash -Algorithm SHA256 $model).Hash.ToLowerInvariant() -ne 'ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61') { throw 'Qwen model hash mismatch' }
$input='E:\Tensor64\kd-teacher-speed-pass3\input.jsonl'
if ((Get-Content -LiteralPath $input).Count -ne 2500) { throw 'Qwen input window count mismatch' }
# The harness checks thinking-off chat-template output for all 2500 windows before native scoring.
& $python (Join-Path $root 'kd_engine_v1\nemotron_single_reference.py') --server-exe (Join-Path $runtime 'llama-server.exe') --native (Join-Path $root 'batched_teacher_native.exe') --model $model --input $input --out (Join-Path $root 'qwen36-35b-a3b-q4-k-m-single-results.json') --port 19745 --chat-template-check qwen
if ($LASTEXITCODE -ne 0) { throw "Qwen single scorer failed: $LASTEXITCODE" }
