# GPU1_QUEUE_NEED_BYTES=1073741824
$ErrorActionPreference='Stop'
$source='E:\Tensor64\teacher-answer-quality-code'
$root='E:\Tensor64\teacher-answer-quality-323-granite'
if (Test-Path $root) { throw "output directory exists: $root" }
$panel='E:\Tensor64\e3-mellum-v1\answer-bpb-panel.jsonl'
if ((Get-FileHash -Algorithm SHA256 $panel).Hash.ToLowerInvariant() -ne '5593b9d1ff926eaf3ad2ce0ed2e963d77a026144e80fa6c045985a5380aaecd1') { throw 'panel hash mismatch' }
$model='T:\Tensor64-TeacherModels\granite-4.1-3b-instruct-Q4_K_M\granite-4.1-3b-Q4_K_M.gguf'
if ((Get-FileHash -Algorithm SHA256 $model).Hash.ToLowerInvariant() -ne '662b0626cd58f443baea23559b469df6576a81d349649c59413b36a9fb32eb29') { throw 'Granite model SHA mismatch' }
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
$out=Join-Path $root 'answer-heads.json'
& $python (Join-Path $root 'kd_engine_v1\nemotron_single_reference.py') --server-exe (Join-Path $runtime 'llama-server.exe') --native (Join-Path $root 'batched_teacher_native.exe') --model $model --input $panel --out $out --port 19763 --chat-template-check generic --gpu-index 1 --answer-panel
if ($LASTEXITCODE -ne 0) { throw "Granite scorer failed: $LASTEXITCODE" }
& $python (Join-Path $root 'kd_engine_v1\teacher_answer_quality.py') --panel $panel --teacher granite --result $out --out (Join-Path $root 'answer-quality.json')
if ($LASTEXITCODE -ne 0) { throw "Granite quality summary failed: $LASTEXITCODE" }
