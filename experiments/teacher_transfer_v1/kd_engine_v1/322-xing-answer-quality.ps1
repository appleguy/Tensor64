# GPU0_QUEUE_NEED_BYTES=1073741824
$ErrorActionPreference='Stop'
$source='E:\Tensor64\teacher-answer-quality-code'
$root='E:\Tensor64\teacher-answer-quality-322-xing'
if (Test-Path $root) { throw "output directory exists: $root" }
$panel='E:\Tensor64\e3-mellum-v1\answer-bpb-panel.jsonl'
if ((Get-FileHash -Algorithm SHA256 $panel).Hash.ToLowerInvariant() -ne '5593b9d1ff926eaf3ad2ce0ed2e963d77a026144e80fa6c045985a5380aaecd1') { throw 'panel hash mismatch' }
$model='T:\Tensor64-TeacherModels\Xing4.0-29B-A4B-IQ4_NL\xing4_0-29b-IQ4_NL.gguf'
if ((Get-FileHash -Algorithm SHA256 $model).Hash.ToLowerInvariant() -ne '9c9c81cf83b6ce974d3440088318de83b727c0064124ca6c3c919289adadb4dd') { throw 'Xing model SHA mismatch' }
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
$env:CUDA_DEVICE_ORDER='PCI_BUS_ID'; $env:CUDA_VISIBLE_DEVICES='0'
$runtime='E:\z-build\llama-b12086-cuda124'; $env:PATH="$runtime;$env:PATH"; $env:T64_GGML_BACKEND_DIR=$runtime
$python='E:\z-build\tensor64-g2b-canary-venv\Scripts\python.exe'
$out=Join-Path $root 'answer-heads.json'
& $python (Join-Path $root 'kd_engine_v1\nemotron_single_reference.py') --server-exe (Join-Path $runtime 'llama-server.exe') --native (Join-Path $root 'batched_teacher_native.exe') --model $model --input $panel --out $out --port 19762 --chat-template-check generic --gpu-index 0 --answer-panel
if ($LASTEXITCODE -ne 0) { throw "Xing scorer failed: $LASTEXITCODE" }
& $python (Join-Path $root 'kd_engine_v1\teacher_answer_quality.py') --panel $panel --teacher xing --result $out --out (Join-Path $root 'answer-quality.json')
if ($LASTEXITCODE -ne 0) { throw "Xing quality summary failed: $LASTEXITCODE" }
