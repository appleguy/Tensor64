# GPU1_QUEUE_NEED_BYTES=2147483648
$ErrorActionPreference='Stop'
$env:CUDA_DEVICE_ORDER='PCI_BUS_ID'; $env:CUDA_VISIBLE_DEVICES='1'
$root='E:\Tensor64\kd-scorer-batch'
$runtime='E:\z-build\llama-b12086-cuda124'
$env:PATH="$runtime;$env:PATH"; $env:T64_GGML_BACKEND_DIR=$runtime
$python='E:\z-build\tensor64-g2b-canary-venv\Scripts\python.exe'
$model='E:\z-models\Nemotron35-Lightning30B-POST-IQ4XS-bartowski-f0eec226\NVIDIA-Nemotron-3.5-Lightning-30B-A3B-IQ4_XS.gguf'
$out=Join-Path $root 'nemotron-five-window-diagnostic-150.json'
if (Test-Path $out) { throw "output already exists: $out" }
& $python (Join-Path $root 'kd_engine_v1\verify_batched_teacher.py') --server-exe (Join-Path $runtime 'llama-server.exe') --native (Join-Path $root 'batched_teacher_native.exe') --model $model --input 'E:\Tensor64\kd-teacher-speed-pass3\input.jsonl' --out $out --gpu-index 1
if ($LASTEXITCODE -ne 0) { throw "five-window comparison failed: $LASTEXITCODE" }
