# GPU1_QUEUE_NEED_BYTES=4294967296
$ErrorActionPreference='Stop'
$env:CUDA_DEVICE_ORDER='PCI_BUS_ID'; $env:CUDA_VISIBLE_DEVICES='1'
$root='E:\Tensor64\kd-scorer-batch'; $out='E:\Tensor64\e2b-mellum'
$runtime='E:\z-build\llama-b12086-cuda124'; $env:PATH="$runtime;$env:PATH"; $env:T64_GGML_BACKEND_DIR=$runtime
$python='E:\z-build\tensor64-g2b-canary-venv\Scripts\python.exe'
$model='E:\Tensor64\teacher_candidates\mellum2_12b_instruct_q8_v1\Mellum2-12B-A2.5B-Instruct-Q8_0.gguf'
if ((Get-FileHash -Algorithm SHA256 $model).Hash.ToLowerInvariant() -ne '273d13d353607111534c5c2beace7d89b8f0ebe259db56ee0878e5c5bb79e7a2') { throw 'Mellum model hash mismatch' }
$result=Join-Path $out 'batched-e2b-results.json'
if (Test-Path $result) { throw "output already exists: $result" }
$server=Start-Process -PassThru -FilePath (Join-Path $runtime 'llama-server.exe') -ArgumentList @('--model',('"'+$model+'"'),'--host','127.0.0.1','--port','19692','--n-gpu-layers','0','--ctx-size','2048','--parallel','1','--jinja','--no-prefill-assistant') -RedirectStandardOutput (Join-Path $out 'cpu-server-retry-151.out') -RedirectStandardError (Join-Path $out 'cpu-server-retry-151.err')
try {
  $ready=$false
  for ($i=0; $i -lt 480; $i++) {
    if ($server.HasExited) { throw 'CPU template server exited' }
    try { if ((Invoke-RestMethod 'http://127.0.0.1:19692/health' -TimeoutSec 2).status -eq 'ok') { $ready=$true; break } } catch { }
    Start-Sleep -Milliseconds 500
  }
  if (-not $ready) { throw 'CPU template server startup timed out' }
  & $python (Join-Path $root 'kd_engine_v1\batched_teacher_scorer.py') --model $model --native (Join-Path $root 'batched_teacher_native.exe') --input (Join-Path $out 'stratified-windows.jsonl') --out $result --server 'http://127.0.0.1:19692' --gpu-index 1 --chat-template-check mellum --teacher-tokenizer (Join-Path $out 'teacher-tokenizer.json') --p16-tokenizer (Join-Path $out 'p16.json') --i12-tokenizer (Join-Path $out 'i12.json') --c16-tokenizer (Join-Path $out 'c16.json')
  if ($LASTEXITCODE -ne 0) { throw "Mellum scorer failed: $LASTEXITCODE" }
} finally { if (-not $server.HasExited) { Stop-Process -Id $server.Id -Force } }
