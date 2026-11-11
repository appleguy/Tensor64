# Task-scoped, repeatable admission gate. Never touches the trainer or other GPUs.
$ErrorActionPreference = 'Stop'
$root = 'E:\Tensor64\kd-teacher-speed-pass3'
$uuid = 'GPU-2032d9d2-0a99-8395-db50-f6351549c1e2'
$run = 'E:\Tensor64\g2b-runs-compiled\seed-1996-main'
$checkpoint = Join-Path $run 'final.pt'
$progress = Join-Path $run 'progress.json'
$status = Join-Path $root 'task-status.log'
if (Test-Path (Join-Path $root 'run-started')) { return }
if (-not (Test-Path -LiteralPath $checkpoint -PathType Leaf) -or -not (Test-Path -LiteralPath $progress -PathType Leaf)) { return }
$state = Get-Content -LiteralPath $progress -Raw | ConvertFrom-Json
if ($state.step -ne 21900 -or $state.checkpoint -ne 'final.pt') { return }
$trainers = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
    $_.CommandLine -like '*experiments.t64_quality.train_t64cs*' -and
    $_.CommandLine -like '*g2b-runs-compiled\seed-1996-main*'
})
if ($trainers.Count -ne 0) { return }
$apps = @(& nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits)
if ($LASTEXITCODE -ne 0) { throw 'nvidia-smi compute query failed' }
if (@($apps | Where-Object { $_.Trim().StartsWith($uuid + ',') }).Count -ne 0) { return }
$mem = @(& nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits)
if ($LASTEXITCODE -ne 0) { throw 'nvidia-smi memory query failed' }
$line = @($mem | Where-Object { $_.Trim().StartsWith($uuid + ',') })
if ($line.Count -ne 1 -or [int](($line[0] -split ',')[1].Trim()) -gt 512) { return }
# Exclusive create prevents repeated triggers from starting a second scorer.
$lock = [IO.File]::Open((Join-Path $root 'run-started'), 'CreateNew', 'Write', 'None')
$lock.Dispose()
Add-Content -LiteralPath $status -Value 'admitted: final.pt verified with progress step 21900, branch exited, GPU0 idle'
$python = 'E:\z-build\tensor64-g2b-canary-venv\Scripts\python.exe'
$model = 'E:\z-models\Nemotron35-Lightning30B-POST-IQ4XS-bartowski-f0eec226\NVIDIA-Nemotron-3.5-Lightning-30B-A3B-IQ4_XS.gguf'
try {
    & $python (Join-Path $root 'bench.py') --model $model --runtime 'E:\z-build\llama-b12086-cuda124' `
       --input (Join-Path $root 'input.jsonl') --student-tokenizer 'E:\Tensor64\g2b-prod-frozen\tokenizer.json' `
       --out (Join-Path $root 'output') 1>> (Join-Path $root 'bench.stdout') 2>> (Join-Path $root 'bench.stderr')
    Add-Content -LiteralPath $status -Value "scorer exit code $LASTEXITCODE"
} catch {
    Add-Content -LiteralPath $status -Value ("scorer launch error: " + $_.Exception.Message)
    throw
}
