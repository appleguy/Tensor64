# GPU0_QUEUE_NEED_BYTES=21474836480
$ErrorActionPreference='Stop'
$env:CUDA_DEVICE_ORDER='PCI_BUS_ID'; $env:CUDA_VISIBLE_DEVICES='0'; $env:PYTHONDONTWRITEBYTECODE='1'

# Environment setup
$python='T:\z-scratch\t64q1\torch_upgrade_20261020\venv\Scripts\python.exe'
if (-not (Test-Path $python)) {
    $python='E:\z-build\tensor64-g2b-canary-venv\Scripts\python.exe'
}
$runtime='E:\z-build\llama-b12086-cuda124'
$model='E:\Tensor64\teacher_candidates\mellum2_12b_instruct_q8_v1\Mellum2-12B-A2.5B-Instruct-Q8_0.gguf'
$expected_sha='273d13d353607111534c5c2beace7d89b8f0ebe259db56ee0878e5c5bb79e7a2'

# Verify GGUF hash with Get-FileHash only (no python zhash)
if (-not (Test-Path $model)) { throw "Model file missing: $model" }
$actual_sha=(Get-FileHash -Path $model -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actual_sha -ne $expected_sha) {
    throw "Model SHA-256 mismatch: got $actual_sha expected $expected_sha"
}

# Output and script directories
$root='E:\Tensor64\teacher_transfer_v1'
$out='E:\Tensor64\gpu0-queue\e2b-mellum-eval'
New-Item -ItemType Directory -Force -Path $out | Out-Null

$bench=Join-Path $root 'repo\experiments\teacher_transfer_v1\tokenizer_choice_v1\e2b_mellum_score.py'
if (-not (Test-Path $bench)) {
    $bench='E:\z-src\tensor64-g2b-canary\experiments\teacher_transfer_v1\tokenizer_choice_v1\e2b_mellum_score.py'
}

$tok='E:\Tensor64\tok-control-v1\refit-v3\bpe-12288\tokenizer.json'
$p1='E:\Tensor64\tok-control-v1\repo-inputs\p1_v1\tokenizer.json'

Write-Host "Starting E2b Mellum2 Instruct evaluation on GPU0..."
& $python $bench `
    --model $model `
    --runtime $runtime `
    --p16-tokenizer $p1 `
    --out (Join-Path $out 'e2b_mellum_score_results.json')
$code=$LASTEXITCODE
if ($code -ne 0) { throw "E2b Mellum evaluation failed with exit code $code" }

Write-Host "E2b Mellum2 Instruct evaluation finished successfully."
exit 0
