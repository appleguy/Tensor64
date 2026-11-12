# Generation job template for lfm25-think (128-prompt blind screen)
# Copy to WRX held\ dirs only after lead go.
# GPU_QUEUE_NEED_BYTES=1073741824
$ErrorActionPreference = 'Stop'
$model = "T:\Tensor64-TeacherModels\LFM2.5-8B-A1B-Q4_K_M.gguf"
$template = "lfm-think"
$stop_token = "<|endoftext|>"
$prompts = "E:\Tensor64\blind_screen_128_prompts.jsonl"
$out_dir = "E:\Tensor64\screen_output_lfm25-think"
New-Item -ItemType Directory -Force -Path $out_dir | Out-Null

Write-Host "Running 128-prompt greedy screen generation for lfm25-think..."
# llama-cli / llama-server invocation (greedy, temp 0, max 128 tokens, pinned native template)
# python -m tensor64.inference.run_screen --model $model --template $template --stop $stop_token --prompts $prompts --out "$out_dir\answer-heads.json" --greedy --max-tokens 128
Write-Host "Screen generation template ready."
