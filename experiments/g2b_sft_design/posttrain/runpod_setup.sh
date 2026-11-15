#!/bin/bash
# One-time pod setup for posttrain.sh on a RunPod 4090 (PyTorch CUDA image; torch reused via system site packages).
# usage: runpod_setup.sh <repo commit>   expects in /workspace/b913l8: repo-<commit>.tar (git archive), sq/{tokenizer.json,architecture.json,
#        cond_gap_nll_b.py,sft_panel_x.py}, posttrain/in/{items.jsonl (cleaned set),chat1m_records.jsonl,nemotron_tokenizer.json}, ckpt/
set -euo pipefail
B=/workspace/b913l8; mkdir -p "$B/code" "$B/work" "$B/posttrain/in"
[ -x "$B/venv/bin/python" ] || { python3 -m venv --system-site-packages "$B/venv"; "$B/venv/bin/pip" install -q tokenizers numpy; }
[ -f "$B/code/experiments/g2b_sft_design/sft_open.py" ] || tar -xf "$B/repo-$1.tar" -C "$B/code"
"$B/venv/bin/python" -c 'import torch, tokenizers; print(torch.__version__, torch.cuda.get_device_name(0))'
