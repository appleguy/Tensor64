#!/bin/bash
# One-time W680 WSL setup for posttrain.sh (run inside `wsl -e bash -l` on the W680, after the teacher job ends).
# usage: w680_setup.sh <repo commit>     needs from the Mac first: scp the repo archive, sq/ files and inputs (see RESULT.md hand-off).
set -euo pipefail
B=$HOME/b913l8; mkdir -p "$B/code" "$B/sq" "$B/work" "$B/posttrain/in" "$B/venvs"
[ -x "$B/venvs/pt/bin/python" ] || { python3 -m venv "$B/venvs/pt"; "$B/venvs/pt/bin/pip" install -q torch --index-url https://download.pytorch.org/whl/cu128; "$B/venvs/pt/bin/pip" install -q tokenizers numpy; }
[ -f "$B/code/experiments/g2b_sft_design/sft_open.py" ] || tar -xf "$B/repo-$1.tar" -C "$B/code"
"$B/venvs/pt/bin/python" -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'
