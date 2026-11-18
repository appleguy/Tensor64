#!/usr/bin/env bash
# Focused CPU-only verification for the advanced-training research deliverable.
set -euo pipefail
[[ "$#" -eq 0 ]] || { echo "usage: bash verify_all.sh" >&2; exit 2; }
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(git -C "$here" rev-parse --show-toplevel)"
python=/Volumes/NVM/AI_Agent_Runtime/python/default/bin/python
[[ -x "$python" ]] || { echo "missing verified Python runtime: $python" >&2; exit 1; }
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$repo:$repo/experiments/g2b_sft_design/posttrain"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export TMPDIR=/Volumes/NVM/AI_Agent_Runtime/tmp
cd "$TMPDIR"
bash -n "$here/verify_launch_config.sh"
bash "$here/verify_launch_config.sh"
"$python" -m pytest -q -p no:cacheprovider \
  "$here/test_inline_sft_objective.py" \
  "$repo/experiments/g2b_sft_design/posttrain/test_sparse_kd_loss.py" \
  "$repo/experiments/g2b_sft_design/test_sft_open_execution.py"
"$python" -B -m unittest discover -s "$here" -p test_audit_kd_ce.py -v
