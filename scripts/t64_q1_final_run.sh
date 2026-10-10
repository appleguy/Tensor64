#!/usr/bin/env bash
set -euo pipefail

# Tensor64 Q1 Final Evaluation Run Wrapper
# Usage: ./scripts/t64_q1_final_run.sh --checkpoint <wrx80_or_local_path> [options]

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# Ensure repository policy
"$REPO_ROOT/scripts/check_upstream_main_only.sh"

# Select Python environment with PyTorch and Tokenizers
if [ -x "/opt/anaconda3/bin/python3" ]; then
    PYTHON="/opt/anaconda3/bin/python3"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON="python3"
else
    echo "ERROR: python3 not found" >&2
    exit 1
fi

exec "$PYTHON" "$REPO_ROOT/scripts/t64_q1_final_run.py" "$@"
