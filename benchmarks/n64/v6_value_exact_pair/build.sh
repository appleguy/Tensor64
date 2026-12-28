#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
driver=$(python3 -B emit.py driver)
bash -c "$driver" value_exact_pair "$@"
