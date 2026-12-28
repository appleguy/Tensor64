#!/usr/bin/env bash
# Reuse .22.18's streaming build orchestration while reading our own inputs.
set -euo pipefail
driver=$(python3 -B emit.py driver)
bash -c "$driver" combine "$@"
