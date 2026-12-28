#!/usr/bin/env bash
set -euo pipefail
driver=$(python3 -B emit.py driver)
bash -c "$driver" stream "$@"
