#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
driver=$(python3 -B emit.py build)
bash -c "$driver" value_a12 "$@"
