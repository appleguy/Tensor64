#!/usr/bin/env bash
# Read-only configuration checks. The launcher exits before mkdir/train with --d640-print-config.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
launcher="$here/../run_d640.sh"
[[ -f "$launcher" ]] || { echo "missing launcher: $launcher" >&2; exit 1; }

check_profile() {
  local accum="$1" expected="$2" config
  config="$(bash "$launcher" --d640-trainer train_t64cs_d640_perf.py \
    --d640-seq-len 512 --d640-grad-accum "$accum" \
    --d640-perf-coalesce 1 --d640-print-config)"
  [[ " $config" == *" trainer=train_t64cs_d640_perf.py"* ]] || { echo "wrong trainer: $config" >&2; exit 1; }
  [[ " $config" == *" seq_len=512"* ]] || { echo "wrong sequence: $config" >&2; exit 1; }
  [[ " $config" == *" tokens_per_forward=8192"* ]] || { echo "wrong forward budget: $config" >&2; exit 1; }
  [[ " $config" == *" tokens_per_update=$expected"* ]] || { echo "wrong update budget: $config" >&2; exit 1; }
  printf 'PASS seq512 coalesce1 grad_accum=%s: 8192 tokens/forward, %s tokens/update\n' "$accum" "$expected"
}

check_profile 16 131072   # Future constant-token comparison, not the live 2026-11-17 continuation.
check_profile 32 262144   # Historical continuation from step 43924 to the completed 50k checkpoint.

if bash "$launcher" --d640-trainer train_t64cs_d640.py \
    --d640-perf-coalesce 1 --d640-print-config >/dev/null 2>&1; then
  echo "FAIL: baseline trainer unexpectedly accepted coalescing" >&2; exit 1
fi
if bash "$launcher" --d640-trainer train_t64cs_d640_perf.py \
    --d640-grad-accum 15 --d640-perf-coalesce 4 --d640-print-config >/dev/null 2>&1; then
  echo "FAIL: invalid grad-accum/coalesce pairing unexpectedly accepted" >&2; exit 1
fi
echo 'PASS invalid trainer/coalesce and accumulation divisibility rejected'
