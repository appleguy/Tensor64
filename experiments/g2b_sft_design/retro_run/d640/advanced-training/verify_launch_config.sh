#!/usr/bin/env bash
# Read-only configuration checks. The launcher exits before mkdir/train with --d640-print-config.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
launcher="$here/../run_d640.sh"
[[ -f "$launcher" ]] || { echo "missing launcher: $launcher" >&2; exit 1; }

# Require one whole field, not a prefix or an ambiguous duplicate.
expect_field() {
  local config="$1" key="$2" expected="$3" field count=0
  local -a fields
  [[ "$config" != *$'\n'* ]] || return 1
  read -r -a fields <<< "$config"
  for field in "${fields[@]}"; do
    case "$field" in
      "$key="*)
        count=$((count + 1))
        [[ "$field" = "$key=$expected" ]] || return 1
        ;;
    esac
  done
  [[ "$count" -eq 1 ]]
}

# Regression: the former substring check accepted 1310729 as 131072.
expect_field 'tokens_per_update=131072' tokens_per_update 131072
for malformed in 'tokens_per_update=1310729' 'tokens_per_update=131072 tokens_per_update=131072' 'other=131072' $'tokens_per_update=131072\nignored=1'; do
  if expect_field "$malformed" tokens_per_update 131072; then
    echo "FAIL: ambiguous or malformed configuration accepted: $malformed" >&2
    exit 1
  fi
done

check_profile() {
  local accum="$1" expected="$2" config
  config="$(bash "$launcher" --d640-trainer train_t64cs_d640_perf.py \
    --d640-seq-len 512 --d640-grad-accum "$accum" \
    --d640-perf-coalesce 1 --d640-print-config)"
  expect_field "$config" trainer train_t64cs_d640_perf.py || { echo "wrong trainer: $config" >&2; exit 1; }
  expect_field "$config" seq_len 512 || { echo "wrong sequence: $config" >&2; exit 1; }
  expect_field "$config" batch_size 16 || { echo "wrong batch: $config" >&2; exit 1; }
  expect_field "$config" grad_accum "$accum" || { echo "wrong accumulation: $config" >&2; exit 1; }
  expect_field "$config" perf_coalesce 1 || { echo "wrong coalescing: $config" >&2; exit 1; }
  expect_field "$config" effective_batch 16 || { echo "wrong effective batch: $config" >&2; exit 1; }
  expect_field "$config" effective_grad_accum "$accum" || { echo "wrong effective accumulation: $config" >&2; exit 1; }
  expect_field "$config" tokens_per_forward 8192 || { echo "wrong forward budget: $config" >&2; exit 1; }
  expect_field "$config" tokens_per_update "$expected" || { echo "wrong update budget: $config" >&2; exit 1; }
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
