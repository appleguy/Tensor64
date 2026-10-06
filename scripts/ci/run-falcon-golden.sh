#!/bin/bash
# DEPRECATED AS A REPOSITORY-WIDE GATE: opt-in historical Falcon regression only.
# New Tensor64 architectures are not required to preserve Falcon token output.
set -euo pipefail
repo_root="$(cd "$(dirname "$0")/../.." && pwd)"
pack="${1:-}"
expected="Gravity is a fundamental force of nature, discovered by Sir Humphrelle of Pascal in the early 17"
[[ -n "$pack" ]] || { echo "usage: $0 /path/to/falcon-h1-tiny-90m-g64.t64f" >&2; exit 64; }

# Optional Falcon-local semantic regression. This is deliberately independent of
# the legacy pack SHA so compatible pack/layout experiments can exercise the
# decoder without inheriting byte identity as a repository-wide invariant.
if [[ "${T64_FALCON_VERIFY_LEGACY_PACK_IDENTITY:-0}" == "1" ]]; then
  "$repo_root/scripts/ci/verify-falcon-pack.sh" "$pack"
fi

build_dir="$(mktemp -d "${TMPDIR:-/tmp}/tensor64-ci-golden.XXXXXX")"
trap 'rm -rf "$build_dir"' EXIT
cc -O2 \
  -DT64_NATIVE_FALCON \
  -DT64_SMOL_MAX_NEW=24 \
  -DT64_FALCON_INT16_MAMBA=1 \
  -DT64_FALCON_BATCH_EPILOGUE=1 \
  -I"$repo_root/benchmarks/n64" \
  "$repo_root/benchmarks/n64/falcon_decoder.c" \
  "$repo_root/benchmarks/n64/host_smol/main_falcon.c" \
  -lm -o "$build_dir/native_falcon"
output="$(T64_PACK="$pack" "$build_dir/native_falcon" 2>&1)"
printf '%s\n' "$output"
if ! grep -Fqx "$expected" <<<"$output"; then
  printf 'Falcon golden mismatch: expected exact generated line not found:\n%s\n' "$expected" >&2
  exit 1
fi
