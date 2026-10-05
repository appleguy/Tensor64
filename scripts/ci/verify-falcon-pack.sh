#!/bin/bash
set -euo pipefail
pack="${1:-}"
expected="4f52583b2d99187e1b6d5e0f7645a469d99e1230efd41927f0afbef256f00237"
[[ -n "$pack" ]] || { echo "usage: $0 /path/to/falcon-h1-tiny-90m-g64.t64f" >&2; exit 64; }
[[ -f "$pack" ]] || { echo "missing Falcon CI pack: $pack" >&2; exit 2; }
if command -v shasum >/dev/null 2>&1; then
  actual="$(shasum -a 256 "$pack" | awk '{print $1}')"
else
  actual="$(sha256sum "$pack" | awk '{print $1}')"
fi
[[ "$actual" == "$expected" ]] || { echo "Falcon CI pack hash mismatch: expected $expected, got $actual" >&2; exit 1; }
echo "Falcon CI pack verified: $actual"
