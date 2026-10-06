#!/bin/bash
# DEPRECATED AS A REPOSITORY-WIDE GATE: opt-in historical Falcon pack identity check only.
# New Tensor64 models/packs have their own hashes and numerical contracts.
set -euo pipefail
pack="${1:-}"
expected="4f52583b2d99187e1b6d5e0f7645a469d99e1230efd41927f0afbef256f00237"
[[ -n "$pack" ]] || { echo "usage: $0 /path/to/falcon-h1-tiny-90m-g64.t64f" >&2; exit 64; }
[[ -f "$pack" ]] || { echo "missing Falcon pack: $pack" >&2; exit 2; }

echo "NOTE: verify-falcon-pack.sh is a deprecated legacy byte-identity/provenance check; it is not a default CI or commit gate." >&2
if command -v shasum >/dev/null 2>&1; then
  actual="$(shasum -a 256 "$pack" | awk '{print $1}')"
else
  actual="$(sha256sum "$pack" | awk '{print $1}')"
fi
[[ "$actual" == "$expected" ]] || { echo "Legacy Falcon pack hash mismatch: expected $expected, got $actual" >&2; exit 1; }
echo "Legacy Falcon pack identity verified: $actual"
