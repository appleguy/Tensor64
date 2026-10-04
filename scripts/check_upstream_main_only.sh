#!/bin/bash
# Fail-closed preflight for the Tensor64 main-only repository policy.
set -euo pipefail

refs="$(git ls-remote --heads origin)" || {
  echo "error: could not verify origin branches; stop repository work" >&2
  exit 2
}

if ! git rev-parse --show-toplevel >/dev/null 2>&1; then
  echo "error: run this check from inside the Tensor64 checkout" >&2
  exit 2
fi
remote_names="$(printf '%s\n' "$refs" | awk 'NF == 2 { print $2 }')"
remote_count="$(printf '%s\n' "$refs" | awk 'NF { n++ } END { print n + 0 }')"
if [ "$remote_count" -ne 1 ] || [ "$remote_names" != "refs/heads/main" ]; then
  echo "error: origin must contain exactly refs/heads/main; found:" >&2
  printf '%s\n' "$refs" >&2
  exit 1
fi

branch="$(git branch --show-current)"
local_refs="$(git for-each-ref --format='%(refname)' refs/heads)"
local_count="$(printf '%s\n' "$local_refs" | awk 'NF { n++ } END { print n + 0 }')"
if [ "$branch" != "main" ] || [ "$local_count" -ne 1 ] || [ "$local_refs" != "refs/heads/main" ]; then
  echo "error: local repository must have only branch main checked out; found branch=$branch refs:" >&2
  printf '%s\n' "$local_refs" >&2
  exit 1
fi

echo "ok: origin and local repository contain only main"
