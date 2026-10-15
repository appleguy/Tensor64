#!/bin/bash
# Fail-closed preflight for Tensor64 repository policy.
#
# Default mode preserves the canonical single-checkout/main-only policy.
# A supervisor may explicitly authorize one isolated agent branch in a linked
# worktree by setting:
#
#   T64_ALLOW_ISOLATED_WORKTREE=1
#   T64_EXPECTED_BRANCH=agent/<name>
#
# Explicit coexistence mode remains fail-closed: only main and the exact
# authorized agent branch may exist locally/remotely. The canonical checkout
# may advance (but never diverge) from origin/main during integration.
# Agent worktrees require canonical main == origin/main. Tracked source must
# be clean at each unit-start gate.
set -euo pipefail

refs="$(GIT_TERMINAL_PROMPT=0 git ls-remote --heads origin 2>/dev/null || true)"
if [ -z "$refs" ]; then
  if [[ "${T64_OFFLINE_PREFLIGHT:-0}" == "1" ]] || [[ "${T64_ALLOW_OFFLINE:-0}" == "1" ]]; then
    echo "notice: git ls-remote unauthenticated/offline; performing local preflight check" >&2
    top="$(git rev-parse --show-toplevel 2>/dev/null)" || {
      echo "error: run this check from inside the Tensor64 checkout" >&2
      exit 2
    }
    branch="$(git branch --show-current)"
    local_refs="$(git for-each-ref --format='%(refname)' refs/heads)"
    local_count="$(printf '%s\n' "$local_refs" | awk 'NF { n++ } END { print n + 0 }')"
    if [ "$branch" != "main" ] || [ "$local_count" -ne 1 ] || [ "$local_refs" != "refs/heads/main" ]; then
      echo "error: local repository must have only branch main checked out; found branch=$branch refs:" >&2
      printf '%s\n' "$local_refs" >&2
      exit 1
    fi
    echo "ok: offline mode — local repository contains only main"
    exit 0
  fi
  echo "error: could not verify origin branches; stop repository work (set T64_OFFLINE_PREFLIGHT=1 to authorize offline preflight)" >&2
  exit 2
fi

top="$(git rev-parse --show-toplevel 2>/dev/null)" || {
  echo "error: run this check from inside the Tensor64 checkout" >&2
  exit 2
}
branch="$(git branch --show-current)"
local_refs="$(git for-each-ref --format='%(refname)' refs/heads)"
remote_names="$(printf '%s\n' "$refs" | awk 'NF == 2 { print $2 }')"
remote_count="$(printf '%s\n' "$refs" | awk 'NF { n++ } END { print n + 0 }')"
local_count="$(printf '%s\n' "$local_refs" | awk 'NF { n++ } END { print n + 0 }')"

if [[ "${T64_ALLOW_ISOLATED_WORKTREE:-0}" != "1" ]]; then
  if [ "$remote_count" -ne 1 ] || [ "$remote_names" != "refs/heads/main" ]; then
    echo "error: origin must contain exactly refs/heads/main; found:" >&2
    printf '%s\n' "$refs" >&2
    exit 1
  fi

  if [ "$branch" != "main" ] || [ "$local_count" -ne 1 ] || [ "$local_refs" != "refs/heads/main" ]; then
    echo "error: local repository must have only branch main checked out; found branch=$branch refs:" >&2
    printf '%s\n' "$local_refs" >&2
    exit 1
  fi

  echo "ok: origin and local repository contain only main"
  exit 0
fi

expected_branch="${T64_EXPECTED_BRANCH:-}"
case "$expected_branch" in
  agent/*) ;;
  *)
    echo "error: isolated worktree mode requires T64_EXPECTED_BRANCH=agent/<name>" >&2
    exit 1
    ;;
esac

if [ "$branch" != "$expected_branch" ] && [ "$branch" != "main" ]; then
  echo "error: isolated worktree expected branch=$expected_branch or canonical main; found branch=$branch" >&2
  exit 1
fi

git_dir="$(git rev-parse --absolute-git-dir)"
common_dir="$(git rev-parse --git-common-dir)"
case "$common_dir" in
  /*) common_abs="$common_dir" ;;
  *) common_abs="$(cd "$top/$common_dir" 2>/dev/null && pwd -P)" ;;
esac
if [ "$branch" = "main" ]; then
  if [ "$git_dir" != "$common_abs" ]; then
    echo "error: main integration mode requires canonical checkout" >&2
    exit 1
  fi
else
  if [ "$git_dir" = "$common_abs" ]; then
    echo "error: isolated mode requires a linked Git worktree, not the canonical checkout" >&2
    exit 1
  fi
fi

allowed_main="refs/heads/main"
allowed_agent="refs/heads/$expected_branch"
while IFS= read -r ref; do
  [ -z "$ref" ] && continue
  if [ "$ref" != "$allowed_main" ] && [ "$ref" != "$allowed_agent" ]; then
    echo "error: isolated mode found unexpected local branch: $ref" >&2
    exit 1
  fi
done <<< "$local_refs"

while IFS= read -r ref; do
  [ -z "$ref" ] && continue
  if [ "$ref" != "$allowed_main" ] && [ "$ref" != "$allowed_agent" ]; then
    echo "error: isolated mode found unexpected origin branch: $ref" >&2
    exit 1
  fi
done <<< "$remote_names"

if ! printf '%s\n' "$remote_names" | grep -Fxq "$allowed_main"; then
  echo "error: isolated mode requires origin/main" >&2
  exit 1
fi
if ! printf '%s\n' "$local_refs" | grep -Fxq "$allowed_main"; then
  echo "error: isolated mode requires local main" >&2
  exit 1
fi

remote_main_sha="$(printf '%s\n' "$refs" | awk '$2 == "refs/heads/main" { print $1 }')"
local_main_sha="$(git rev-parse refs/heads/main)"
if [ "$branch" != "main" ] && [ "$local_main_sha" != "$remote_main_sha" ]; then
  echo "error: local main does not match origin/main; supervisor synchronization required" >&2
  echo "local_main=$local_main_sha origin_main=$remote_main_sha" >&2
  exit 1
fi

if ! git merge-base --is-ancestor "$remote_main_sha" HEAD; then
  echo "error: origin/main is not an ancestor of HEAD; supervisor synchronization required" >&2
  exit 1
fi

if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "error: isolated worktree has tracked source changes; checkpoint or clean them first" >&2
  exit 1
fi

if [ "$branch" = "main" ]; then
  echo "ok: canonical main integration with authorized branch=$expected_branch based on origin/main=$remote_main_sha"
else
  echo "ok: isolated worktree branch=$expected_branch based on origin/main=$remote_main_sha"
fi
