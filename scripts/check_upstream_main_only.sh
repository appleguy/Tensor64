#!/bin/bash
# Fail-closed preflight for Tensor64 repository policy (bash and zsh: sc64_live runs it with zsh).
#
# Default: main only, locally and on origin. Extra branches are allowed only as leased agent worktrees
# (owner 2026-10-22 ~9:3x PDT approved the rule change; z-agent docs/specs/MULTI_WORKTREE_PROCESS_20261022.md):
#   branch agent/<lane>-<task> in a linked worktree locked with
#   git worktree lock --reason "lease owner=<lane> task=<id> by=<agent|thread> lead=<lane> base=<sha>
#                               created=<ISO8601+offset> expires=<ISO8601+offset> state=<active|blocked>"
# Every local and origin branch other than main must belong to a leased worktree (an expired lease still counts
# here, with a warning, so one stale lease does not stop other lanes). In a leased worktree the guard checks only
# that checkout: its own lease is live, the lease base is an ancestor of HEAD, and tracked files are clean.
# Main moving ahead, unpushed canonical commits and other checkouts' edits never block it.
# T64_EXPECTED_BRANCH=agent/<name>, if set, must also match the current branch (or main).
# T64_ALLOW_ISOLATED_WORKTREE is accepted and ignored (the lease replaced it).
set -euo pipefail

# Advisory by default (AGENTS.md: a status check, never a gate). The checks below run in a child with
# T64_PREFLIGHT_STRICT=1; a failure prints a warning and exits 0. Set T64_PREFLIGHT_STRICT=1 to get the old fail-closed exit.
if [ "${T64_PREFLIGHT_STRICT:-0}" != "1" ]; then
  T64_PREFLIGHT_STRICT=1 bash "${BASH_SOURCE[0]:-$0}" "$@" || echo "warning: repository status check failed (advisory only, continuing)" >&2
  exit 0
fi

# Launcher-created lane worktrees supersede the retired agent/* lease scheme.
# Scope this fast path to the configured Tensor64 lane root and its own branch;
# unrelated concurrent lanes and origin state must not block a pinned session.
top_lane="$(git rev-parse --show-toplevel 2>/dev/null || true)"
branch_lane="$(git branch --show-current 2>/dev/null || true)"
case "$top_lane" in
  /Volumes/NVM/AI_Coding_Projects/.lane-worktrees/Tensor64/*)
    seat="${top_lane##*/}"
    case "$branch_lane" in
      "lane/${seat}-"*)
        if ! git diff --quiet || ! git diff --cached --quiet; then
          echo "error: launcher lane has tracked source changes" >&2; exit 1
        fi
        if [ -n "$(git ls-files -u)" ] || [ -f "$(git rev-parse --git-path MERGE_HEAD)" ] || [ -f "$(git rev-parse --git-path CHERRY_PICK_HEAD)" ]; then
          echo "error: launcher lane has an unresolved operation" >&2; exit 1
        fi
        echo "ok: launcher worktree branch=$branch_lane head=$(git rev-parse HEAD)"
        exit 0
        ;;
    esac
    ;;
esac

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

expected_branch="${T64_EXPECTED_BRANCH:-}"
if [ -n "$expected_branch" ] && [ "$branch" != "$expected_branch" ] && [ "$branch" != "main" ]; then
  echo "error: expected branch=$expected_branch or main; found branch=$branch" >&2
  exit 1
fi

# One tab-separated line per linked worktree that carries a lease: branch ref, live|stale, real path, base, owner/task, expires.
# A malformed lease (missing key, bad state or time, no branch) is reported as "bad" and counts as no lease.
leases="$(git worktree list --porcelain -z | python3 -c '
import datetime as dt, os, sys
KEYS = ("owner", "task", "by", "lead", "base", "created", "expires", "state")
now = dt.datetime.now(dt.timezone.utc)
for block in sys.stdin.buffer.read().decode().split("\0\0"):
    f = {}
    for line in block.split("\0"):
        k, _, v = line.partition(" ")
        if k:
            f[k] = v
    reason = f.get("locked", "")
    if "worktree" not in f or not reason.startswith("lease "):
        continue
    kv = dict(p.split("=", 1) for p in reason.split()[1:] if "=" in p)
    path = os.path.realpath(f["worktree"])
    try:
        assert all(kv.get(k) for k in KEYS) and kv["state"] in ("active", "blocked") and f.get("branch")
        exp = dt.datetime.fromisoformat(kv["expires"])
        dt.datetime.fromisoformat(kv["created"])
        assert exp.tzinfo is not None
    except (AssertionError, ValueError):
        print("-", "bad", path, "-", "-", "-", sep="\t")
        continue
    print(f["branch"], "live" if exp > now else "stale", path, kv["base"], kv["owner"] + "/" + kv["task"], kv["expires"], sep="\t")
')" || {
  echo "error: could not read worktree leases (python3 and git worktree list --porcelain -z required)" >&2
  exit 2
}

leased_refs="$(printf '%s\n' "$leases" | awk -F '\t' 'NF == 6 && $2 != "bad" { print $1 }')"
printf '%s\n' "$leases" | awk -F '\t' '
  NF == 6 && $2 == "stale" { print "warning: lease expired for " $1 " at " $3 " (owner/task " $5 ", expires " $6 "): wt touch, adopt or rescue it" }
  NF == 6 && $2 == "bad" { print "warning: malformed lease on worktree " $3 ": counts as no lease" }' >&2

check_refs() {  # $1 = where, $2 = newline-separated refs
  while IFS= read -r ref; do
    [ -z "$ref" ] && continue
    [ "$ref" = "refs/heads/main" ] && continue
    case "$ref" in
      refs/heads/agent/*)
        if printf '%s\n' "$leased_refs" | grep -Fxq "$ref"; then continue; fi ;;
    esac
    echo "error: $1 branch $ref has no worktree lease (only main and leased agent/<lane>-<task> worktrees are allowed; adopt or rescue it)" >&2
    exit 1
  done <<< "$2"
}
check_refs "local" "$local_refs"
check_refs "origin" "$remote_names"
if ! printf '%s\n' "$remote_names" | grep -Fxq "refs/heads/main"; then
  echo "error: origin must contain refs/heads/main" >&2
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
    echo "error: main is worked on only in the canonical checkout" >&2
    exit 1
  fi
  if [ -z "$leased_refs" ]; then
    echo "ok: origin and local repository contain only main"
  else
    echo "ok: canonical main; leased worktree branches: $(printf '%s\n' "$leased_refs" | sed 's#refs/heads/##' | paste -sd ' ' -)"
  fi
  exit 0
fi

if [ "$git_dir" = "$common_abs" ]; then
  echo "error: branch=$branch in the canonical checkout; agent branches live in leased linked worktrees" >&2
  exit 1
fi
here="$(cd "$top" && pwd -P)"
mine="$(printf '%s\n' "$leases" | awk -F '\t' -v p="$here" -v b="refs/heads/$branch" 'NF == 6 && $3 == p && $1 == b')"
if [ -z "$mine" ] || [ "$(printf '%s\n' "$mine" | awk -F '\t' '{ print $2 }')" != "live" ]; then
  echo "error: worktree $here (branch=$branch) has no live lease; renew it (wt touch) or adopt it before working" >&2
  exit 1
fi
base="$(printf '%s\n' "$mine" | awk -F '\t' '{ print $4 }')"
lease_id="$(printf '%s\n' "$mine" | awk -F '\t' '{ print $5 " expires " $6 }')"
if ! git cat-file -e "${base}^{commit}" 2>/dev/null; then
  echo "error: lease base $base is not a commit in this repository" >&2
  exit 1
fi
if ! git merge-base --is-ancestor "$base" HEAD; then
  echo "error: lease base $base is not an ancestor of HEAD; rebase and rewrite the base (wt sync)" >&2
  exit 1
fi
if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "error: leased worktree has tracked source changes; checkpoint or clean them first" >&2
  exit 1
fi
echo "ok: leased worktree branch=$branch base=$base lease=$lease_id"
