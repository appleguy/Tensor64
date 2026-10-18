#!/bin/bash
# Retire a finished agent worktree/branch (agent/<name>) after its work is on origin/main.
#
#   scripts/retire_agent_worktree.sh --list            # show linked worktrees and agent branches with their status
#   scripts/retire_agent_worktree.sh agent/<name>      # dry run: report what would be removed and why
#   scripts/retire_agent_worktree.sh agent/<name> --apply
#
# Fail-closed: refuses unless (1) every commit on the branch is contained in origin/main (merged or cherry-picked
# patch-equivalent), (2) the worktree has no tracked or untracked changes (ignored files are fine), and (3) no stash
# entry was made on the branch. On --apply it removes the linked worktree, deletes the local branch, deletes the
# remote branch if present, and prunes. The canonical checkout is never removed. Archival copies belong in local tags
# (archive-*), not branches (see ULTRA_DECISION_LEDGER 2026-10-17).
set -euo pipefail

top="$(git rev-parse --show-toplevel)"
canonical="$(git -C "$top" worktree list --porcelain | awk '/^worktree /{print substr($0,10); exit}')"
GIT_TERMINAL_PROMPT=0 git -C "$canonical" fetch -q origin 2>/dev/null || { echo "error: cannot fetch origin" >&2; exit 2; }

wt_for() {  # path of the worktree that has refs/heads/$1 checked out, if any
  git -C "$canonical" worktree list --porcelain | awk -v b="refs/heads/$1" '/^worktree /{p=substr($0,10)} $0=="branch " b {print p}'
}

status_of() {
  local br="$1" wt unmerged dirty stash
  unmerged="$(git -C "$canonical" cherry origin/main "$br" 2>/dev/null | grep -c '^+' || true)"
  wt="$(wt_for "$br")"
  dirty=0
  if [ -n "$wt" ]; then dirty="$(git -C "$wt" status --porcelain | wc -l | tr -d ' ')"; fi
  stash="$(git -C "$canonical" stash list --format='%gs' | grep -c "On $br:\|WIP on $br:" || true)"
  echo "$br worktree=${wt:-none} unmerged_commits=$unmerged dirty_paths=$dirty stashes=$stash"
}

if [ "${1:-}" = "--list" ]; then
  git -C "$canonical" worktree list
  for br in $(git -C "$canonical" for-each-ref --format='%(refname:short)' refs/heads/agent/); do status_of "$br"; done
  exit 0
fi

br="${1:?usage: $0 agent/<name> [--apply] | --list}"
apply="${2:-}"
case "$br" in agent/*) ;; *) echo "error: only agent/<name> branches can be retired" >&2; exit 2;; esac
git -C "$canonical" rev-parse --verify -q "refs/heads/$br" >/dev/null || { echo "error: no local branch $br" >&2; exit 2; }

line="$(status_of "$br")"; echo "$line"
wt="$(wt_for "$br")"
[ "$wt" = "$canonical" ] && { echo "error: $br is checked out in the canonical checkout" >&2; exit 3; }
case "$line" in
  *unmerged_commits=0\ dirty_paths=0\ stashes=0) ;;
  *) echo "refusing: branch has unmerged commits, uncommitted changes, or stashes; integrate or archive first" >&2; exit 3;;
esac

if [ "$apply" != "--apply" ]; then echo "dry run OK: would remove worktree '${wt:-none}', branch $br and origin/$br if present"; exit 0; fi
[ -n "$wt" ] && git -C "$canonical" worktree remove "$wt"
git -C "$canonical" branch -D "$br" >/dev/null   # safe: every commit verified patch-equivalent in origin/main
if git -C "$canonical" ls-remote --exit-code --heads origin "$br" >/dev/null 2>&1; then
  git -C "$canonical" push -q origin --delete "$br"
fi
git -C "$canonical" worktree prune
echo "retired $br"
