# Repository branch triage — 2026-11-16

Beads `b-41um` (repo-canon, repo:tensor64).

| branch | tip | verdict | evidence |
|---|---|---|---|
| `lane/t64-probe-console-20261111-1619` | `f4d1fcc4` | already merged | main reflog: fast-forward merge of this branch 2026-11-11 18:54 → `f4d1fcc4`; tip is an ancestor of `main` and `origin/main`; branch ref no longer exists; no unique patch left to save |

Resolution: no merge action needed. The branch was fast-forwarded into main and its ref removed afterwards; its content is reachable from main at `f4d1fcc4` and later commits.

Check: `git merge-base --is-ancestor f4d1fcc4 main` → exit 0.

## b-5tyf — Tensor64 branch(es) need merge judgment

| branch | tip | verdict | evidence |
|---|---|---|---|
| `lane/t64-sft-execution-20261113-1153` | `9e8bb072` | already merged | main reflog: fast-forward merge of this branch 2026-11-13 11:56:01 → `9e8bb072`; archived at `refs/archive/lanes/t64-sft-execution/20261113T195602Z`; tip is an ancestor of `main`; branch ref no longer exists; no unique patch left to merge |

Resolution: drop — no merge action needed. The branch was fast-forwarded into main and its ref removed afterwards; its content is reachable from main at `9e8bb072` and later commits.

Check: `git merge-base --is-ancestor 9e8bb072 main` → exit 0.
