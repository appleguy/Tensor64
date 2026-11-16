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

## b-blj7 — Tensor64 has 2 branches to merge or drop

| branch | tip | verdict | evidence |
|---|---|---|---|
| `lane/t64-clock-proof-20261113-1247` | `1838e728` | already merged | main reflog: fast-forward merge of this branch 2026-11-13 13:09:50 → `1838e728`; archived at `refs/archive/lanes/t64-clock-proof/20261113T210950Z`; tip is an ancestor of `main` and `origin/main`; branch ref no longer exists; no unique patch left to merge |
| `lane/t64-teacher19-admit-20261113-1246` | `165448ea` | already merged | main reflog: fast-forward merge of this branch 2026-11-13 13:03:17 → `165448ea`; archived at `refs/archive/lanes/t64-teacher19-admit/20261113T210317Z`; tip is an ancestor of `main` and `origin/main`; branch ref no longer exists; no unique patch left to merge |

Resolution: drop both — no merge action needed. Each branch was fast-forwarded into main and its ref removed afterwards; their content is reachable from main at `1838e728` and `165448ea` and later commits.

Check: `git merge-base --is-ancestor 1838e728 main && git merge-base --is-ancestor 165448ea main` → exit 0.

## b-c5nb — Tensor64 has 1 branch to merge or drop

| branch | tip | verdict | evidence |
|---|---|---|---|
| `lane/t64-teacher19-w6803090-20261113-1427` | `915093c4` | already merged | main reflog: fast-forward merge of this branch 2026-11-13 14:41:40 → `915093c4`; archived at `refs/archive/lanes/t64-teacher19-w6803090/20261113T224140Z`; tip is an ancestor of `main` and `origin/main`; branch ref no longer exists; no unique patch left to merge |

Resolution: drop — no merge action needed. The branch was fast-forwarded into main and its ref removed afterwards; its content is reachable from main at `915093c4` and later commits.

Check: `git merge-base --is-ancestor 915093c4 main` → exit 0.

## b-brld — Tensor64 has 1 branch to merge or drop

| branch | tip | verdict | evidence |
|---|---|---|---|
| `lane/t64-quality-queue-20261113-0852` | `d16e3ded` | already merged | main reflog: fast-forward merge of this branch 2026-11-13 09:14:37 -0800 → `d16e3ded`; archived at `refs/archive/lanes/t64-quality-queue/20261113T171438Z`; tip is an ancestor of `main` and `origin/main`; branch ref no longer exists; no unique patch left to merge |

Resolution: drop — no merge action needed. The branch was fast-forwarded into main and its ref removed afterwards; its content is reachable from main at `d16e3ded` and later commits.

Check: `git merge-base --is-ancestor d16e3ded main` → exit 0.

## b-sam6 — Tensor64 has 1 branch to merge or drop

| branch | tip | verdict | evidence |
|---|---|---|---|
| `lane/t64-teacher19-w6803090-20261113-1345` | `ae60be8d` | already merged | main reflog: fast-forward merge of this branch 2026-11-13 14:03:46 → `ae60be8d`; archived at `refs/archive/lanes/t64-teacher19-w6803090/20261113T220346Z`; tip is an ancestor of `main` and `origin/main`; branch ref no longer exists; no unique patch left to merge |

Resolution: drop — no merge action needed. The branch was fast-forwarded into main and its ref removed afterwards; its content is reachable from main at `ae60be8d` and later commits.

Check: `git merge-base --is-ancestor ae60be8d main` → exit 0.

## b-w7r3 — Tensor64 has 1 branch to merge or drop

| branch | tip | verdict | evidence |
|---|---|---|---|
| `lane/t64-ring-probes-20261111-1818` | `fda9eb55` | already merged | main reflog: fast-forward merge of this branch 2026-11-11 18:53:04 -0800 → `fda9eb55`; tip is an ancestor of `main` and `origin/main`; branch ref no longer exists; no archive ref under `refs/archive/lanes/t64-ring-probes/`; no unique patch left to merge |

Resolution: drop — no merge action needed. The branch was fast-forwarded into main and its ref removed afterwards; its content is reachable from main at `fda9eb55` and later commits.

Check: `git merge-base --is-ancestor fda9eb55 main` → exit 0.

## b-2ynl — Tensor64 has 1 branch to merge or drop

| branch | tip | verdict | evidence |
|---|---|---|---|
| `lane/t64-teacher19-resume-20261113-1306` | `74c57fe8` | already merged | main reflog: fast-forward merge of this branch 2026-11-13 13:16:22 -0800 → `74c57fe8`; archived at `refs/archive/lanes/t64-teacher19-resume/20261113T211622Z` (same tip); tip is an ancestor of `main` and `origin/main`; branch ref no longer exists; no unique patch left to merge |

Resolution: drop — no merge action needed. The branch was fast-forwarded into main and its ref removed afterwards; its content is reachable from main at `74c57fe8` and later commits.

Check: `git merge-base --is-ancestor 74c57fe8 main` → exit 0.

## b-fe4e — Tensor64 has an unmerged branch to merge or drop

| branch | tip | verdict | evidence |
|---|---|---|---|
| `lane/nl-rsp-dual-20261111-1607` | `cfdaeaeb` | already merged | main reflog: fast-forward merge of this branch 2026-11-11 16:07:45 → `cebf7fcf`, then again 2026-11-11 16:17:52 → `3eedf448`; tip `cfdaeaeb` (last `wip(nl-rsp-dual)` commit, 2026-11-11 16:17:37) is an ancestor of `main` and of the local-tracking `origin/main`; branch ref no longer exists; no stash or worktree for it; no unique patch left to save |

Resolution: drop — no merge action needed. The branch was fast-forwarded into main and its ref removed afterwards; its content is reachable from main at `cfdaeaeb` and later commits.

Check: `git merge-base --is-ancestor cfdaeaeb main` → exit 0 (also `origin/main`).
