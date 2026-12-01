# AGENTS (DRAFT) — Tensor64 consolidated workspace, Studio trunk

**DRAFT** — docs lane, for lead/owner review. Adapts the repository's `AGENTS.md` to the consolidated single-trunk workspace on this Mac Studio. Inside `repo/`, `repo/AGENTS.md` remains the authoritative agent instruction file; this draft governs how agents work *from the workspace* (drafts, publishing, host limits).
**VERIFIED-AT:** 2026-12-01T07:15Z (UTC) — `git -C repo rev-parse main` = `dfb9dbb6c4c4ea988efbb0c416a332b84c4ff6d4`, branch `main` (paths/commands checked on this host; see `README-draft.md` appendix for the full check list and outputs; original batch 02:58Z, re-verified 03:54Z, 06:05Z and 07:15Z — the 07:15Z pass ran a recorded `test -e` existence check over every path cited here (command + output in `docs-index.md` §9)).
**Status 2026-12-01T03:54Z:** the lead commit `da39ace7f` folded the Studio-workspace, one-trunk and Studio-only rules directly into `repo/AGENTS.md` (verified: `git show da39ace7f -- AGENTS.md`; the `research/n64-research/...` pointers it now cites exist). This draft's hard rules now substantially duplicate that file; `repo/AGENTS.md` is authoritative — keep this draft as the docs-lane record and check it against the repo file before relying on it.

## Project in one line

A small, coherent language model whose inference runs on a **physical Nintendo 64** at **≥1 committed token/s**; product contract and gates in `repo/SPEC.md`; owner goal (ledger 69): *"a coherent language model at 1 token per second or better that uses all of the machine resources available."*

## Workspace

Root `/Users/tech/NVM/workspaces/Tensor64` (`~/NVM` → `/Volumes/sNVM`, same tree): `repo/` (the only Tensor64 checkout), `notes/`, `data-pointers/`, `handoffs/`, `research/` (independent repos), `artifacts/`, `lead/`, `team/`, `scratch/`, `private/` (**never touch**).

## Hard rules (from `team/PROTOCOL.md`; binding)

0. **Studio only.** No Mac Pro (`mac.local`/10.0.1.100, Gas City, its services, its SMB share), no other host without explicit owner OK. Verified on this host: no N64 toolchain install, no Ares application, no console — ROM builds/emulator runs/physical runs are not doable here.
1. **One trunk.** `repo/` on `main` is the only checkout. No branches, worktrees, clones, stashes. Read `repo/` by absolute path (read-only). Land work **only** with `lead/t64-publish <lane>` (deliverables in `notes/team/<lane>/deliver/` → `repo/docs/research_notes/team/<lane>/`, committed path-scoped, lock-serialized). Work not in `main` is not done.
2. Never touch `private/`. No GPU jobs. Don't delete files you did not create.
3. **Evidence over assertion.** Every claim cites a command + output or `path:line`. Say what you did not check.
4. Workers never contact the owner. Blockers/owner questions: one line each in `team/<lane>/ESCALATE.md`.
5. **Performance rules (added 2026-12-01 after a kernel panic from runaway scans):** never `grep -r` / `find` / `du` over `repo/`, `research/` or `artifacts/` roots. Use `git -C repo grep -n -I <pattern>` (tracked files), `git log -S`, or `rg` scoped to a named subdirectory with `--glob '!.git'`. Wrap slow commands in `timeout 60`. One heavy scan at a time; no short-interval polling. Git is memory-capped globally now.
6. **Cursor discipline.** Keep `team/<lane>/CURSOR.md` ≤30 lines, `Updated:` from `date -u` within 30 min of finishing; verify live state first (`date -u`, `git log -1`), reconcile cursor with disk, act. At ~70% context, write `team/<lane>/HANDOFF.md`.
7. STOP-AND-ASK: rewriting/deleting history or files, pushing, GPU use, reaching another host, or any owner question → append one line to `team/<lane>/ESCALATE.md` and continue other work or idle.

## Current priorities (from repo docs; verify before relying)

- Product contract: `repo/SPEC.md` — 2026-11-30 "Ultra" convention target, gates G1(a/b), G2, G3; 16K English tokenizer of record.
- Owner focus since 2026-11-14 (`repo/AGENTS.md`): **model coherence and accuracy** (`docs/research_notes/2026-11-14_model_quality_focus_plan.md`); speed work in parallel.
- Live work ledger: Beads (`t-train`, `t-demo` per the header of `docs/CURRENT_PROGRAM_STATUS.md`); the Paperclip plan SCO-864 is cancelled and Paperclip is a frozen archive.
- Missions: `repo/missions/lightning-teacher-match/`, `repo/missions/n64-runtime/` (active contracts); `repo/missions/diffusion-text-lm/` parked (no K=M cell beats the 2.825 tok/s AR baseline).
- Navigation: `repo/docs/INDEX.md` (checked 2026-10-29) and this lane's `docs-index.md` (de-duplicated topic index).

## Build & test quick reference (verified to exist; runnability noted)

From `repo/` root:

- `bash scripts/ci/run-portable-gates.sh` — the CI portable gates. **Runs on the Studio: verified EXIT=0** (Python 3.9.6).
- `./scripts/check_upstream_main_only.sh` — advisory origin branch check (not a gate). Verified EXIT=0 (one pre-existing advisory lease warning).
- `tests/` unit tests need pytest: **not runnable on the Studio as-is** (system python 3.9.6 lacks pytest; the repo's `.venv` has no working interpreter on this host — its python entries link to a Homebrew python3.14 install absent on this Mac). Run where a working venv exists.
- N64 ROM: `cd benchmarks/n64 && make -j4` with `N64_INST` pointing at an N64 toolchain install — Makefile present; that install is **absent on the Studio** → not runnable here.
- Ares: `benchmarks/n64/tools/run_ares_mac.sh …` — script present; the Ares application it invokes is **absent on the Studio** → not runnable here.
- Telemetry extraction: `python3 benchmarks/n64/extract_hardware_telemetry.py <file> -o out.csv` — present, pure Python.
- CI: `.github/workflows/ci.yml` (portable gates), `.github/workflows/private-asset-gate.yml` (privacy guard). Falcon checks (`scripts/ci/run-falcon-golden.sh`, `scripts/ci/verify-falcon-pack.sh`) are opt-in only.

## Where the data lives

Per `/Users/tech/NVM/workspaces/Tensor64/data-pointers/README.md` (scouted 2026-11-30): corpora on Mac Pro Vault (`t64-corpus` 1.31 TiB) and NVM (`Tensor64-Data` ~1.5 TiB); the completed run2 student checkpoints on Flux (step 23000 / 3.01 B tokens, fresh load-verification pending); d640/mix8k on WRX80 and Vault. Large data **does not move**; these locations are on other hosts — reference only, do not access from this lane.

## Console work (when the console is available)

All console work follows `repo/docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md`: wrap in `scripts/sc64_lock.py` (`with sc64_session(...)`), ROMs install crash recovery + status screen, recover with `python3 scripts/sc64_console_reset.py`. The SC64 lock is never held for git work. (Console is not on this host; these paths are verified present in `repo/` for when access is opened.)
