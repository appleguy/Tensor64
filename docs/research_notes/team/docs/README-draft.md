# Tensor64 — consolidated workspace README (DRAFT)

**DRAFT** — docs lane, for lead/owner review. This is not yet the repository README; it describes the *consolidated* project as it exists on this Mac Studio after the 2026-11-30/12-01 consolidation.
**VERIFIED-AT:** 2026-12-01T02:58Z (UTC) — every path and command cited below was checked at this time on this host (check commands and outputs in the appendix). Repo HEAD at verification: `e7edfc8c95` (2026-11-30, "archive: merge the private catalog history"), branch `main`.
**Re-verified:** 2026-12-01T03:54Z — repo HEAD advanced to `da39ace7f` ("docs(AGENTS): Studio workspace, one-trunk and Studio-only rules", tensor64-lead): `repo/AGENTS.md` now itself encodes the workspace path, one-trunk and Studio-only rules (this draft remains consistent with it). The `research/n64-research/AGENTS.md` and `research/n64-research/n64-reference/RESEARCH_MAP.md` paths cited there were verified present.

## What this is

Tensor64 builds a small, genuinely coherent language model whose inference runs on a **physical Nintendo 64** (VR4300 @ 93.75 MHz + RSP @ 62.5 MHz, 8 MiB Expansion Pak, SummerCart64 "SC64") at **≥1 committed token/second**. The product contract, acceptance gates (G1/G2/G3) and tokenizer-of-record are in `repo/SPEC.md` (target: 2026-11-30 "Ultra" convention demo). Owner goal (ledger 69): *"a coherent language model at 1 token per second or better that uses all of the machine resources available."*

As of 2026-11-30 the project was consolidated onto this Mac Studio: **one checkout, one trunk** (`repo/` on `main`); large training data and checkpoints stayed on their original hosts (see "Where the data lives").

## Workspace

Root: `/Users/tech/NVM/workspaces/Tensor64` (`~/NVM` is a symlink to `/Volumes/sNVM`; both spellings resolve to the same tree — verified).

| Path | What it is |
|---|---|
| `repo/` | The single Tensor64 git checkout, branch `main` (verified `git branch --show-current` = `main`) |
| `notes/` | Discovery reports, `MOVE-LOG.md` (move/delete audit), `triage/`, lane workspaces `notes/team/<lane>/` |
| `data-pointers/README.md` | Where the large data lives (it does not move) — the authority for data locations |
| `handoffs/` | Prior handoff docs (2026-11-30 lead packet + handoff report) |
| `research/` | Independent repos: `n64-research/`, `t64-ml-research/` (relocated, not part of the trunk) |
| `artifacts/` | Non-git outputs kept on purpose (`paperclip/`, `reconciled/`) |
| `lead/` | Lead identity, cursor, `t64-commit` / `t64-publish` tools |
| `team/` | `PROTOCOL.md`, roster, per-lane `CURSOR.md`/`GOAL.txt`/`ESCALATE.md` |
| `scratch/` | Temporary work |
| `private/` | **Never touch** (owner rule; off-limits to all agents) |

## One trunk (single checkout, `main` only)

- `/Users/tech/NVM/workspaces/Tensor64/repo` on `main` is the only branch/checkout of Tensor64. **No branches, worktrees, clones or stashes** (owner-confirmed workflow; `team/PROTOCOL.md` rule 1).
- Workers never edit `repo/` directly. Drafts go under `notes/team/<lane>/`, final deliverables under `notes/team/<lane>/deliver/`, and they land in main **only** with `lead/t64-publish <lane>` (copies to `repo/docs/research_notes/team/<lane>/` and commits just that folder, lock-serialized).
- The lead/driver commit on main with `lead/t64-commit -m "msg" -- <paths>` (path-scoped, serialized, never `commit -a`).
- **Push is never an agent action**; the driver pushes only after a READY push-readiness scan (`notes/team/push/`).

## Studio only

All work happens on this Mac Studio (10.0.1.200). **No Mac Pro** (`mac.local` / 10.0.1.100, Gas City, its services, SMB `/Volumes/NVM`), no Flux/WRX80 or any other host without explicit owner OK (`team/PROTOCOL.md` rule 0). Verified consequences on this host (2026-12-01):

- The N64 toolchain `~/.local/share/n64-toolchain` is **not installed** here → N64 ROM builds cannot be executed on the Studio.
- Ares `/Applications/ares.app` is **not installed** here → emulator runs cannot be executed on the Studio.
- The physical console (SC64) is not on this host.

These capabilities live on the Mac Pro (off limits); they are described below because the repo docs reference them.

## Build & test (per the repo's own docs; commands verified to exist)

Run from `repo/` root:

1. **Portable unit gates** (the CI "macOS core gates" job, `.github/workflows/ci.yml`):
   `bash scripts/ci/run-portable-gates.sh`
   Runs `scripts/test_hardware_telemetry_extractor.py`, `scripts/test_sc64_capture_artifacts.py`, `scripts/test_sc64_live_policy.py` plus `py_compile` of the capture/live/physical scripts. **Verified on the Studio: EXIT=0, all unittest suites OK (Python 3.9.6).**
2. **Advisory preflight** (status check, not a gate — `docs/REPOSITORY_WORKFLOW.md`):
   `./scripts/check_upstream_main_only.sh`
   Contacts `origin` and reports any branch other than `main`. **Verified: EXIT=0** with an advisory line about a pre-existing origin branch `lane/t-torch-parity-20261109-0306` lacking a worktree lease (not created by this lane; left alone).
3. **Unit tests**: `tests/` (13 `test_*.py` files + `verify_b1_q14_pack.py`, repo-root `conftest.py` sets the SC64 hold path for hardware-free tests). The repo docs assume a venv with pytest; on this Studio the system `python3` (`/usr/bin/python3`, 3.9.6) has **no pytest module** and `repo/.venv/bin/python3.14` is a **broken symlink** (target `/opt/homebrew/opt/python@3.14/bin/python3.14` absent — the venv was built for a different Mac; `[ -e ]` fails — an expected-absent path, not cited as available), so `python3 -m pytest tests/` is **not runnable here as-is** (verified outputs in appendix).
4. **N64 ROM builds** (per `benchmarks/n64/README.md` and `docs/ENVIRONMENT_MAP_MAC_2026-10-03.md`):
   `cd benchmarks/n64 && export N64_INST="$HOME/.local/share/n64-toolchain" && make -j4 ...`
   `benchmarks/n64/Makefile` is present and requires `N64_INST`; the toolchain path is absent on this Studio (verified) → **not runnable here** (Studio-only rule).
5. **Emulator runs** (per `benchmarks/n64/README.md`): `benchmarks/n64/tools/run_ares_mac.sh <rom> <run-name> ...` — script present (verified); `/Applications/ares.app` absent on this Studio → **not runnable here**.
6. **Telemetry extraction** (host-side, per `benchmarks/n64/README.md`): `python3 extract_hardware_telemetry.py <sram-or-ram-file> -o out.csv` from `benchmarks/n64/` — script present (verified); pure Python, runnable wherever the raw capture exists.

CI definition (verified present): `.github/workflows/ci.yml` (portable gates on the self-hosted Mac runner) and `.github/workflows/private-asset-gate.yml` (privacy guard: `scripts/ci/private_asset_guard.py` + `scripts/ci/test_private_asset_guard.py`). Falcon exact-output/pack checks are **not** default gates; `scripts/ci/run-falcon-golden.sh` and `scripts/ci/verify-falcon-pack.sh` exist for explicitly requested Falcon regression work only.

## Where the data lives (per `data-pointers/README.md`, scouted 2026-11-30)

Owner rule (2026-11-30): repository copies consolidated onto the Studio; **large training data and checkpoints do not move**.

- **Mac Pro, Vault (ZFS):** `/Volumes/Vault/Agentic/Tensor64/working/t64-corpus` (1.31 TiB acquisition/curated corpora) and `.../working/t64q1` (Q1 checkpoints); plus `d640-*`/KD/refresh runs under `/Volumes/Vault/Tensor64/`.
- **Mac Pro, NVM:** `/Volumes/NVM/Tensor64-Data/{g2,g3_work,g4a_work}` (~1.5 TiB working corpora); hardware-evidence workspaces under `/Volumes/NVM/AI_Coding_Projects/Tensor64-work/` (evidence workspaces — a different directory from the consolidated checkout, cited from `data-pointers/README.md`; the substring `AI_Coding_Projects/Tensor64` is the old-checkout path only as a prefix).
- **Flux (10.0.1.68):** `/home/tech/t64/fresh/run2/` — the **completed** student training (step 23000 / 3.01 B tokens; `final.pt` 3.7 GB, `latest.pt` 11.17 GB); fresh load/content verification still not done.
- **WRX80 (10.0.2.100):** `/srv/wNVM` d640 run/perf checkpoints and mix8k corpora (~80 GB).

These are read-only references from this lane; the paths are on other hosts and are **not accessible from the Studio** under the Studio-only rule (the Studio `Tensor64-Private` symlink does not resolve — noted as stale in `data-pointers/README.md`).

## Reading the repository docs

Start here, in order: `repo/README.md` → `repo/SPEC.md` (product contract) → `repo/AGENTS.md` (agent operating rules; since `da39ace7f` it also encodes the Studio workspace, one-trunk and Studio-only rules) → `repo/docs/INDEX.md` (navigation index, checked 2026-10-29) → `repo/docs/REPOSITORY_WORKFLOW.md`. A de-duplicated, topic-grouped index of the whole docs tree (with superseded/duplicate marks and evidence) is this lane's `docs-index.md` (same deliver/ folder).

## Verification appendix (check command → observed output, 2026-12-01T02:58Z)

All checks ran on this Mac Studio; `repo/`-relative paths were checked with `cd /Users/tech/NVM/workspaces/Tensor64/repo && [ -e <path> ]` in one loop (every line printed `OK`, none `MISS`).

| Cited item | Check | Output |
|---|---|---|
| Repo HEAD / branch | `git -C repo log -1 --format='%H %ci %s'`; `git -C repo branch --show-current` | `e7edfc8c95... 2026-11-30 ... archive: merge the private catalog history`; `main` |
| Workspace root + entries | `ls /Users/tech/NVM/workspaces/Tensor64` | `CURSOR.md GOAL.md artifacts data-pointers driver handoffs lead notes private repo research scratch team` |
| `notes/team/docs/deliver/` | `ls -la` | exists (empty until this publish) |
| `data-pointers/README.md`, `lead/t64-commit`, `lead/t64-publish`, `team/PROTOCOL.md` | `ls <each>` | all present |
| 45 repo paths (README/AGENTS/CLAUDE/SPEC/USER_REQUIREMENTS/CURSOR/RESULT/RESUME; docs/INDEX, REPOSITORY_WORKFLOW, PROJECT_BRIEF, RESEARCH_LOG, PORTFOLIO_LANES, SELF_HOSTED_CI, PARKED, AGENT_REFERENCE_DETAIL, CURRENT_PROGRAM_STATUS, PRIVATE_ASSET_AND_LAN_IMPLEMENTATION, PHYSICAL_N64_BENCHMARK_LADDER, REAL_HARDWARE_TELEMETRY_ROM_PLAN, ENVIRONMENT_MAP_MAC_2026-10-03, research_notes/2026-10-29_repo_organization_proposal_v1.md, research_notes/2026-10-13_principal_architect_cursor.md, research_notes/ULTRA_DECISION_LEDGER.md; scripts/ci/run-portable-gates.sh, scripts/check_upstream_main_only.sh, scripts/ci/run-falcon-golden.sh, scripts/ci/verify-falcon-pack.sh, scripts/sc64_lock.py, scripts/sc64_console_reset.py; benchmarks/n64/{Makefile,README.md,tools/run_ares_mac.sh,extract_hardware_telemetry.py}; codesign/{README.md,event_sim/README.md}; n64-reference/INDEX.md; missions/{lightning-teacher-match,n64-runtime,diffusion-text-lm}/SPEC.md; .github/workflows/{ci.yml,private-asset-gate.yml}; conftest.py; tests) | existence loop | all `OK` |
| Portable gate | `bash scripts/ci/run-portable-gates.sh` | `EXIT=0`; last suite `Ran 18 tests ... OK` |
| Preflight | `./scripts/check_upstream_main_only.sh` | `EXIT=0`; advisory: `lane/t-torch-parity-20261109-0306 has no worktree lease` (pre-existing, not ours) |
| N64 toolchain | `ls -d ~/.local/share/n64-toolchain` | `No such file or directory` (absent on Studio) |
| Ares | `ls -d /Applications/ares.app` | `No such file or directory` (absent on Studio) |
| System Python (the real interpreter on this Studio) | `which python3`; `python3 --version` | `/usr/bin/python3`; `Python 3.9.6` |
| pytest on system python | `python3 -m pytest --version` | `No module named pytest` (resolves to `/Applications/Xcode.app/Contents/Developer/usr/bin/python3`) |
| Repo venv interpreter — **expected-absent** (broken symlink) | `ls -l .venv/bin/python3.14`; `[ -e .venv/bin/python3.14 ]`; `.venv/bin/python3.14 --version` | link exists `→ /opt/homebrew/opt/python@3.14/bin/python3.14` but target absent (venv built for a different Mac) → `[ -e ]` fails, `no such file or directory`. Recorded as evidence of absence only — **not cited as an available path** |
| `~/NVM` symlink | `ls -ld /Users/tech/NVM/workspaces/Tensor64 /Volumes/sNVM/workspaces/Tensor64` | both resolve to the same directory (Nov 30 17:19) |

Re-verification 2026-12-01T03:54Z (after lead commit `da39ace7f`):

| Cited item | Check | Output |
|---|---|---|
| Main advanced, docs folder untouched | `git log --oneline e7edfc8c9..da39ace7f`; `git show --stat da39ace7f \| head` | `da39ace7f` (AGENTS.md, 1 file +10/-6), `0573a203c` (this lane), `c8d0243e4` (tok lane); no other doc changes |
| New n64-research pointers in repo AGENTS.md | `ls -d research/n64-research/AGENTS.md research/n64-research/n64-reference/RESEARCH_MAP.md` | both present |

Not cited as available (checked, absent, or stale): `repo/data/falcon-h1-tiny-90m-g64.t64f` (referenced by `docs/ENVIRONMENT_MAP_MAC_2026-10-03.md`; not present in the consolidated checkout — `ls data/` shows only `.bin` permutation/centroid files and `miniature/`; built packs exist at `build/falcon_sd/falcon.t64f` and `build/falcon_sd_actual/falcon.t64f`).
