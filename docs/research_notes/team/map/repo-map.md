VERIFIED-AT: 2026-12-01T05:52:02Z — HEAD 41ccec45a3e27e62bf84bbf4def3fec842e52a87 (main; live check `date -u` + `git log -1` at 05:52Z, `git status --porcelain` clean except untracked `.claude/`)

# repo-map — Tensor64 one-trunk repo

Repo: `/Users/tech/NVM/workspaces/Tensor64/repo` — one trunk: `main` is the only branch/checkout; workers never edit it directly (landing only via `lead/t64-publish <lane>`).

**Metric definitions (recorded commands, run with the repo as cwd):**
- files = `git ls-files -- <dir> | wc -l` (tracked files only)
- size = `du -sh <dir>` (working tree, includes untracked/ignored content)
- last commit = `git log -1 --format=%cs -- <dir>` (last commit touching the path)
- key entry doc = from `ls <dir>` / `git ls-files -- <dir>`

**Collection & re-verification:** metrics collected 2026-12-01 01:30–01:50Z at HEAD `e7edfc8c`; re-verified 03:2x–03:57Z at HEAD `da39ace7f` (only `AGENTS.md` + `docs/` changed; `docs/` re-measured); re-verified 05:2x–05:52Z at HEADs `14a5c2fb5`→`41ccec45a` after further lane publishes (only `docs/` touched: 2615/69M/2026-11-30 at each check; every other row confirmed unchanged via `git diff --name-only`).

## Top-level directories (36)

| dir | purpose | files | size | last commit | key entry doc |
|---|---|---|---|---|---|
| .agents | Agent skills for the repo's AI tools (8 SKILL.md skill dirs) | 12 | 72K | 2026-11-23 | `skills/*/SKILL.md` |
| .claude | Local Claude Code config + plugins (untracked) | 0 | 104K | never tracked | `settings.local.json` |
| .codex | Local Codex plugins (untracked) | 0 | 100K | never tracked | `plugins/` (no doc) |
| .gc | Local Gas City seat config (untracked) | 0 | 16K | never tracked | `settings.json` |
| .github | GitHub Actions CI workflows | 2 | 8K | 2026-10-08 | `workflows/` (2 workflows) |
| .opencode | Local OpenCode plugins + skills (untracked) | 0 | 28K | never tracked | `skills/` (no doc) |
| .openrig | Local OpenRig runtime: context collector + compaction (untracked) | 0 | 212K | never tracked | `context-collector.cjs` |
| .paperclip | Empty local Paperclip marker (untracked) | 0 | 0B | never tracked | — (empty) |
| .pytest_cache | Auto-generated pytest cache (untracked) | 0 | 660K | never tracked | `README.md` (auto) |
| .venv | Python virtualenv (untracked) | 0 | 587M | never tracked | — |
| Agent | Empty placeholder directory (untracked) | 0 | 0B | never tracked | — (empty) |
| Markdown-Renderer | Markdown rendering experiments (font pareto, queue) | 64 | 394M | 2026-11-16 | `README.md` |
| Runtime | Runtime state dir (state/ares), empty (untracked) | 0 | 0B | never tracked | — (empty) |
| __pycache__ | Python bytecode cache (untracked) | 0 | 8K | never tracked | — |
| archive | Archived workspace history (paperclip-workspace) + private-catalog migration | 2386 | 139M | 2026-11-30 | `paperclip-workspace/AGENTS.md` (breakdown below) |
| audits | Independent audit receipts (fastpi capacity) | 3 | 80K | 2026-10-25 | `fastpi_capacity/TEST_RECEIPT.md` |
| benchmarks | N64/host benchmark ROMs and results | 3921 | 1.6G | 2026-11-30 | `n64/README.md` |
| build | Falcon build trees + Makefile `.before` snapshots | 1208 | 2.6G | 2026-11-30 | — (falcon_* trees, no doc) |
| codesign | Hardware/model codesign evidence (binding chains, tick e2e, event sim) | 3529 | 7.9G | 2026-11-30 | `README.md` |
| data | Falcon weight .bin files + miniature data | 7 | 7.1M | 2026-10-03 | — (raw data) |
| dist | Local dist payloads (cost-primitives-rev4, SC64 host tools); content gitignored since 2026-11-14 | 0 | 6.8M | 2026-11-14 (last touch; 0 tracked now) | — (`summercart64_payload/host-tools`) |
| docs | Project docs, research notes, team-lane deliverables | 2615 | 69M | 2026-11-30 | `INDEX.md` |
| eval_outputs | Eval sweep JSON outputs + datasets | 3 | 975M | 2026-10-03 | — (JSON outputs) |
| experiments | Experiment workspaces (g2b tokenizer, novel_n*, teacher transfer, dory, cloud probe) | 5317 | 3.4G | 2026-11-30 | — (per-experiment notes) |
| lanes | Research lane notes (t-tok-ops) | 10 | 44K | 2026-11-17 | `RESEARCH.md` |
| missions | Mission workspaces (n64-runtime, lightning-teacher-match, diffusion-text-lm, proof) | 179 | 2.0M | 2026-11-06 | `lightning-teacher-match/README.md` (SPEC/NOTES per mission) |
| n64-reference | N64 reference corpus | 11 | 64K | 2026-10-04 | `INDEX.md` |
| ops | Ops tooling (repository-hygiene gitignore, sabi-sc64 seat) | 11 | 92K | 2026-11-20 | — (`sabi-sc64/serve.zsh`) |
| persona | Persona specs + ultra persona experiments | 92 | 1.5M | 2026-11-05 | `1990S_EARLY_2000S_ASSISTANT_SPEC.md` |
| results | Persona eval results | 2 | 28K | 2026-10-11 | `PERSONA_EVAL_REPORT.md` |
| scripts | Repo scripts (probe ROM builds, checks) | 254 | 11M | 2026-11-30 | — (scripts, no doc) |
| tests | pytest test suite | 13 | 268K | 2026-11-25 | — (test_*.py) |
| toolchain-cache | N64 toolchain cache | 5 | 116M | 2026-10-02 | `README.md` |
| tools | Tooling (hilplan, g1score, cache sentinel, corpus tools) | 84 | 25M | 2026-11-30 | `DESKTOP_COMMANDER_TRANSPORT.md` |
| training_material | Training material | 100 | 3.2M | 2026-10-18 | `README.md` |
| unvetted | Unvetted third-party audits | 20 | 1.2M | 2026-10-06 | `glm53-flash-tensor64-audit-2026-10-06/README.md` |

Root files (not directories): `README.md` (still names the obsolete `/Volumes/NVM/AI Coding Projects/Tensor64` path — see stale-docs.md), `AGENTS.md` (rewritten 2026-11-30 in `da39ace7f` to Studio/one-trunk rules; no longer matches the stale patterns), `.gitignore`.

## archive/ breakdown (one level deeper)

`archive/` itself: 2386 tracked files, 139M, last commit 2026-11-30 — merged history of the paperclip workspace plus the private-catalog migration (3 commits merged under `archive/private-catalog/` in `e7edfc8c`).

### archive/paperclip-workspace (2380 tracked, 138M, 2026-11-30; entry `AGENTS.md`)

| child | purpose | files | size | last commit | key entry doc |
|---|---|---|---|---|---|
| .lead-tools | Lead task-generation scripts | 6 | 52K | 2026-11-30 | — (make_tasks_*.py) |
| .paperclip | Paperclip config | 3 | 0B | 2026-11-30 | — |
| .pcbridge | Paperclip bridge config | 1 | 4K | 2026-11-30 | — |
| g2a_decoding | G2-A decoding study (coherence) scripts + report | 40 | 392K | 2026-11-30 | `REPORT.md` |
| lead | Lead-lane workspace (cursors, handoffs, pebble25-opt) | 256 | 35M | 2026-11-30 | `CURSOR.md` |
| novel_n2_shadow_decoder | Novel lane: shadow decoder | 29 | 34M | 2026-11-30 | `README.md` |
| novel_n3_engram_trace | Novel lane: engram trace | 715 | 36M | 2026-11-30 | `README.md` |
| novel_n4_state_transactions | Novel lane: state transactions | 35 | 2.8M | 2026-11-30 | `README.md` |
| novel_n5_joint_acceptance | Novel lane: joint acceptance | 38 | 1.3M | 2026-11-30 | `README.md` |
| novel_n6_asset_map | Novel lane: asset map | 15 | 360K | 2026-11-30 | `README.md` |
| novel_n7_streaming_head | Novel lane: streaming head | 28 | 1.9M | 2026-11-30 | `README.md` |
| novel_n8_visible_generation | Novel lane: visible generation | 21 | 296K | 2026-11-30 | `README.md` |
| prompt-pack-20261031 | SCO prompt pack (SCO-335-E / SCO-339-A) | 6 | 28K | 2026-11-30 | `SCO-335-E.md` |
| reports | SCO reports (SCO-141) | 5 | 72K | 2026-11-30 | `SCO-141/report.md` |
| research | SCO research reports (sco143, sco156) | 10 | 124K | 2026-11-30 | `sco143/report.md` |
| sampler_cost | Sampler cost analysis (v0 C implementation) | 5 | 44K | 2026-11-30 | `REPORT.md` |
| sco127 | SCO-127 seat/endorsement workspace | 42 | 396K | 2026-11-30 | — (scripts + `seat/`) |
| sco136 | SCO-136 training-status / UNCLEAN snapshots | 99 | 2.3M | 2026-11-30 | — (JSON snapshots) |
| sco142 | SCO-142 report | 4 | 56K | 2026-11-30 | `report.md` |
| sco144 | SCO-144 report | 4 | 52K | 2026-11-30 | `report.md` |
| sco155 | SCO-155 report | 5 | 76K | 2026-11-30 | `report.md` |
| sco192 | SCO-192 report | 10 | 192K | 2026-11-30 | `report.md` |
| sco193 | SCO-193 report | 25 | 1.2M | 2026-11-30 | `report.md` |
| sco220 | SCO-220 report (static / rationale / ranked changes) | 4 | 52K | 2026-11-30 | `report.md` |
| sco299 | SCO-299 workspace | 19 | 108K | 2026-11-30 | — (no md) |
| sco303_memory | SCO-303 memory-layout work | 20 | 156K | 2026-11-30 | `REPORT.md` |
| sco339 | SCO-339 J4 scoring + preregistration | 243 | 2.2M | 2026-11-30 | `report.md` |
| sco340 | SCO-340 case work | 228 | 2.1M | 2026-11-30 | `PROGRESS.md` |
| sco414 | SCO-414 report + HF backend source inspection | 3 | 48K | 2026-11-30 | `UNCLEAN_sco414_report_20261103.md` |
| sco466 | SCO-466 watcher | 6 | 48K | 2026-11-30 | `watcher/README.md` |
| sco675 | SCO-675 kvslot work | 14 | 96K | 2026-11-30 | `kvslot/README.md` |
| senior-review-20261031 | Oct-31 senior review (ARGON high, restack, overnight salvage) | 361 | 14M | 2026-11-30 | `EVIDENCE_PACKET_v1.md` |
| terra-lead | Terra lead lane (AGENTS/GUIDANCE pair) | 70 | 1.9M | 2026-11-30 | `AGENTS.md` |
| vision | Autonomous-development vision doc | 1 | 96K | 2026-11-30 | `tensor64-autonomous-development-vision-v1.md` |
| vision-20261031 | glm/maya vision reports | 8 | 88K | 2026-11-30 | `SHARED_VISION_BRIEF.md` |

(Children sum to 2379 tracked files; +1 file at the `paperclip-workspace/` root = 2380.)

### archive/private-catalog (6 tracked, 436K, 2026-11-30; entry `migration.json`)

`migration.json`: first_post_migration_tip `571f3460b23e69d087ffb0980bee83d575c6411a`, github_history_rewritten `true`, history_map_sha256 `e84fe346…cd5ee`, independent backup `/Volumes/HGST64/Tensor64-private-backups`.

| child | purpose | files | size | last commit | key entry doc |
|---|---|---|---|---|---|
| history | Public-main commit map | 1 | 44K | 2026-11-30 | `public-main-commit-map.txt` |
| manifests | Codesign / physical SC64 result manifests (incl. retired-qwen) | 4 | 388K | 2026-11-30 | `codesign-results.json` |

(1 + 4 + `migration.json` at the root = 6.)

## Recorded commands (one per column)

```bash
# files (per dir, e.g.):
git -C /Users/tech/NVM/workspaces/Tensor64/repo ls-files -- docs | wc -l
# size:
du -sh /Users/tech/NVM/workspaces/Tensor64/repo/docs
# last commit:
git -C /Users/tech/NVM/workspaces/Tensor64/repo log -1 --format=%cs -- docs
# entry docs:
ls /Users/tech/NVM/workspaces/Tensor64/repo/<dir>        # + git ls-files -- <dir> where needed
# top-level universe:
ls -1 /Users/tech/NVM/workspaces/Tensor64/repo
# re-verification after HEAD moved e7edfc8c -> da39ace7f:
git -C /Users/tech/NVM/workspaces/Tensor64/repo diff --name-only e7edfc8c95dedd78d625d00da67b7aafe1b2318e..HEAD
```

Generated 2026-12-01 05:52Z by the map lane (re-verified at HEAD 41ccec45a).
