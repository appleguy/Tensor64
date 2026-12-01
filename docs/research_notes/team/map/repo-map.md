VERIFIED-AT: 2026-12-01T18:04:14Z — HEAD 7cb0898aa84cc4bc52020a091ebdc7ebc59d7c15 (main; live check `date -u` + `git log -1` at 18:04Z, `git status --porcelain` clean except untracked `.claude/`)

# repo-map — Tensor64 one-trunk repo

Repo: `/Users/tech/NVM/workspaces/Tensor64/repo` — one trunk: `main` is the only branch/checkout; workers never edit it directly (landing only via `lead/t64-publish <lane>`).

**Metric definitions (recorded commands, run with the repo as cwd):**
- files = `git ls-files -- <dir> | wc -l` (tracked files only)
- size = `du -sh <dir>` (working tree, includes untracked/ignored content)
- last commit = `git log -1 --format=%cs -- <dir>` (last commit touching the path)
- key entry doc = from `ls <dir>` / `git ls-files -- <dir>`

**Collection & re-verification:** metrics collected 2026-12-01 01:30–01:50Z at HEAD `e7edfc8c`; re-verified 03:2x–03:57Z at HEAD `da39ace7f` (only `AGENTS.md` + `docs/` changed; `docs/` re-measured); re-verified 05:2x–06:58Z at HEADs `14a5c2fb5`→`f717cf38a` (only `docs/` touched; tracked stale-set stable at 663 throughout); re-verified 17:46–18:04Z at HEADs `a5cb46497`→`7cb0898aa` after pebble25 lane publishes (only `docs/` touched: 2617/69M/2026-12-01; every other row confirmed unchanged via `git diff --name-only`; tracked stale-set stable at 662 throughout; archive size corrected to 265M after novel_n6_asset_map fixtures were found tracked).

## Top-level directories (36)

| dir | purpose | files | size | last commit | key entry doc | recorded commands (files · size · last commit) |
|---|---|---|---|---|---||---|
| .agents | Agent skills for the repo's AI tools (8 SKILL.md skill dirs) | 12 | 72K | 2026-11-23 | `skills/*/SKILL.md` | | `git ls-files -- .agents \| wc -l` · `du -sh .agents` · `git log -1 --format=%cs -- .agents` |
| .claude | Local Claude Code config + plugins (untracked) | 0 | 104K | never tracked | `settings.local.json` | | `git ls-files -- .claude \| wc -l` · `du -sh .claude` · `git log -1 --format=%cs -- .claude` |
| .codex | Local Codex plugins (untracked) | 0 | 100K | never tracked | `plugins/` (no doc) | | `git ls-files -- .codex \| wc -l` · `du -sh .codex` · `git log -1 --format=%cs -- .codex` |
| .gc | Local Gas City seat config (untracked) | 0 | 16K | never tracked | `settings.json` | | `git ls-files -- .gc \| wc -l` · `du -sh .gc` · `git log -1 --format=%cs -- .gc` |
| .github | GitHub Actions CI workflows | 2 | 8K | 2026-10-08 | `workflows/` (2 workflows) | | `git ls-files -- .github \| wc -l` · `du -sh .github` · `git log -1 --format=%cs -- .github` |
| .opencode | Local OpenCode plugins + skills (untracked) | 0 | 28K | never tracked | `skills/` (no doc) | | `git ls-files -- .opencode \| wc -l` · `du -sh .opencode` · `git log -1 --format=%cs -- .opencode` |
| .openrig | Local OpenRig runtime: context collector + compaction (untracked) | 0 | 212K | never tracked | `context-collector.cjs` | | `git ls-files -- .openrig \| wc -l` · `du -sh .openrig` · `git log -1 --format=%cs -- .openrig` |
| .paperclip | Empty local Paperclip marker (untracked) | 0 | 0B | never tracked | — (empty) | | `git ls-files -- .paperclip \| wc -l` · `du -sh .paperclip` · `git log -1 --format=%cs -- .paperclip` |
| .pytest_cache | Auto-generated pytest cache (untracked) | 0 | 660K | never tracked | `README.md` (auto) | | `git ls-files -- .pytest_cache \| wc -l` · `du -sh .pytest_cache` · `git log -1 --format=%cs -- .pytest_cache` |
| .venv | Python virtualenv (untracked) | 0 | 587M | never tracked | — | | `git ls-files -- .venv \| wc -l` · `du -sh .venv` · `git log -1 --format=%cs -- .venv` |
| Agent | Empty placeholder directory (untracked) | 0 | 0B | never tracked | — (empty) | | `git ls-files -- Agent \| wc -l` · `du -sh Agent` · `git log -1 --format=%cs -- Agent` |
| Markdown-Renderer | Markdown rendering experiments (font pareto, queue) | 64 | 394M | 2026-11-16 | `README.md` | | `git ls-files -- Markdown-Renderer \| wc -l` · `du -sh Markdown-Renderer` · `git log -1 --format=%cs -- Markdown-Renderer` |
| Runtime | Runtime state dir (state/ares), empty (untracked) | 0 | 0B | never tracked | — (empty) | | `git ls-files -- Runtime \| wc -l` · `du -sh Runtime` · `git log -1 --format=%cs -- Runtime` |
| __pycache__ | Python bytecode cache (untracked) | 0 | 8K | never tracked | — | | `git ls-files -- __pycache__ \| wc -l` · `du -sh __pycache__` · `git log -1 --format=%cs -- __pycache__` |
| archive | Archived workspace history (paperclip-workspace) + private-catalog migration | 2386 | 265M | 2026-12-01 | `paperclip-workspace/AGENTS.md` (breakdown below) | | `git ls-files -- archive \| wc -l` · `du -sh archive` · `git log -1 --format=%cs -- archive` |
| audits | Independent audit receipts (fastpi capacity) | 3 | 80K | 2026-10-25 | `fastpi_capacity/TEST_RECEIPT.md` | | `git ls-files -- audits \| wc -l` · `du -sh audits` · `git log -1 --format=%cs -- audits` |
| benchmarks | N64/host benchmark ROMs and results | 3926 | 1.6G | 2026-12-01 | `n64/README.md` | | `git ls-files -- benchmarks \| wc -l` · `du -sh benchmarks` · `git log -1 --format=%cs -- benchmarks` |
| build | Falcon build trees + Makefile `.before` snapshots | 1208 | 2.6G | 2026-11-30 | — (falcon_* trees, no doc) | | `git ls-files -- build \| wc -l` · `du -sh build` · `git log -1 --format=%cs -- build` |
| codesign | Hardware/model codesign evidence (binding chains, tick e2e, event sim) | 3529 | 7.9G | 2026-12-01 | `README.md` | | `git ls-files -- codesign \| wc -l` · `du -sh codesign` · `git log -1 --format=%cs -- codesign` |
| data | Falcon weight .bin files + miniature data | 7 | 7.1M | 2026-10-03 | — (raw data) | | `git ls-files -- data \| wc -l` · `du -sh data` · `git log -1 --format=%cs -- data` |
| dist | Local dist payloads (cost-primitives-rev4, SC64 host tools); content gitignored since 2026-11-14 | 0 | 6.8M | 2026-11-14 (last touch; 0 tracked now) | — (`summercart64_payload/host-tools`) | | `git ls-files -- dist \| wc -l` · `du -sh dist` · `git log -1 --format=%cs -- dist` |
| docs | Project docs, research notes, team-lane deliverables | 2617 | 69M | 2026-12-01 | `INDEX.md` | | `git ls-files -- docs \| wc -l` · `du -sh docs` · `git log -1 --format=%cs -- docs` |
| eval_outputs | Eval sweep JSON outputs + datasets | 3 | 975M | 2026-10-03 | — (JSON outputs) | | `git ls-files -- eval_outputs \| wc -l` · `du -sh eval_outputs` · `git log -1 --format=%cs -- eval_outputs` |
| experiments | Experiment workspaces (g2b tokenizer, novel_n*, teacher transfer, dory, cloud probe) | 5317 | 3.4G | 2026-11-30 | — (per-experiment notes) | | `git ls-files -- experiments \| wc -l` · `du -sh experiments` · `git log -1 --format=%cs -- experiments` |
| lanes | Research lane notes (t-tok-ops) | 10 | 44K | 2026-11-17 | `RESEARCH.md` | | `git ls-files -- lanes \| wc -l` · `du -sh lanes` · `git log -1 --format=%cs -- lanes` |
| missions | Mission workspaces (n64-runtime, lightning-teacher-match, diffusion-text-lm, proof) | 179 | 2.0M | 2026-11-06 | `lightning-teacher-match/README.md` (SPEC/NOTES per mission) | | `git ls-files -- missions \| wc -l` · `du -sh missions` · `git log -1 --format=%cs -- missions` |
| n64-reference | N64 reference corpus | 11 | 64K | 2026-10-04 | `INDEX.md` | | `git ls-files -- n64-reference \| wc -l` · `du -sh n64-reference` · `git log -1 --format=%cs -- n64-reference` |
| ops | Ops tooling (repository-hygiene gitignore, sabi-sc64 seat) | 11 | 92K | 2026-11-20 | — (`sabi-sc64/serve.zsh`) | | `git ls-files -- ops \| wc -l` · `du -sh ops` · `git log -1 --format=%cs -- ops` |
| persona | Persona specs + ultra persona experiments | 92 | 1.5M | 2026-11-05 | `1990S_EARLY_2000S_ASSISTANT_SPEC.md` | | `git ls-files -- persona \| wc -l` · `du -sh persona` · `git log -1 --format=%cs -- persona` |
| results | Persona eval results | 2 | 28K | 2026-10-11 | `PERSONA_EVAL_REPORT.md` | | `git ls-files -- results \| wc -l` · `du -sh results` · `git log -1 --format=%cs -- results` |
| scripts | Repo scripts (probe ROM builds, checks) | 257 | 12M | 2026-12-01 | — (scripts, no doc) | | `git ls-files -- scripts \| wc -l` · `du -sh scripts` · `git log -1 --format=%cs -- scripts` |
| tests | pytest test suite | 13 | 268K | 2026-11-25 | — (test_*.py) | | `git ls-files -- tests \| wc -l` · `du -sh tests` · `git log -1 --format=%cs -- tests` |
| toolchain-cache | N64 toolchain cache | 5 | 116M | 2026-10-02 | `README.md` | | `git ls-files -- toolchain-cache \| wc -l` · `du -sh toolchain-cache` · `git log -1 --format=%cs -- toolchain-cache` |
| tools | Tooling (hilplan, g1score, cache sentinel, corpus tools) | 84 | 25M | 2026-11-30 | `DESKTOP_COMMANDER_TRANSPORT.md` | | `git ls-files -- tools \| wc -l` · `du -sh tools` · `git log -1 --format=%cs -- tools` |
| training_material | Training material | 100 | 3.2M | 2026-10-18 | `README.md` | | `git ls-files -- training_material \| wc -l` · `du -sh training_material` · `git log -1 --format=%cs -- training_material` |
| unvetted | Unvetted third-party audits | 20 | 1.2M | 2026-10-06 | `glm53-flash-tensor64-audit-2026-10-06/README.md` | | `git ls-files -- unvetted \| wc -l` · `du -sh unvetted` · `git log -1 --format=%cs -- unvetted` |

Root files (not directories): `README.md` (still names the obsolete `/Volumes/NVM/AI Coding Projects/Tensor64` path — see stale-docs.md), `AGENTS.md` (rewritten 2026-11-30 in `da39ace7f` to Studio/one-trunk rules; no longer matches the stale patterns), `.gitignore`.

## archive/ breakdown (one level deeper)

`archive/` itself: 2386 tracked files, 265M, last commit 2026-12-01 — merged history of the paperclip workspace plus the private-catalog migration (3 commits merged under `archive/private-catalog/` in `e7edfc8c`).

### archive/paperclip-workspace (2380 tracked, 265M, 2026-12-01; entry `AGENTS.md`)

| child | purpose | files | size | last commit | key entry doc | recorded commands (files · size · last commit) |
|---|---|---|---|---|---||---|
| .lead-tools | Lead task-generation scripts | 6 | 52K | 2026-11-30 | — (make_tasks_*.py) | | `git ls-files -- archive/paperclip-workspace/.lead-tools \| wc -l` · `du -sh archive/paperclip-workspace/.lead-tools` · `git log -1 --format=%cs -- archive/paperclip-workspace/.lead-tools` |
| .paperclip | Paperclip config | 3 | 0B | 2026-11-30 | — | | `git ls-files -- archive/paperclip-workspace/.paperclip \| wc -l` · `du -sh archive/paperclip-workspace/.paperclip` · `git log -1 --format=%cs -- archive/paperclip-workspace/.paperclip` |
| .pcbridge | Paperclip bridge config | 1 | 4K | 2026-11-30 | — | | `git ls-files -- archive/paperclip-workspace/.pcbridge \| wc -l` · `du -sh archive/paperclip-workspace/.pcbridge` · `git log -1 --format=%cs -- archive/paperclip-workspace/.pcbridge` |
| g2a_decoding | G2-A decoding study (coherence) scripts + report | 40 | 392K | 2026-11-30 | `REPORT.md` | | `git ls-files -- archive/paperclip-workspace/g2a_decoding \| wc -l` · `du -sh archive/paperclip-workspace/g2a_decoding` · `git log -1 --format=%cs -- archive/paperclip-workspace/g2a_decoding` |
| lead | Lead-lane workspace (cursors, handoffs, pebble25-opt) | 256 | 35M | 2026-12-01 | `CURSOR.md` | | `git ls-files -- archive/paperclip-workspace/lead \| wc -l` · `du -sh archive/paperclip-workspace/lead` · `git log -1 --format=%cs -- archive/paperclip-workspace/lead` |
| novel_n2_shadow_decoder | Novel lane: shadow decoder | 29 | 34M | 2026-11-30 | `README.md` | | `git ls-files -- archive/paperclip-workspace/novel_n2_shadow_decoder \| wc -l` · `du -sh archive/paperclip-workspace/novel_n2_shadow_decoder` · `git log -1 --format=%cs -- archive/paperclip-workspace/novel_n2_shadow_decoder` |
| novel_n3_engram_trace | Novel lane: engram trace | 715 | 36M | 2026-11-30 | `README.md` | | `git ls-files -- archive/paperclip-workspace/novel_n3_engram_trace \| wc -l` · `du -sh archive/paperclip-workspace/novel_n3_engram_trace` · `git log -1 --format=%cs -- archive/paperclip-workspace/novel_n3_engram_trace` |
| novel_n4_state_transactions | Novel lane: state transactions | 35 | 2.8M | 2026-11-30 | `README.md` | | `git ls-files -- archive/paperclip-workspace/novel_n4_state_transactions \| wc -l` · `du -sh archive/paperclip-workspace/novel_n4_state_transactions` · `git log -1 --format=%cs -- archive/paperclip-workspace/novel_n4_state_transactions` |
| novel_n5_joint_acceptance | Novel lane: joint acceptance | 38 | 1.3M | 2026-11-30 | `README.md` | | `git ls-files -- archive/paperclip-workspace/novel_n5_joint_acceptance \| wc -l` · `du -sh archive/paperclip-workspace/novel_n5_joint_acceptance` · `git log -1 --format=%cs -- archive/paperclip-workspace/novel_n5_joint_acceptance` |
| novel_n6_asset_map | Novel lane: asset map | 15 | 126M | 2026-11-30 | `README.md` | | `git ls-files -- archive/paperclip-workspace/novel_n6_asset_map \| wc -l` · `du -sh archive/paperclip-workspace/novel_n6_asset_map` · `git log -1 --format=%cs -- archive/paperclip-workspace/novel_n6_asset_map` |
| novel_n7_streaming_head | Novel lane: streaming head | 28 | 1.9M | 2026-11-30 | `README.md` | | `git ls-files -- archive/paperclip-workspace/novel_n7_streaming_head \| wc -l` · `du -sh archive/paperclip-workspace/novel_n7_streaming_head` · `git log -1 --format=%cs -- archive/paperclip-workspace/novel_n7_streaming_head` |
| novel_n8_visible_generation | Novel lane: visible generation | 21 | 296K | 2026-11-30 | `README.md` | | `git ls-files -- archive/paperclip-workspace/novel_n8_visible_generation \| wc -l` · `du -sh archive/paperclip-workspace/novel_n8_visible_generation` · `git log -1 --format=%cs -- archive/paperclip-workspace/novel_n8_visible_generation` |
| prompt-pack-20261031 | SCO prompt pack (SCO-335-E / SCO-339-A) | 6 | 28K | 2026-11-30 | `SCO-335-E.md` | | `git ls-files -- archive/paperclip-workspace/prompt-pack-20261031 \| wc -l` · `du -sh archive/paperclip-workspace/prompt-pack-20261031` · `git log -1 --format=%cs -- archive/paperclip-workspace/prompt-pack-20261031` |
| reports | SCO reports (SCO-141) | 5 | 72K | 2026-11-30 | `SCO-141/report.md` | | `git ls-files -- archive/paperclip-workspace/reports \| wc -l` · `du -sh archive/paperclip-workspace/reports` · `git log -1 --format=%cs -- archive/paperclip-workspace/reports` |
| research | SCO research reports (sco143, sco156) | 10 | 124K | 2026-11-30 | `sco143/report.md` | | `git ls-files -- archive/paperclip-workspace/research \| wc -l` · `du -sh archive/paperclip-workspace/research` · `git log -1 --format=%cs -- archive/paperclip-workspace/research` |
| sampler_cost | Sampler cost analysis (v0 C implementation) | 5 | 44K | 2026-11-30 | `REPORT.md` | | `git ls-files -- archive/paperclip-workspace/sampler_cost \| wc -l` · `du -sh archive/paperclip-workspace/sampler_cost` · `git log -1 --format=%cs -- archive/paperclip-workspace/sampler_cost` |
| sco127 | SCO-127 seat/endorsement workspace | 42 | 396K | 2026-11-30 | — (scripts + `seat/`) | | `git ls-files -- archive/paperclip-workspace/sco127 \| wc -l` · `du -sh archive/paperclip-workspace/sco127` · `git log -1 --format=%cs -- archive/paperclip-workspace/sco127` |
| sco136 | SCO-136 training-status / UNCLEAN snapshots | 99 | 2.3M | 2026-11-30 | — (JSON snapshots) | | `git ls-files -- archive/paperclip-workspace/sco136 \| wc -l` · `du -sh archive/paperclip-workspace/sco136` · `git log -1 --format=%cs -- archive/paperclip-workspace/sco136` |
| sco142 | SCO-142 report | 4 | 56K | 2026-11-30 | `report.md` | | `git ls-files -- archive/paperclip-workspace/sco142 \| wc -l` · `du -sh archive/paperclip-workspace/sco142` · `git log -1 --format=%cs -- archive/paperclip-workspace/sco142` |
| sco144 | SCO-144 report | 4 | 52K | 2026-11-30 | `report.md` | | `git ls-files -- archive/paperclip-workspace/sco144 \| wc -l` · `du -sh archive/paperclip-workspace/sco144` · `git log -1 --format=%cs -- archive/paperclip-workspace/sco144` |
| sco155 | SCO-155 report | 5 | 76K | 2026-11-30 | `report.md` | | `git ls-files -- archive/paperclip-workspace/sco155 \| wc -l` · `du -sh archive/paperclip-workspace/sco155` · `git log -1 --format=%cs -- archive/paperclip-workspace/sco155` |
| sco192 | SCO-192 report | 10 | 192K | 2026-11-30 | `report.md` | | `git ls-files -- archive/paperclip-workspace/sco192 \| wc -l` · `du -sh archive/paperclip-workspace/sco192` · `git log -1 --format=%cs -- archive/paperclip-workspace/sco192` |
| sco193 | SCO-193 report | 25 | 1.2M | 2026-11-30 | `report.md` | | `git ls-files -- archive/paperclip-workspace/sco193 \| wc -l` · `du -sh archive/paperclip-workspace/sco193` · `git log -1 --format=%cs -- archive/paperclip-workspace/sco193` |
| sco220 | SCO-220 report (static / rationale / ranked changes) | 4 | 52K | 2026-11-30 | `report.md` | | `git ls-files -- archive/paperclip-workspace/sco220 \| wc -l` · `du -sh archive/paperclip-workspace/sco220` · `git log -1 --format=%cs -- archive/paperclip-workspace/sco220` |
| sco299 | SCO-299 workspace | 19 | 108K | 2026-11-30 | — (no md) | | `git ls-files -- archive/paperclip-workspace/sco299 \| wc -l` · `du -sh archive/paperclip-workspace/sco299` · `git log -1 --format=%cs -- archive/paperclip-workspace/sco299` |
| sco303_memory | SCO-303 memory-layout work | 20 | 156K | 2026-11-30 | `REPORT.md` | | `git ls-files -- archive/paperclip-workspace/sco303_memory \| wc -l` · `du -sh archive/paperclip-workspace/sco303_memory` · `git log -1 --format=%cs -- archive/paperclip-workspace/sco303_memory` |
| sco339 | SCO-339 J4 scoring + preregistration | 243 | 2.2M | 2026-11-30 | `report.md` | | `git ls-files -- archive/paperclip-workspace/sco339 \| wc -l` · `du -sh archive/paperclip-workspace/sco339` · `git log -1 --format=%cs -- archive/paperclip-workspace/sco339` |
| sco340 | SCO-340 case work | 228 | 2.1M | 2026-11-30 | `PROGRESS.md` | | `git ls-files -- archive/paperclip-workspace/sco340 \| wc -l` · `du -sh archive/paperclip-workspace/sco340` · `git log -1 --format=%cs -- archive/paperclip-workspace/sco340` |
| sco414 | SCO-414 report + HF backend source inspection | 3 | 48K | 2026-11-30 | `UNCLEAN_sco414_report_20261103.md` | | `git ls-files -- archive/paperclip-workspace/sco414 \| wc -l` · `du -sh archive/paperclip-workspace/sco414` · `git log -1 --format=%cs -- archive/paperclip-workspace/sco414` |
| sco466 | SCO-466 watcher | 6 | 48K | 2026-11-30 | `watcher/README.md` | | `git ls-files -- archive/paperclip-workspace/sco466 \| wc -l` · `du -sh archive/paperclip-workspace/sco466` · `git log -1 --format=%cs -- archive/paperclip-workspace/sco466` |
| sco675 | SCO-675 kvslot work | 14 | 96K | 2026-11-30 | `kvslot/README.md` | | `git ls-files -- archive/paperclip-workspace/sco675 \| wc -l` · `du -sh archive/paperclip-workspace/sco675` · `git log -1 --format=%cs -- archive/paperclip-workspace/sco675` |
| senior-review-20261031 | Oct-31 senior review (ARGON high, restack, overnight salvage) | 361 | 14M | 2026-11-30 | `EVIDENCE_PACKET_v1.md` | | `git ls-files -- archive/paperclip-workspace/senior-review-20261031 \| wc -l` · `du -sh archive/paperclip-workspace/senior-review-20261031` · `git log -1 --format=%cs -- archive/paperclip-workspace/senior-review-20261031` |
| terra-lead | Terra lead lane (AGENTS/GUIDANCE pair) | 70 | 1.9M | 2026-11-30 | `AGENTS.md` | | `git ls-files -- archive/paperclip-workspace/terra-lead \| wc -l` · `du -sh archive/paperclip-workspace/terra-lead` · `git log -1 --format=%cs -- archive/paperclip-workspace/terra-lead` |
| vision | Autonomous-development vision doc | 1 | 96K | 2026-11-30 | `tensor64-autonomous-development-vision-v1.md` | | `git ls-files -- archive/paperclip-workspace/vision \| wc -l` · `du -sh archive/paperclip-workspace/vision` · `git log -1 --format=%cs -- archive/paperclip-workspace/vision` |
| vision-20261031 | glm/maya vision reports | 8 | 88K | 2026-11-30 | `SHARED_VISION_BRIEF.md` | | `git ls-files -- archive/paperclip-workspace/vision-20261031 \| wc -l` · `du -sh archive/paperclip-workspace/vision-20261031` · `git log -1 --format=%cs -- archive/paperclip-workspace/vision-20261031` |

(Children sum to 2379 tracked files; +1 file at the `paperclip-workspace/` root = 2380.)

### archive/private-catalog (6 tracked, 436K, 2026-11-30; entry `migration.json`)

`migration.json`: first_post_migration_tip `571f3460b23e69d087ffb0980bee83d575c6411a`, github_history_rewritten `true`, history_map_sha256 `e84fe346…cd5ee`, independent backup `/Volumes/HGST64/Tensor64-private-backups`.

| child | purpose | files | size | last commit | key entry doc | recorded commands (files · size · last commit) |
|---|---|---|---|---|---||---|
| history | Public-main commit map | 1 | 44K | 2026-11-30 | `public-main-commit-map.txt` | | `git ls-files -- archive/private-catalog/history \| wc -l` · `du -sh archive/private-catalog/history` · `git log -1 --format=%cs -- archive/private-catalog/history` |
| manifests | Codesign / physical SC64 result manifests (incl. retired-qwen) | 4 | 388K | 2026-11-30 | `codesign-results.json` | | `git ls-files -- archive/private-catalog/manifests \| wc -l` · `du -sh archive/private-catalog/manifests` · `git log -1 --format=%cs -- archive/private-catalog/manifests` |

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

Generated 2026-12-01 18:04Z by the map lane (re-verified at HEAD 7cb0898aa).
