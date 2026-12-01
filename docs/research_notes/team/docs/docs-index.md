# Tensor64 docs index (de-duplicated, by topic) — DRAFT

**DRAFT** — docs lane. **VERIFIED-AT:** 2026-12-01T06:05Z (UTC) — `git -C repo rev-parse main` = `f7493c01b1f78dd0b0d3cc277bfbdbbee48049e9`, branch `main` (original inventory batch 2026-12-01 01:25–01:45 UTC at HEAD `e7edfc8c95`; re-checked 03:54Z after `da39ace7f` (lead, "docs(AGENTS): Studio workspace…", which touched only `AGENTS.md`), and again 06:05Z — since the inventory only lane-deliverable folders under `docs/research_notes/team/*` changed, verified `git diff --name-only e7edfc8c95..f7493c01b -- docs/` excluding `team/` = empty). Paths are relative to `/Users/tech/NVM/workspaces/Tensor64/repo/`.
**Map-lane consistency:** `notes/team/map/deliver/` was empty at first verification (2026-12-01T02:58Z), then the map lane published `repo-map.md` + `stale-docs.md` (commit `402f183ca`, republished `48acb152f`/`ea135ed5e`, `f7493c01b`; current versions VERIFIED-AT 2026-12-01T05:52Z — repo-map re-verified at HEAD `41ccec45a`, stale-docs total revised to 1774 incl. 1101 ignored files after correcting a failed earlier scan). Reconciled 2026-12-01T06:13Z — see §8.

## Recorded inventory commands (and outputs)

```
$ cd repo && find docs -type f | wc -l                      → 2609
$ cd repo && find docs -type d | sort                       → 137 directories (docs, convention, infra, iterations, research, research/model_configs, research_notes(+subdirs), review(+17), transcripts(+2), web-bundles)
$ cd repo && find docs -maxdepth 1 -type f | wc -l          → 74 top-level docs/ files
$ cd repo/docs/research_notes && ls | grep -c '^2026-'      → 1051 dated top-level files
$ cd repo/docs/research_notes && ls *.md | grep -vc '^2026-'→ 19 undated .md
$ per-directory counts (find <dir> -maxdepth 1 -type f | wc -l) → research_notes 1061 top-level; archive/ 122; d640-train-speed/sources 296; lfm3_topk_serving/sources 231; t64_engram_training_recipe/sources 227
```
All scans were scoped to the named `docs/` subdirectory (per team performance rules; no repo-root scans).

Date spread of dated top-level research_notes (1051): Oct 10:15 · 11:87 · 12:55 · 13:34 · 14:23 · 15:19 · 16:20 · 17:39 · 18:29 · 19:132 · 20:157 · 21:56 · 22:44 · 23:33 · 24:107 · 25:55 · 26:11 · 27:8 · 29:45 · Nov 3:2 · 4:1 · 10:11 · 11:5 · 12:1 · 14:1 · 16:1 · 17:34 · 18:8 · 19:2 · 20:8 · 25:3 · 26:4 (one filename has a bare `2026-11-` prefix).

Status labels: **current** (live entry point) · **historical** (dated evidence, keep) · **superseded** (replaced; evidence given) · **dup-candidate** (possible duplicate; evidence given, no action authorized).

## 1. Root-level documents (repo/)

| File | Status | Note / evidence |
|---|---|---|
| `README.md` | current (front door) | Project front door; line 15 still names the obsolete `/Volumes/NVM/AI Coding Projects/Tensor64` checkout (space variant — noted by map lane `repo-map.md`; outside stale-docs' literal pattern table); links `docs/CURRENT_PROGRAM_STATUS.md` as "authoritative priority order" — but that file now self-declares historical (see §3), so treat README's status section (Oct 1 benchmark narratives) as historical |
| `AGENTS.md` | current | Authoritative agent rules (with `docs/REPOSITORY_WORKFLOW.md`); 2026-11-14 coherence/accuracy focus; updated `da39ace7f` (2026-11-30T19:34-08:00): now encodes the Studio workspace path, one-trunk and Studio-only rules, and repoints the n64-research corpus to `~/NVM/workspaces/Tensor64/research/n64-research` (pointer paths verified present) |
| `CLAUDE.md` | current | 3-line pointer: `@AGENTS.md` only |
| `SPEC.md` | current | Product contract: 2026-11-30 target, gates G1/G2/G3, 16K tokenizer of record |
| `USER_REQUIREMENTS.md` | current | Persona/education contract; the copy SPEC.md and CURRENT_PROGRAM_STATUS link |
| `CURSOR.md` | current (seat) | Resume cursor `t-train.26` (2026-11-17 corpus-refresh state) |
| `RESULT.md` | current (lane) | 2026-11-30 lane result (b-5fbif slices) |
| `RESUME.md` | historical | 2026-10-23 pause note (zagent-trainopt worktree era); do not resume from it |
| `AGENTS.md.before-20261107-consolidate` | superseded | Pre-consolidation snapshot (30 KB vs current 8.9 KB); superseded by `AGENTS.md` |
| `CLAUDE.md.before-20261122T182135Z-apm-context` | superseded | Timestamped pre-change snapshot |
| `RESULT.md.before-20261116-t64-ecz3-resident` | superseded | Timestamped pre-change snapshot |

## 2. docs/ — current entry points

| File | Status | Note |
|---|---|---|
| `INDEX.md` | current | The single navigation index (SCO-147 index contract; checked 2026-10-29) |
| `PROJECT_BRIEF.md` | historical record | Initial mission; still referenced by README |
| `RESEARCH_LOG.md` | current (log) | Dated findings log, newest-first entries |
| `PLANNING_ITERATIONS.md` | current | Evidence/experiment loop, queue, standing rules |
| `PORTFOLIO_LANES.md` | current (routing) | H/C/M/X lanes, updated 2026-10-15 |
| `REPOSITORY_WORKFLOW.md` | current | Authoritative checkout/branch/preflight rules (its checkout path predates consolidation — see §5) |
| `AGENT_REFERENCE_DETAIL.md` | current | Skills list, Falcon gates, SC64 protocol detail |
| `SELF_HOSTED_CI.md` | current | CI topology/gates (2026-10-05) |
| `PARKED.md` | current | Parked: Neural Composer, N64brew mirror (2026-10-27) with revive triggers |
| `PRIVATE_ASSET_AND_LAN_IMPLEMENTATION.md` | current | Private-asset storage rules after history rewrite |
| `PHYSICAL_N64_BENCHMARK_LADDER.md`, `REAL_HARDWARE_TELEMETRY_ROM_PLAN.md` | current (plans) | Hardware characterization plans |
| `infra/SC64_DEVICE_SHARING_PROTOCOL.md` | current | Console lock protocol (mandated by AGENTS.md) |
| `infra/SC64_HOLD_ADMISSION_AUDIT.md` | historical | Admission audit record |
| `convention/README.md` | current | Convention (visitor demo) notes |

## 3. docs/ — status/cursor docs with overlapping roles (reconcile before relying)

| File | Status | Evidence |
|---|---|---|
| `CURRENT_PROGRAM_STATUS.md` | **superseded** (self-declared) | Header: "Historical snapshot only… Superseded — 2026-11-05"; Oct-10 snapshot retained in `<details>`; live plan moved to Beads `t-train`/`t-demo`, Paperclip SCO-864 cancelled |
| `ACTIVE_CODESIGN_EXECUTION_PLAN.md` | **superseded** | SCO-147 proposal (2026-10-29, §"stale current-state assertions" line 168): "superseded by current Paperclip mission ownership and root SPEC.md… Do not route new work from these documents" |
| `CODESIGN_EXECUTION_CURSOR.md` | **superseded** | Same SCO-147 finding (line 168) |
| `research_notes/2026-10-13_principal_architect_cursor.md` | **stale / mis-named** (conflict) | SCO-147 line 169: internally titled "t64-training cursor", unresolved `{{dt}}`, says goal paused + NO-GO + leakage hold open; yet AGENTS.md/PORTFOLIO_LANES.md still call it the "authoritative live cursor" — treat as historical until reconciled |
| `research_notes/2026-10-19_codesign_lead_cursor.md` | historical | SCO-147 line 170: "leakage hold stays OPEN" statements predate the 2026-10-29 owner direction |
| `research_notes/t64-training/LOG.md` | historical (chronology) | SCO-147 line 171: dated entries with stale hold wording; keep as record |

## 4. Duplicate / superseded candidates (with evidence; no action authorized)

1. **N64 native architecture study pair** — `docs/N64_NATIVE_ARCHITECTURE_DESIGN_STUDY_2026-10-03.md` vs `docs/N64_NATIVE_ARCHITECTURE_STUDY_2026-10-03.md`. **dup-candidate.** Evidence: identical H1 title "Tensor64: training-to-inference architecture study for N64 + SummerCart64", identical research date 2026-10-03, near-identical openings; provenance lines differ ("user subsequently authorized committing" vs "saved outside both checkouts… check-in pending") — `head -8` of both, 2026-12-01. SCO-147 proposal line 179: "duplicate candidate, not an automatic deletion".
2. **Branch triage pair** — `docs/REPOSITORY_BRANCH_TRIAGE_20261116.md` (92 lines) vs `docs/REPOSITORY_BRANCH_TRIAGE_20261116_b-pmct.md` (18 lines). **dup-candidate.** Evidence: `diff -q` rc=1 (differ), `wc -l` 92/18 — the `_b-pmct` file reads as a shorter branch-scoped variant of the same 2026-11-16 triage.
3. **USER_REQUIREMENTS** — root `USER_REQUIREMENTS.md` vs `docs/USER_REQUIREMENTS.md`. **dup-candidate.** Evidence: `diff -q` rc=1 (differ); `SPEC.md` and `CURRENT_PROGRAM_STATUS.md` both link the **root** copy, so the `docs/` copy is the unlinked/stale one.
4. **eval_outputs path collision** — `eval_outputs/open-checkpoints/` vs `eval_outputs/open_checkpoints/`. **dup-candidate.** Evidence: SCO-147 proposal line 182: hyphen/underscore collision, separate ignored trees, "do not merge until path references, manifests and hashes establish whether they are duplicates".
5. **Falcon handoff series** — `HANDOFF_FALCON_H1_2026-10-02.md` vs `HANDOFF_FALCON_H1_2026-10-03.md`. **superseded-by-successor (both historical).** Same series, consecutive dates; the 10-03 snapshot supersedes the 10-02 state (both retained as dated handoffs).
6. **Handoff/audit prompts** — `HANDOFF_AUDIT_PROMPT_2026-10-03.md` vs `HANDOFF_AUDIT_PROMPT_2026-10-10.md` (two versions of the same prompt type; keep both as dated), plus historical one-offs `AUDIT_AND_HANDOFF_2026-10-03.md`, `ARCHITECTURAL_REVIEW_HANDOFF_2026-10-03.md`, `HANDOFF_FALCON_RSP_SCAN_2026-10-03.md`, `HANDOFF_RDRAM_RI_TUNING_2026-10-04.md`, `HANDOFF_ML_CODESIGN_AND_ARCHITECTURE_2026-10-11.md`, `NEXT_HANDOFF_STRATEGY_NOTES.md`, `SENIOR_AUDITOR_HANDOFF_PROMPT.md`, `QWEN_SC64_TIGHT_LOOP_CURSOR.md`, `QWEN_TENSOR64_ENGINEER_MISSION.md`, `PAUSEPOINT_2026-10-01.md`, `CLOUD_HANDOFF_2026-10-02.md` (README line 26: "archived transition notes"). All **historical**.
7. **Environment maps** — `ENVIRONMENT_MAP_2026-10-03.md` (cloud VM) self-declares "Historical cloud-environment snapshot" (line 3); `ENVIRONMENT_MAP_MAC_2026-10-03.md` is its Mac companion — **not** duplicates (different hosts), but both checkout paths (`/Volumes/NVM/AI Coding Projects/Tensor64`) are **stale post-consolidation** (workspace is now `~/NVM/workspaces/Tensor64/repo`); the MAC map's `data/falcon-h1-tiny-90m-g64.t64f` is absent in the consolidated checkout (verified `ls data/`).
8. **Explicitly named superseded drafts** — `research_notes/cloud_gpu_options_2026-10-24/superseded_draft/` (2 files) — directory name is the evidence.
9. **Archive dirs** — `research_notes/archive/` (122 dated cursor/handoff records) and `research_notes/archive-historical-2026-10-27/` (2 immutable owner-order records; SCO-147 line 181). **Historical by construction.**

## 5. docs/research_notes/ — topic groups (1061 top-level files + subfolders)

| Topic | Files/folders | Status |
|---|---|---|
| Architecture studies & sweeps | `2026-10-10_*.md` (15: bitnet, engram retrieval, looped transformers, MoE 64MB ×2, RDRAM budget, ternary probes, vocab compression, VR4300 cache, streaming-vs-resident Pareto, bitwidth scaling ×2); `2026-10-11_architecture_*.json` + `2026-10-12_architecture_sweep_*.json` (canary/pareto/pilot/live-audit sweeps) | historical (dated evidence) |
| Engram / expert cache | `2026-10-11_engram_presence_cache_replay.md`, `expert_cache_sd_feasibility.md`, `expert_routing_cache_frontier_final.json`; folders `t64_engram_research/` (5), `t64_engram_research_20261115/` (empty), `t64_engram_training_recipe/` (5 + 227 sources) | historical |
| Tokenizer / KV rights / contamination | `matched_kv_*` (7 audits), `kv_rights_and_validation_contamination_checkpoint.md`, `pandocs_*` (7), `tinystories_*` (4), `fineweb_full_eos_document_overlap_v1.json`, `q16_leakage_disjointness_receipt_v1.md`, `tokenizer_*.json` (2) | historical; keep UNCLEAN residuals with results |
| Retro corpus / OCR | `retro_*` (13: source inventory, magazine OCR checkpoints, scan quality, acquisition handoff), `slm_datasets_retro_corpus_plan.md` | historical |
| Ultra persona / SFT | `ultra_*` (17: owner decisions, SFT checkpoints, microanswer comparisons v1–v4, persona decode budget, tiered memory), `g2a_sampler_decision.md`, `tiny_published_quality.md` | historical |
| WRX80 training audits | `wrx80_four_run_hash_verified_snapshot.json`, `wrx80_training_closure_and_full_split_audit.md`, `wrx80_training_pair_comparability_audit.json`, `cross_host_training_throughput_and_kv_queue.md` | historical |
| Cursors / ledgers / coordination (undated top-level) | `ULTRA_DECISION_LEDGER.md`, `ASSUMPTIONS_REGISTER.md`, `COORDINATOR_INBOX.md`, `RESULT.md`, `project_mission_hierarchy_synthesis.md`, `neural_life_v19_v29_commit_log.md`, `2026-10-13_principal_architect_cursor.md` (stale, §3), `2026-10-19_codesign_lead_cursor.md`/`_log.md` | mixed; see §3 for the stale ones |
| RSP/IMEM/PI/Tick design & pre-registrations | `champion_*` (4), `rsp_imem_paging_design.md`/`_turn4.md`, `rsp_q6_multiposition_probe_contract_v1.md`, `tick_multi_position_preregister_v1.md`, `tick_cpsat_pipeline_tuning_partial.md`, `rdram_stock_timing_prediction_v1.md` | historical (pre-registrations kept) |
| ChatGPT task folders (Oct 24–27) | `chatgpt_d04/d05/d06_*`, `chatgpt_followups_20261025`, `chatgpt_night_20261024`, `chatgpt_tasks_2024b/25/26/27` (+`answers/`), `chatgpt_teacher_v2_v3_grades_20261025` | historical (external-thread work) |
| Paperclip SCO folders | `2026-10-29_sco141…sco220` (7), `2026-11-03_sco414` (+src_snapshot), `2026-11-11_path_to_2toks` (28) | historical (task evidence) |
| Training lane | `t64-training/` (11: LOG.md, seat-delay-incident.md, proof/t49-qat-q15, proof/t56-g2b-drypack), `t64-data/` (g2_go_port, stageb_topup) | historical; LOG.md stale wording noted §3 |
| d640 train speed | `d640-train-speed/` (17 + briefs 2 + sources 296) | historical |
| Kernel optimization | `kernel_opt_20261023/` (11 + bench arms) | historical |
| LFM3 top-k serving | `lfm3_topk_serving/` (6 + archive 9 + briefs 2 + sources 231) | historical |
| Manual solutions | `manual_sol_20261020/` (19 + answer_sol6 8 + sol11 17) | historical |
| Misc topic folders | `w6_round_20261020/` (10+4), `research_r2_20261019/` (25+17 grades), `cloud_gpu_options_2026-10-24/` (3 + superseded_draft 2), `glm_ds_prompts_20261021/` (8), `diffusion/` (2), `data/` (7 + tmp_findings_20261024 tree + l18 deploy-diff review 9), `2026-10-25_nemotron_overlap_pilot_v1_files/` (14+run dirs), `2026-10-25_public_set_containment_q16_mix_v1_files/` (8) | historical |

## 6. Other docs/ subtrees

| Tree | Contents | Status |
|---|---|---|
| `docs/research/` | `LOOPED_DEPTH_KV_ENGRAM_LITERATURE_2026-10-11.md`, `MODEL_COST_CALCULATOR.md`, `SC64_PHYSICAL_BENCHMARKING_RESEARCH_2026-10-04.md`, `miniature-{quantization-,}results-2026-09-30.json`; `model_configs/` = 12 pinned HuggingFace configs + `manifest.json` | historical reference (pinned revisions) |
| `docs/review/` | 17 reviewer-evidence dirs (`rdram-*`, `rsp-q6-*`, `ras-meta-*`, `sco-73-*`, `split-integrity-*`, `diffusion-bd16k-cost-screen`); most 0–2 files, several empty | historical evidence |
| `docs/transcripts/` | `2026-10-11-hil-codesign/` (3 files incl. raw/) | historical |
| `docs/web-bundles/` | 3 files | historical |
| `docs/iterations/` | empty directory | n/a |

## 7. Mission docs (outside docs/, part of the repo's documentation)

- `missions/lightning-teacher-match/` — `SPEC.md` + `PROGRESS.md` + slices (active mission contract; PROGRESS Routing section holds the 2026-10-29 hold-lift decision) — **current**.
- `missions/n64-runtime/` — `SPEC.md` + slices (active) — **current**.
- `missions/diffusion-text-lm/` — `SPEC.md` + slices — **parked** (INDEX.md: status conflict noted; PLANNING_ITERATIONS says parked).
- `missions/headrank-english-tokenizer-20261103/HANDOFF.md` — execution handoff for the 2026-11-03 head-rank/tokenizer decision space — **historical**.

## 8. Consistency with map-lane deliverables (reconciled 2026-12-01T06:13Z)

The map lane published `notes/team/map/deliver/repo-map.md` and `stale-docs.md` (first `402f183ca`; republished `48acb152f`/`ea135ed5e`, `f7493c01b`; current versions VERIFIED-AT 2026-12-01T05:52Z — repo-map re-verified at HEAD `41ccec45a`; stale-docs total revised to the owner-verified 1774 after correcting a failed earlier ignored-file scan). This index was checked against both:

- **Counts reconcile.** This index: 2609 working-tree files under `docs/` (`find docs -type f | wc -l`, at `e7edfc8c9`, includes untracked `docs/.DS_Store`). `repo-map.md` (current version): **2615 tracked** files (`git ls-files -- docs | wc -l`, re-verified through 05:52Z at `41ccec45a`) — an exact match with my independent verification of 2615 (2026-12-01T05:2xZ). (The first map version reported 2608 at `da39ace7f`; the delta is later lane publishes under `docs/research_notes/team/*`.) Different snapshot points/metrics (working-tree vs tracked) — no contradiction; the topic grouping above is unaffected.
- **Stale-location findings agree.** `stale-docs.md` (current: **1774** files matching the six obsolete patterns A–F — 663 tracked + 1 untracked + 9 `.git` + 1101 ignored; the revised ignored-file scan corrects an earlier failed `rg` run and reproduces the owner-verified literal `grep -rIl` count of 1774) corroborates this index's superseded/stale marks: `docs/REPOSITORY_WORKFLOW.md` (pattern A, line 9 — flagged in my §2/§5), `docs/research_notes/2026-10-13_principal_architect_cursor.md` (A — stale, my §3), `2026-10-19_codesign_lead_cursor.md` (A+E — historical, my §3), archive CURSOR-* files (A/E — historical by construction, my §4.9). `repo-map.md` separately notes root `README.md` still names the obsolete space-variant checkout path (line 15 — now noted in my §1).
- **This lane's own files.** `stale-docs.md` lists this lane's published copies (rows 1659–1660): `README-draft.md` (A=1: the Mac Pro data path `/Volumes/NVM/AI_Coding_Projects/Tensor64-work/` substring — an accurate data location per `data-pointers/README.md`, not the obsolete checkout) and `docs-index.md` (A=1: the literal path quoted in this §8). Both are intentional, explicitly marked citations — evidence/consistency notes, not stale instructions.
- **No conflicts found.** No map-lane statement contradicts this index; the current repo-map docs count (2615) matches my verified count exactly.

## How to use this index

Read order for a fresh session: `SPEC.md` → `AGENTS.md` → `docs/INDEX.md` → this file (topic jump) → mission SPEC/PROGRESS for the active lane. Do not route new work from any **superseded** item; before acting on any **dup-candidate**, compare full content, inbound references and hashes with the original owner (SCO-147 grants no cleanup authority).
