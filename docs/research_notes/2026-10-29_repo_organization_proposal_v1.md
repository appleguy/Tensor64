# Tensor64 repository organization proposal v1

**Inventory captured:** 2026-10-29 09:08 UTC  
**Canonical checkout:** `/Volumes/NVM/AI_Coding_Projects/Tensor64`  
**Baseline HEAD:** `d5c638daedf5e54481c93decfcdf82682f170355` (2026-10-29T02:05:53-07:00)  
**Disposition:** read-only inventory and proposal; no repository cleanup or path migration is performed here.

## Executive summary

The checkout has coherent domain roots (`missions/`, `docs/`, `experiments/`, `benchmarks/`, `codesign/`, `scripts/`, and `tools/`) but navigation is weakened by competing “current” documents, long-lived cursors named for old dates, experiment outputs mixed with source, and about **18.16 GiB** of logical working-tree files, most of it ignored or generated. The first safe improvement is a single `docs/INDEX.md` plus per-mission/per-experiment pointers; broad moves should wait until owners map references and content hashes.

This proposal changes no source status and does not change any data, cache, capture, or instruction file. I only create and commit this proposal file.

## Snapshot and evidence limits

**HOST / ANALYTIC inventory:** the shared checkout reported **5,152 tracked paths**, **58 non-ignored untracked paths**, **46,011 ignored paths**, and **68 changed paths** in `git status` (**10 modified/other, 58 untracked**). The filesystem walk counted **51,314 files** and **18.16 GiB** of logical bytes, excluding `.git` and not following symlinks. The 68 changed paths include this proposal file; **67 are pre-existing/in-flight paths from other writers**. The shared checkout is concurrently active; figures are time-stamped.

Directory “last commit” means the newest Git commit touching any path under that directory; ignored/untracked content has no Git commit date. Sizes are logical file sizes, not allocated disk usage. Counts below are Git path counts. Symlinks to private storage are not traversed or sized. `Agent/` and `Runtime/` are empty placeholders at this snapshot.

## Top-level and second-level directory inventory

| Directory | Logical size | Files | Last commit (UTC date) | Tracked / untracked / ignored | Likely owner mission |
|---|---:|---:|---|---:|---|
| `.agents/` | 0.0 MiB | 12 | 2026-10-28 | 12 / 0 / 0 | Local agent/tooling configuration; no Tensor64 mission assigned |
| `.agents/skills/` | 0.0 MiB | 12 | 2026-10-28 | 12 / 0 / 0 | Local agent/tooling configuration; no Tensor64 mission assigned |
| `.claude/` | 0.1 MiB | 12 | — | 0 / 11 / 1 | Local agent/tooling configuration; no Tensor64 mission assigned |
| `.claude/plugins/` | 0.1 MiB | 11 | — | 0 / 11 / 0 | Local agent/tooling configuration; no Tensor64 mission assigned |
| `.codex/` | 0.1 MiB | 11 | — | 0 / 0 / 11 | Local agent/tooling configuration; no Tensor64 mission assigned |
| `.codex/plugins/` | 0.1 MiB | 11 | — | 0 / 0 / 11 | Local agent/tooling configuration; no Tensor64 mission assigned |
| `.github/` | 0.0 MiB | 2 | 2026-10-08 | 2 / 0 / 0 | Shared repository infrastructure; owner unconfirmed |
| `.github/workflows/` | 0.0 MiB | 2 | 2026-10-08 | 2 / 0 / 0 | Shared repository infrastructure; owner unconfirmed |
| `.openrig/` | 0.2 MiB | 24 | — | 0 / 1 / 23 | Local agent/tooling configuration; no Tensor64 mission assigned |
| `.openrig/compaction/` | 0.1 MiB | 23 | — | 0 / 0 / 23 | Local agent/tooling configuration; no Tensor64 mission assigned |
| `.pytest_cache/` | 0.4 MiB | 6 | — | 0 / 0 / 6 | Shared repository infrastructure; owner unconfirmed |
| `.pytest_cache/v/` | 0.4 MiB | 3 | — | 0 / 0 / 3 | Shared repository infrastructure; owner unconfirmed |
| `.venv/` | 555.6 MiB | 13,016 | — | 0 / 0 / 13,020 | Shared repository infrastructure; owner unconfirmed |
| `.venv/bin/` | 0.0 MiB | 43 | — | 0 / 0 / 47 | Shared repository infrastructure; owner unconfirmed |
| `.venv/include/` | 0.0 MiB | 0 | — | 0 / 0 / 0 | Shared repository infrastructure; owner unconfirmed |
| `.venv/lib/` | 555.5 MiB | 12,969 | — | 0 / 0 / 12,969 | Shared repository infrastructure; owner unconfirmed |
| `Agent/` | 0.0 MiB | 0 | — | 0 / 0 / 0 | Empty legacy/runtime placeholder; no owner inferred |
| `audits/` | 0.1 MiB | 4 | 2026-10-25 | 3 / 0 / 1 | Shared repository infrastructure; owner unconfirmed |
| `audits/fastpi_capacity/` | 0.1 MiB | 4 | 2026-10-25 | 3 / 0 / 1 | Audit-specific hardware/capacity owner |
| `benchmarks/` | 1791.4 MiB | 3,225 | 2026-10-29 | 1,597 / 1 / 1,628 | Shared repository infrastructure; owner unconfirmed |
| `benchmarks/n64/` | 1791.4 MiB | 3,224 | 2026-10-29 | 1,597 / 1 / 1,627 | Mission `n64-runtime` / hardware and runtime probes |
| `codesign/` | 12.6 MiB | 798 | 2026-10-29 | 386 / 0 / 413 | Shared repository infrastructure; owner unconfirmed |
| `codesign/.pytest_cache/` | 0.0 MiB | 6 | — | 0 / 0 / 6 | N64 codesign and hardware/model co-design lane |
| `codesign/__pycache__/` | 0.2 MiB | 8 | — | 0 / 0 / 8 | N64 codesign and hardware/model co-design lane |
| `codesign/a2_p2_quant_router_v1/` | 0.0 MiB | 2 | 2026-10-22 | 2 / 0 / 0 | N64 codesign and hardware/model co-design lane |
| `codesign/a2_p3_chunk_probe_v1/` | 0.0 MiB | 3 | 2026-10-22 | 3 / 0 / 0 | N64 codesign and hardware/model co-design lane |
| `codesign/architecture_family_cards_v1/` | 0.2 MiB | 10 | 2026-10-25 | 8 / 0 / 2 | N64 codesign and hardware/model co-design lane |
| `codesign/ares_rsp_profiler/` | 0.0 MiB | 8 | 2026-10-24 | 8 / 0 / 0 | N64 codesign and hardware/model co-design lane |
| `codesign/candidates/` | 0.6 MiB | 47 | 2026-10-15 | 47 / 0 / 0 | N64 codesign and hardware/model co-design lane |
| `codesign/configs/` | 0.0 MiB | 3 | 2026-10-06 | 3 / 0 / 0 | N64 codesign and hardware/model co-design lane |
| `codesign/couse_study_v1/` | 0.1 MiB | 22 | 2026-10-22 | 21 / 0 / 1 | N64 codesign and hardware/model co-design lane |
| `codesign/event_sim/` | 3.0 MiB | 206 | 2026-10-28 | 117 / 0 / 89 | N64 codesign and hardware/model co-design lane |
| `codesign/event_sim_freezes/` | 0.1 MiB | 10 | 2026-10-23 | 8 / 0 / 2 | N64 codesign and hardware/model co-design lane |
| `codesign/graphics_interleave_v1/` | 0.2 MiB | 19 | 2026-10-22 | 15 / 0 / 4 | N64 codesign and hardware/model co-design lane |
| `codesign/heldout/` | 0.0 MiB | 1 | 2026-10-06 | 1 / 0 / 0 | N64 codesign and hardware/model co-design lane |
| `codesign/include/` | 0.0 MiB | 1 | 2026-10-17 | 1 / 0 / 0 | N64 codesign and hardware/model co-design lane |
| `codesign/mamba2_ref/` | 0.0 MiB | 7 | 2026-10-24 | 7 / 0 / 0 | N64 codesign and hardware/model co-design lane |
| `codesign/pipeline/` | 0.1 MiB | 15 | 2026-10-29 | 9 / 1 / 5 | N64 codesign and hardware/model co-design lane |
| `codesign/schemas/` | 0.0 MiB | 4 | 2026-10-06 | 4 / 0 / 0 | N64 codesign and hardware/model co-design lane |
| `codesign/tensor64_codesign/` | 1.9 MiB | 108 | 2026-10-18 | 33 / 0 / 75 | N64 codesign and hardware/model co-design lane |
| `codesign/tests/` | 2.5 MiB | 176 | 2026-10-19 | 30 / 0 / 146 | N64 codesign and hardware/model co-design lane |
| `codesign/tools/` | 3.3 MiB | 137 | 2026-10-24 | 63 / 0 / 74 | N64 codesign and hardware/model co-design lane |
| `data/` | 1555.7 MiB | 23 | 2026-10-03 | 7 / 0 / 16 | Shared repository infrastructure; owner unconfirmed |
| `data/miniature/` | 1356.4 MiB | 12 | — | 0 / 0 / 12 | Training/model asset output; local/private corpus or weights |
| `dist/` | 681.8 MiB | 89 | — | 0 / 0 / 89 | Shared repository infrastructure; owner unconfirmed |
| `dist/cost-primitives-rev4/` | 17.7 MiB | 27 | — | 0 / 0 / 27 | Build product for named payload; generated output |
| `dist/falcon-hardware-verify/` | 51.0 MiB | 2 | — | 0 / 0 / 2 | Build product for named payload; generated output |
| `dist/pi-frontier-physical/` | 5.0 MiB | 3 | — | 0 / 0 / 3 | Build product for named payload; generated output |
| `dist/stage4-physical/` | 10.1 MiB | 3 | — | 0 / 0 / 3 | Build product for named payload; generated output |
| `dist/summercart64_payload/` | 546.9 MiB | 53 | — | 0 / 0 / 53 | Build product for named payload; generated output |
| `docs/` | 25.6 MiB | 1,578 | 2026-10-29 | 1,561 / 14 / 3 | Shared repository infrastructure; owner unconfirmed |
| `docs/infra/` | 0.0 MiB | 1 | 2026-10-22 | 1 / 0 / 0 | N64 runtime / physical infrastructure |
| `docs/iterations/` | 0.0 MiB | 0 | — | 0 / 0 / 0 | Shared project documentation |
| `docs/research/` | 0.2 MiB | 17 | 2026-10-11 | 17 / 0 / 0 | Shared project documentation |
| `docs/research_notes/` | 17.5 MiB | 1,474 | 2026-10-29 | 1,469 / 2 / 3 | Cross-mission research notes; author/mission in each note |
| `docs/review/` | 0.1 MiB | 17 | 2026-10-28 | 5 / 12 / 0 | Independent evidence review; task varies by review folder |
| `docs/transcripts/` | 6.6 MiB | 3 | 2026-10-11 | 3 / 0 / 0 | Historical transcript evidence; originating task owner |
| `eval_outputs/` | 12679.8 MiB | 26,585 | 2026-10-03 | 3 / 0 / 26,625 | Shared repository infrastructure; owner unconfirmed |
| `eval_outputs/datasets/` | 6711.2 MiB | 26 | — | 0 / 0 / 26 | Evaluation/codesign result owner varies by output bundle |
| `eval_outputs/huggingface-cache/` | 0.0 MiB | 2 | — | 0 / 0 / 2 | Evaluation/codesign result owner varies by output bundle |
| `eval_outputs/miniature/` | 152.7 MiB | 111 | — | 0 / 0 / 111 | Evaluation/codesign result owner varies by output bundle |
| `eval_outputs/n64-native-training/` | 2821.1 MiB | 84 | — | 0 / 0 / 84 | Evaluation/codesign result owner varies by output bundle |
| `eval_outputs/open-checkpoints/` | 1077.2 MiB | 10,008 | — | 0 / 0 / 10,012 | Evaluation/codesign result owner varies by output bundle |
| `eval_outputs/open_checkpoints/` | 1525.6 MiB | 16,281 | — | 0 / 0 / 16,320 | Evaluation/codesign result owner varies by output bundle |
| `eval_outputs/rev4-evidence/` | 3.0 MiB | 7 | — | 0 / 0 / 7 | Evaluation/codesign result owner varies by output bundle |
| `eval_outputs/t64_q1_run_20261010-212955/` | 386.7 MiB | 27 | — | 0 / 0 / 27 | Evaluation/codesign result owner varies by output bundle |
| `eval_outputs/timeloop-u09-bundle/` | 0.5 MiB | 17 | — | 0 / 0 / 17 | Evaluation/codesign result owner varies by output bundle |
| `experiments/` | 579.4 MiB | 4,949 | 2026-10-29 | 1,119 / 20 / 3,810 | Shared repository infrastructure; owner unconfirmed |
| `experiments/bit_width_v1/` | 0.0 MiB | 5 | 2026-10-25 | 3 / 0 / 2 | Experiment-specific owner; confirm README/RESULT |
| `experiments/cloud_probe/` | 0.7 MiB | 44 | 2026-10-24 | 26 / 0 / 18 | Experiment-specific owner; confirm README/RESULT |
| `experiments/dory_ref/` | 0.5 MiB | 35 | 2026-10-27 | 20 / 0 / 15 | Experiment-specific owner; confirm README/RESULT |
| `experiments/geometry_compute_bound_v1/` | 0.0 MiB | 5 | 2026-10-25 | 3 / 0 / 2 | Experiment-specific owner; confirm README/RESULT |
| `experiments/instruct_arms_v1/` | 0.0 MiB | 5 | 2026-10-25 | 3 / 0 / 2 | Experiment-specific owner; confirm README/RESULT |
| `experiments/looped_depth_v1/` | 0.0 MiB | 5 | 2026-10-25 | 3 / 0 / 2 | Experiment-specific owner; confirm README/RESULT |
| `experiments/mamba2_scan_precision_v1/` | 0.6 MiB | 11 | 2026-10-24 | 7 / 0 / 4 | Experiment-specific owner; confirm README/RESULT |
| `experiments/miniature/` | 0.4 MiB | 36 | 2026-10-06 | 24 / 0 / 12 | Experiment-specific owner; confirm README/RESULT |
| `experiments/n64_native/` | 1.2 MiB | 141 | 2026-10-06 | 37 / 0 / 104 | Mission `n64-runtime` / native runtime experiments |
| `experiments/neural_composer/` | 48.3 MiB | 605 | 2026-10-26 | 67 / 0 / 538 | Experiment-specific owner; confirm README/RESULT |
| `experiments/neural_dream_sculpture/` | 102.4 MiB | 568 | 2026-10-20 | 40 / 0 / 528 | Experiment-specific owner; confirm README/RESULT |
| `experiments/neural_life/` | 92.4 MiB | 533 | 2026-10-21 | 45 / 0 / 488 | Experiment-specific owner; confirm README/RESULT |
| `experiments/open_checkpoints/` | 0.3 MiB | 33 | 2026-10-15 | 19 / 0 / 14 | Experiment-specific owner; confirm README/RESULT |
| `experiments/student_quality_predictor_v1/` | 0.1 MiB | 8 | 2026-10-25 | 7 / 0 / 1 | Experiment-specific owner; confirm README/RESULT |
| `experiments/t64_quality/` | 328.2 MiB | 2,645 | 2026-10-29 | 686 / 0 / 1,959 | t64-training / model-quality exporter |
| `experiments/teacher_transfer_v1/` | 4.1 MiB | 269 | 2026-10-29 | 129 / 20 / 120 | Mission `lightning-teacher-match` / t64-training |
| `missions/` | 0.2 MiB | 89 | 2026-10-29 | 81 / 8 / 0 | Shared repository infrastructure; owner unconfirmed |
| `missions/diffusion-text-lm/` | 0.0 MiB | 31 | 2026-10-28 | 30 / 1 / 0 | Mission `diffusion-text-lm` |
| `missions/lightning-teacher-match/` | 0.1 MiB | 28 | 2026-10-28 | 24 / 4 / 0 | Mission `lightning-teacher-match` |
| `missions/n64-runtime/` | 0.1 MiB | 30 | 2026-10-29 | 27 / 3 / 0 | Mission `n64-runtime` |
| `n64-reference/` | 0.0 MiB | 11 | 2026-10-04 | 11 / 0 / 0 | Shared repository infrastructure; owner unconfirmed |
| `n64-reference/acquisition/` | 0.0 MiB | 1 | 2026-10-04 | 1 / 0 / 0 | Shared repository infrastructure; owner unconfirmed |
| `n64-reference/emulators/` | 0.0 MiB | 1 | 2026-10-04 | 1 / 0 / 0 | Shared repository infrastructure; owner unconfirmed |
| `n64-reference/flashcarts/` | 0.0 MiB | 2 | 2026-10-04 | 2 / 0 / 0 | Shared repository infrastructure; owner unconfirmed |
| `persona/` | 1.2 MiB | 145 | 2026-10-12 | 84 / 0 / 61 | Shared repository infrastructure; owner unconfirmed |
| `persona/ultra/` | 1.2 MiB | 143 | 2026-10-12 | 82 / 0 / 61 | Persona evaluation / model-quality lane |
| `results/` | 0.0 MiB | 2 | 2026-10-11 | 2 / 0 / 0 | Shared repository infrastructure; owner unconfirmed |
| `Runtime/` | 0.0 MiB | 0 | — | 0 / 0 / 0 | Empty legacy/runtime placeholder; no owner inferred |
| `Runtime/state/` | 0.0 MiB | 0 | — | 0 / 0 / 0 | Empty legacy/runtime placeholder; no owner inferred |
| `scripts/` | 5.4 MiB | 348 | 2026-10-28 | 141 / 0 / 207 | Shared repository infrastructure; owner unconfirmed |
| `scripts/__pycache__/` | 3.8 MiB | 180 | — | 0 / 0 / 180 | Shared engineering tooling; task by script/test |
| `scripts/assets/` | 0.2 MiB | 26 | 2026-10-08 | 6 / 0 / 20 | Shared engineering tooling; task by script/test |
| `scripts/ci/` | 0.1 MiB | 12 | 2026-10-08 | 6 / 0 / 6 | Shared engineering tooling; task by script/test |
| `scripts/research/` | 0.0 MiB | 2 | 2026-10-15 | 1 / 0 / 1 | Shared engineering tooling; task by script/test |
| `tests/` | 0.0 MiB | 8 | 2026-10-24 | 4 / 0 / 4 | Shared repository infrastructure; owner unconfirmed |
| `tests/__pycache__/` | 0.0 MiB | 4 | — | 0 / 0 / 4 | Shared engineering tooling; task by script/test |
| `toolchain-cache/` | 115.8 MiB | 5 | 2026-10-02 | 5 / 0 / 0 | Shared repository infrastructure; owner unconfirmed |
| `tools/` | 0.0 MiB | 11 | 2026-10-27 | 8 / 0 / 3 | Shared repository infrastructure; owner unconfirmed |
| `tools/__pycache__/` | 0.0 MiB | 3 | — | 0 / 0 / 3 | Shared engineering tooling; task by script/test |
| `tools/cache_sentinel/` | 0.0 MiB | 5 | 2026-10-27 | 5 / 0 / 0 | Shared engineering tooling; task by script/test |
| `training_material/` | 2.9 MiB | 189 | 2026-10-18 | 100 / 0 / 89 | Shared repository infrastructure; owner unconfirmed |
| `training_material/__pycache__/` | 0.7 MiB | 64 | — | 0 / 0 / 64 | Training-data provenance / t64-training |
| `training_material/instruct/` | 1.4 MiB | 54 | 2026-10-18 | 29 / 0 / 25 | Training-data provenance / t64-training |
| `training_material/source_manifests/` | 0.0 MiB | 4 | 2026-10-11 | 4 / 0 / 0 | Training-data provenance / t64-training |
| `training_material/sources/` | 0.0 MiB | 1 | 2026-10-11 | 1 / 0 / 0 | Training-data provenance / t64-training |
| `unvetted/` | 1.1 MiB | 20 | 2026-10-06 | 20 / 0 / 0 | Shared repository infrastructure; owner unconfirmed |
| `unvetted/glm53-flash-tensor64-audit-2026-10-06/` | 1.1 MiB | 20 | 2026-10-06 | 20 / 0 / 0 | Unvetted audit corpus; quarantine/data-review owner |

### Ownership map and artifact triage

Ownership labels are inferred from directory purpose and mission names, not asserted authorship. Mission paths have the clearest owner. Top-level shared folders (`docs/`, `scripts/`, `tools/`, `benchmarks/`, and `codesign/`) have lane-level ownership; files below them should identify a task/run and mission in a README or result manifest. `eval_outputs/`, `dist/`, and `data/` contain mixed products, so artifact-specific manifests should decide ownership.

Largest/generated areas at this snapshot:

| Path | Observed footprint | Git state | Recommendation |
|---|---:|---|---|
| `eval_outputs/` | 12,679.8 MiB | 3 tracked, 26,625 ignored | Keep compact summaries/manifests in Git; full datasets, checkpoints, traces and sweeps in `/Volumes/NVM/Tensor64-Private` after hash/reference review. Reconcile `open-checkpoints/` vs `open_checkpoints/` by manifest/references first. |
| `benchmarks/n64/` | 1,791.4 MiB | 1,597 tracked, 0 untracked, 1,627 ignored | Keep source/tests/build recipes/sanitized summaries; raw physical captures and ROM outputs private. Preserve SC64 lock and ROM-readback evidence procedures. |
| `data/` | 1,555.7 MiB; `data/miniature/` 1,356.4 MiB | 7 tracked, 16 ignored | Keep scripts and source/rights manifests in Git; raw/materialized corpora and model packs private. “Miniature” is not a clean-data claim. |
| `dist/` | 681.8 MiB; `summercart64_payload/` 546.9 MiB | 89 ignored | Keep recipe, manifest, hashes and concise result pointer in Git; payloads private. Preserve existing outputs. |
| `.venv/` | 555.6 MiB | ignored | Recreate from pinned dependencies; keep out of Git. |
| `experiments/` | 579.3 MiB; `t64_quality/` 328.2 MiB | 1,107 tracked, 27 untracked, 3,806 ignored | Keep code/config/tests and small result pointers. Owner-review before relocating checkpoints, caches, intermediate exports or full logs. |
| `codesign/results/` | 182.2 MiB | 1 ignored/private-linked paths | Raw/sim bundles belong in private evidence storage; preserve summaries and hashes in Git. Verify symlink/private boundaries. |
| `toolchain-cache/` | 115.8 MiB at first capture | 5 tracked paths at first capture | Keep restore script and pinned source/hash manifest. Retain archives in Git only with provenance, redistribution and reproducibility justification; otherwise copy-verify before a separately authorized transition. |
| `.pytest_cache/`, `__pycache__/`, `scripts/__pycache__/`, `training_material/__pycache__/` | Regenerable caches | ignored | Keep out of Git. Do not clean/remove in this task. |
| `unvetted/` | 1.1 MiB | 20 tracked paths | Keep quarantined and marked. Do not use for training/scoring absent the applicable qualification. |
| `.claude/`, `.mcp.json`, `.openrig/`, `CLAUDE.md` | Local/agent tooling | mix of untracked and ignored | Pending owner confirmation, keep out of Tensor64 product commits. Current user direction says not to adopt OpenRig identity, queue, startup or permission instructions. |

No private-root contents were read. Mixed output directories are not a claim that every item is redundant or safe to migrate. Size is a storage/navigation signal, not authority to delete.
## Documentation hygiene and SCO-135 overlap

The following are review pointers only. The owner assigned the text fixes to **SCO-135**; this proposal does not edit them.

| File and lines | Finding | Treatment |
|---|---|---|
| `docs/CURRENT_PROGRAM_STATUS.md:3-6,20-38,100-114` | Dated 2026-10-10 and explicitly marked `HISTORICAL` at line 4. Lines 5-6 still describe an active execution queue and routing; the detailed priority list below is dated. | Keep as background/history; make the index and inbound links point to root `SPEC.md` and mission `SPEC.md`/`PROGRESS.md` for current state. |
| `docs/ACTIVE_CODESIGN_EXECUTION_PLAN.md:3-5` and `docs/CODESIGN_EXECUTION_CURSOR.md:3-8` | The 2026-10-06 plan calls itself the canonical current queue; the 2026-10-08 cursor says it remains the detailed source of truth. These are superseded by current Paperclip mission ownership and root `SPEC.md`. | Mark superseded and point to the live mission/issues; retain historical dependency evidence. Do not route new work from these documents. |
| `docs/research_notes/2026-10-13_principal_architect_cursor.md:1-2,5-7,22,27,29,60` | File is titled internally “t64-training cursor”; `Updated: {{dt}}` is unresolved. It still says the goal is paused, retains a data/training/GPU `NO-GO`, and says the leakage hold remains open. The 10-13 filename presents it as a current cursor though it is a later seat/work-state note. | This is the “mis-named 10-13 cursor” candidate. SCO-135 should reconcile current-state assertions. Later organization should give the current training seat one mission-owned cursor and keep dated snapshots separately. |
| `docs/research_notes/2026-10-19_codesign_lead_cursor.md:29,33` | A current-looking cursor says the “leakage hold stays OPEN” / “hold OPEN.” | SCO-135 overlap: reconcile with current owner direction; preserve dated history if these are old snapshots rather than instructions. |
| `docs/research_notes/t64-training/LOG.md:71,86-87,98,100,105,113,120,122` | Dated entries still say “goal remains paused,” “leakage HOLD remains,” or “hold stays open.” Several entries have unresolved `{{dt}}` placeholders. | These are chronological evidence, not current policy. Preserve entries; if SCO-135 adds supersession markers, point them to the 2026-10-29 owner direction and retain UNCLEAN/residual wording where results rely on it. |
| `docs/research_notes/2026-10-17_gap_A_distillation_schedules_v2.md:3,154` | Historical research plan says teacher-data creation is subject to an owner hold and that a test does not authorize training. | Leave as dated historical assumptions; ensure an index/status banner prevents these sentences being read as current instruction. |
| `docs/research_notes/2026-10-19_codesign_lead_log.md:606` | Dated log entry says “Pause stands.” | Preserve as event history; do not rewrite the event. |
| `missions/lightning-teacher-match/slices/04-eval-integrity/PROGRESS.md:12` and `.../SPEC.md:22` | The current shared-tree edits now say residual leakage risk was owner-accepted and the operational hold for existing Lightning work lifted, while preserving UNCLEAN and lockbox exclusions. | Positive SCO-135 overlap already present in the dirty tree. It is uncommitted work by another writer; do not restage or duplicate it. |
| `missions/n64-runtime/slices/02-hardware-loop/PROGRESS.md:29` | “Stock run stays on hold” is run-scoped physical status, not a blanket training/scoring/work hold. | Retain only if that exact run remains stopped; label the scope and owner so the phrase is not generalized. No physical operation or text edit here. |

### Duplicated or superseded note candidates

- `docs/N64_NATIVE_ARCHITECTURE_DESIGN_STUDY_2026-10-03.md` and `docs/N64_NATIVE_ARCHITECTURE_STUDY_2026-10-03.md` have the same title and substantially overlapping opening, but make different provenance/commit statements. Treat as a duplicate candidate, not an automatic deletion: compare full hashes, citations, unique sections and inbound links with their original owner.
- `docs/CURRENT_PROGRAM_STATUS.md`, `docs/ACTIVE_CODESIGN_EXECUTION_PLAN.md`, `docs/CODESIGN_EXECUTION_CURSOR.md`, and `docs/research_notes/2026-10-13_principal_architect_cursor.md` overlap in “current” status/queue roles. The first is explicitly historical; the others need clear current/superseded labels and cross-links before `docs/INDEX.md` is published.
- `docs/research_notes/archive/` is the large dated cursor/handoff archive. `docs/research_notes/archive-historical-2026-10-27/` is a narrower owner-order record with two files: `2026-10-25_codesign_owner_asks_exact_v1.md` and `2026-10-27_old_owner_asks_disposition.md`. Keep the latter boundary narrow and read-only: preserve exact asks and their disposition; do not mix current cursors, captures, generated results, or private data into it.
- The two evaluation directories `eval_outputs/open-checkpoints/` and `eval_outputs/open_checkpoints/` differ only by hyphen/underscore and contain separate ignored trees. Do not merge until path references, manifests and hashes establish whether they are duplicates.

## Dirty-tree attribution and commit groups

During the scan, other writers advanced `main` with commits `74b0fd3a2c7eff8850b2e24a41878819e7dc3e60` (Q6 activation fix), `f8c634b8db5d08b35e58210b6ba3d079d88341f4` (Tick pipeline), `04593d3e` (SCO-140 matched distillation recipes), and `d5c638daedf5e54481c93decfcdf82682f170355` (stopwatch probe predictions). These are not SCO-147 commits. At this snapshot **68 changed paths** are visible (**10 modified, 58 untracked**), including this proposal; **67 paths are in-flight work by other writers**. Git status does not identify authors/run IDs for untracked files; mission/task attributions below are path-based likelihoods, not proof. “Safe for owner” means after owner review and applicable task-local verification. **Only this proposal is in scope for my commit.**

| Suggested owner commit group | Exact changed paths | Likely task / mission and owner-commit assessment |
|---|---|---|
| Agent/runtime config (14) | `.claude/plugins/shared:openrig-core/.claude-plugin/plugin.json`<br>`.claude/plugins/shared:openrig-core/.codex-plugin/plugin.json`<br>`.claude/plugins/shared:openrig-core/LICENSE`<br>`.claude/plugins/shared:openrig-core/README.md`<br>`.claude/plugins/shared:openrig-core/hooks/claude.json`<br>`.claude/plugins/shared:openrig-core/hooks/codex.json`<br>`.claude/plugins/shared:openrig-core/hooks/scripts/activity-relay.cjs`<br>`.claude/plugins/shared:openrig-core/hooks/scripts/codex-hook-trust.cjs`<br>`.claude/plugins/shared:openrig-core/hooks/scripts/compaction-restore-bridge.cjs`<br>`.claude/plugins/shared:openrig-core/hooks/scripts/refocus-health.cjs`<br>`.claude/plugins/shared:openrig-core/hooks/scripts/refocus.cjs`<br>`.mcp.json`<br>`.openrig/context-collector.cjs`<br>`CLAUDE.md` | Likely tooling/bootstrap sync, no Tensor64 mission or task established. **Not safe to commit** without explicit product ownership and config/secret review. |
| Instruction file (1) | `AGENTS.md` (modified; observed diff appends 292 lines of OpenRig-managed blocks) | SCO-135 explicitly notes another actor modified this path. Current user direction excludes adopting OpenRig identity/queue/startup/permission instructions. **Do not commit from SCO-147**; instruction-file owner/SCO-135 should reconcile. |
| Q6 probe control edit (1) | `benchmarks/n64/rsp_multipos_i4_probe/run_console.py` (modified) | Likely SCO-131 / `n64-runtime`. Diagnosis/test files are already in concurrent commit `74b0fd3`. Owner may review and commit this remaining edit; no console run is implied. |
| RDRAM rowpair case generator (1) | `benchmarks/n64/rdram_rowpair_probe/gen_cases.py` | Likely SCO-80 / `n64-runtime`, based on probe path. Owner may commit with its probe configuration/result manifest after review; this task did not run the physical console. |
| Tick pipeline stopwatch scorer (1) | `codesign/pipeline/score_stopwatch.py` | Likely SCO-146 / N64 codesign by path. Owner may commit with its predictions/validation group after scoped tests; this task did not perform physical measurement. |
| Training log/incident (2) | `docs/research_notes/t64-training/LOG.md` (modified)<br>`docs/research_notes/t64-training/seat-delay-incident.md` | t64-training / Lightning mission; likely SCO-124/SCO-140 or parent coordination; exact run unknown. **Conditional**: coordinate stale historical hold wording with SCO-135 before committing current-status language. |
| Independent review outputs (12) | `docs/review/rdram-prereg-guard-29591ff/01-review-t64-reviewer.md`<br>`docs/review/rdram-prereg-guard-43b37f56/01-review-t64-reviewer.md`<br>`docs/review/rdram-prereg-guard-55adfd73/01-review-t64-reviewer.md`<br>`docs/review/rdram-prereg-guard-9592b18d/01-review-t64-reviewer.md`<br>`docs/review/rdram-prereg-guard-b9643a76/01-review-t64-reviewer.md`<br>`docs/review/rdram-stock-probe-a1a13346/01-review-t64-reviewer.md`<br>`docs/review/rdram-stock-probe-v2/01-review-t64-reviewer.md`<br>`docs/review/rdram-werror-91a397bf/01-review-t64-reviewer.md`<br>`docs/review/rsp-q6-32x512-faf6d159/01-review-t64-reviewer.md`<br>`docs/review/rsp-q6-capture-freshness-a537520d/01-review-t64-reviewer.md`<br>`docs/review/rsp-q6-mailbox-freshness-c0d3db99/01-review-t64-reviewer.md`<br>`docs/review/rsp-q6-mailbox-tick-7536807e/01-review-t64-reviewer.md` | t64-reviewer evidence; names suggest SCO-132/RDRAM and SCO-131/Q6 families but not exact runs. Reviewer/receiving-task owner decides which sanitized findings belong in Git; no bulk add by another writer. |
| `t64_quality` code pair (2) | `experiments/t64_quality/export_tile_bits_v1.py` (modified)<br>`experiments/t64_quality/test_export_fixed_scales_v1.py` (modified) | t64-training / model-quality. Owner should commit code and focused test together after scoped verification; other KD trainer/shard paths were committed by their owner during this inventory. |
| Lightning CE-control prep (8) | `experiments/teacher_transfer_v1/lightning16k_ce_control_owner_selection_v1.md` (modified)<br>`experiments/teacher_transfer_v1/lightning16k_ce_control_seed1996_run_manifest_v1.json`<br>`experiments/teacher_transfer_v1/lightning16k_ce_control_seed1996_run_manifest_v1.json.sha256`<br>`experiments/teacher_transfer_v1/lightning16k_ce_control_seed1996_trainer_config_v1.json`<br>`experiments/teacher_transfer_v1/build_lightning16k_ce_replay_v1.py`<br>`experiments/teacher_transfer_v1/build_lightning16k_role_receipts_v1.py`<br>`experiments/teacher_transfer_v1/qat_packed_route_fixture_v1.py`<br>`experiments/teacher_transfer_v1/reencode_q16_lightning16k_globalmass_v1.py` | Likely SCO-124 seed-1996 CE control and SCO-140 prep, t64-training / `lightning-teacher-match`. Owner may commit as prep+manifest after hash/manifest and scoped test verification; preserve UNCLEAN residuals and lockbox exclusion. |
| Lightning build/smoke/scoring (9) | `experiments/teacher_transfer_v1/lightning30b_package/build-wrx.ps1` (modified)<br>`experiments/teacher_transfer_v1/lightning30b_package/aggregate_stagea_score.py`<br>`experiments/teacher_transfer_v1/lightning30b_package/build-lightning16k-input-swap-smoke.ps1`<br>`experiments/teacher_transfer_v1/lightning30b_package/build-lightning16k-state-smoke.ps1`<br>`experiments/teacher_transfer_v1/lightning30b_package/prepare_stagea_score_requests.py`<br>`experiments/teacher_transfer_v1/lightning30b_package/run_stagea_score.ps1`<br>`experiments/teacher_transfer_v1/lightning30b_package/src/lightning16k_input_swap_smoke.cpp`<br>`experiments/teacher_transfer_v1/lightning30b_package/src/lightning16k_state_smoke.cpp`<br>`experiments/teacher_transfer_v1/lightning30b_package/src/stagea_score.cpp` | Likely SCO-139/SCO-140, t64-training. Owner may commit feature group after source/build/test review; score outputs must be HOST/UNCLEAN-scoped and exclude lockbox. |
| LFM distillation host prep/test (5) | `experiments/teacher_transfer_v1/lfm25_distillation_cache_v1.py`<br>`experiments/teacher_transfer_v1/lfm25_distillation_download_v1.py`<br>`experiments/teacher_transfer_v1/lfm25_distillation_host_v1.py`<br>`experiments/teacher_transfer_v1/lfm25_distillation_prepare_v1.py`<br>`experiments/teacher_transfer_v1/tests/test_lfm25_distillation_v1.py` | Likely SCO-139 / t64-training; exact task/run not proven. Owner may commit after source and rights/provenance review; this task did no scoring/training. |
| Lightning mission status/spec (3) | `missions/lightning-teacher-match/slices/03-student-iterations/PROGRESS.md` (modified)<br>`missions/lightning-teacher-match/slices/04-eval-integrity/PROGRESS.md` (modified)<br>`missions/lightning-teacher-match/slices/04-eval-integrity/SPEC.md` (modified) | Mission owner / likely SCO-140. Slice 04 overlaps SCO-135 and now reports owner-accepted residual risk. Keep as a separate doc-only owner commit after SCO-135 coordination. |
| Diffusion proof (1) | `missions/diffusion-text-lm/slices/02-cost-model/proof/bd16k-probe-contract.md` | Likely SCO-143 / `diffusion-text-lm`; mission owner may commit after proof review. |
| Opaque mission markers (7) | `missions/lightning-teacher-match/slices/.nn-01`<br>`missions/lightning-teacher-match/slices/.nn-02`<br>`missions/lightning-teacher-match/slices/.nn-03`<br>`missions/lightning-teacher-match/slices/.nn-04`<br>`missions/n64-runtime/slices/.nn-01`<br>`missions/n64-runtime/slices/.nn-02`<br>`missions/n64-runtime/slices/.nn-03` | Meaning is not evident from path. **Not safe to commit** until mission owners identify whether these are scheduling markers or source artifacts. |
| SCO-147 proposal (1) | `docs/research_notes/2026-10-29_repo_organization_proposal_v1.md` | This task. **Only path I will commit**, after report/upload verification. |

These groups total the 68 status paths at the snapshot above. I did not stage, test, or run any listed shared path.

## Proposed target layout and conventions

Keep the existing domain roots; reduce ambiguity with consistent internal structure and one index rather than a large repo-wide move:

```text
missions/<mission>/
  SPEC.md
  PROGRESS.md
  slices/NN-<short-name>/{SPEC.md,PROGRESS.md,proof/}
docs/
  INDEX.md                       # only repository navigation index
  research_notes/YYYY-MM-DD_<topic>_vN.md
  research_notes/archive/         # dated snapshots and handoffs
  research_notes/archive-historical-YYYY-MM-DD/  # immutable decision-record collections
experiments/<experiment>/
  README.md                       # question, owner/task, version, evidence class, run command
  RESULT.md                       # small pointer + result summary + hash/location for full artifacts
  src/ test/ configs/             # only when needed; keep compact
benchmarks/<platform>/<probe>/
  README.md, source, tests, build recipe, sanitized result pointer
codesign/<study>/
  README.md, model/config assumptions, source, small result pointer
scripts/ tools/ tests/            # shared automation; name task-specific helpers by domain
```

**Research naming:** use `YYYY-MM-DD_<topic>_vN.md` for frozen notes. A live mission cursor should have a stable mission-owned name (for example `missions/lightning-teacher-match/CURSOR.md` or `docs/research_notes/t64-training/CURRENT.md`) with a visible `Updated:` date; save dated snapshots under `archive/`. Avoid a live cursor whose date-prefix falsely implies it was last updated on that date.

**Mission slices:** keep slice IDs stable and descriptive (`01-...`, `02-...`); one current `SPEC.md` and `PROGRESS.md` per mission/slice; store proofs under that slice's `proof/`; each proof states task/run, owner, evidence class, source hashes, residuals and next decision.

**Experiment contract:** every experiment directory gets a short `README.md` and a `RESULT.md` pointer. The pointer says `HOST`, `EMU`, `SIM`, `PHYS` or `ANALYTIC`, what the result demonstrates and does not demonstrate, config/command and code commit, output/private path plus SHA-256, UNCLEAN status and residual list where applicable, and the next owner decision. Keep detailed receipts/metrics with the artifact owner; do not make multiple “final result” files compete without explicit supersession.

**Index contract:** create exactly one `docs/INDEX.md` as the repository navigation index. It points to root `SPEC.md`, `README.md`, repository workflow, each `missions/*/SPEC.md` and current progress, stable code entrypoints and selected historical archives. Give entries `current`, `historical`, or `superseded` status and an owner. Do not make the old current-status doc or another generated top-level inventory a second authoritative index.

## Retention policy proposal

- **Git:** source, tests, small synthetic/reproducible fixtures, schemas, compact configurations, public/sanitized summaries, provenance manifests, SHA-256 checksums, and stable pointers. Include larger binary assets only by explicit owner exception with provenance, redistribution status, rebuild rationale and a size note. No raw secrets, local credentials, raw restricted corpora, lockbox/held-out contents, raw physical captures, model checkpoints or teacher-logit caches.
- **`/Volumes/NVM/Tensor64-Private`:** raw PHYS captures, ROM readback/build payloads, host/emulator traces that are large or restricted, model/tokenizer weights, teacher score/logit caches, materialized datasets, checkpoints, full evaluation outputs, large simulator sweeps and intermediate artifacts. Store per-run manifests (task/run, evidence label, owner, UTC time, exact software/config hashes, residual list, input/output hashes) next to immutable raw data. `UNCLEAN` plus the residual list follows any result relying on unresolved leakage; no clean-data claim.
- **Tool and model caches:** keep only bootstrap code, pinned versions, manifests/hashes and small sentinel fixtures in Git. Put heavyweight caches in the private root or a documented shared cache with owner, source, reproducibility and expiry. Regenerable local environments (`.venv`, `__pycache__`, pytest caches) remain ignored and need not be copied to the private archive.
- **Retention:** raw physical captures and decision-driving source evidence are immutable and retained as project records. Derived caches remain until all dependent runs/reports are accepted plus 90 days, after which an owner-reviewed retention issue can decide whether to retain or delete them. No automatic cleanup. Do not remove an existing artifact until a verified copy, hash comparison, updated pointer and explicit owner review are complete.

## Safe migration order with rollback and effort estimates

This is a future sequence, not authorization to run it now. The existing shared tree has multiple writers; each path should be handled by its mission owner in a separate commit.

| Step | Work | Estimate | Rollback |
|---|---|---:|---|
| 1. Name owners and freeze an inventory | Re-snapshot tracked/untracked/ignored, map active owners/tasks and distinguish generated/private paths; do not touch active files. | 2–4 hours | Keep dated inventory; no filesystem change to roll back. |
| 2. Establish current documentation pointers | After SCO-135 text work, add `docs/INDEX.md`, mark current vs historical/superseded, add next-step pointers to existing documents. | 4–8 hours | One docs-only commit; revert that commit or restore the prior index/pointers. |
| 3. Standardize active mission/experiment front doors | Owners add missing `README.md`/`RESULT.md` pointers and hashes to active mission slices and experiment dirs; start with Lightning, N64 runtime, and current codesign. | 1–2 days across owners | Each directory change is a small owner commit; revert pointer only while keeping artifacts at original paths. |
| 4. Stage artifact migration manifests | For each output class, record source paths, task/run, size, evidence class, owner, SHA-256 and consumers. Prioritize ignored `eval_outputs`, payloads, private captures and heavyweight caches. | 0.5–1 day per artifact class | Keep originals untouched; discard only the new manifest/copy if validation fails. |
| 5. Copy and verify private artifacts | Copy to `/Volumes/NVM/Tensor64-Private` using stable mission/run subpaths; verify size and SHA-256 against source; confirm access from the intended hosts. | 1–3 days depending on data volume and link speed | Preserve both copies until downstream consumers read the new copy and the owner signs off; restore the previous path/pointer if hashes or reads fail. |
| 6. Redirect references, retain compatibility | Update code/config/docs to the verified private path; retain a compatibility pointer or symlink only where the owner approves. Search all tracked refs and execute owner-scoped checks. | 1–2 days distributed | Revert the path-reference commit and use the preserved original copy; never rewrite historical receipts. |
| 7. Separate future cleanup decision | After a full reference scan and acceptance, create a distinct owner-approved cleanup issue for redundant generated copies. | 2–4 hours for review; cleanup separately estimated | No deletion in this proposal; rollback depends on retained immutable source copy and manifest. |

## Commands, tests, and limitations

**Read-only inspection used:**

- `git rev-parse --show-toplevel`
- `git log -1 --format='%H%n%cI%n%s'`
- `git status --short --untracked-files=all`
- `git ls-files`, `git ls-files --others --exclude-standard`, and `git ls-files --others --ignored --exclude-standard` (counts)
- Per-directory `git log -1 --format=%cI -- <path>` and a Python `os.scandir` walk (logical sizes; symlinks not followed)
- `rg -n` and `nl -ba` for doc status/hold lines; `find` for archive boundaries
- Paperclip GETs for SCO-135/SCO-147 descriptions and issue activity (read-only ownership/context check)

**Tests:** not run. This is inventory/proposal work only; no implementation or test target was requested. No GPU training/scoring, dataset scan, lockbox use, console access, firmware/voltage/power-cycle change or spend was performed.

**What this does not show:** no content audit of private captures, checkpoints, teacher caches, materialized corpora or the private root; no legal/redistribution determination; no proof that ignored artifacts are duplicates or safe to remove; no exact Git author/run ID for untracked files; no clean-data claim; no hardware, emulator, model-quality, scoring, or performance result. Directory ownership and task attribution are likely based on path names and current Paperclip tasks, not confirmed by authors. Files may change after this timestamp because the checkout is shared.

**Next step:** SCO-135 owner should resolve the listed current-instruction overlaps and preserve dated log evidence; then repository maintainers review this proposal and assign one writer per directory before separately authorizing the `docs/INDEX.md` and artifact-pointer steps. No move, deletion, rename, clean, reset, stash, or migration is authorized by this proposal.

**Commit receipt:** this file is intended as a single-path commit. The exact commit object ID and SHA-256 for this file are reported in the SCO-147 completion comment; they are kept outside the document to avoid a self-referential commit/hash field.
