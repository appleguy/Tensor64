# Repository artifact inventory v1 (2026-10-24)

**Scope:** detached worktree `Tensor64-chatgpt-night08-repo-hygiene-20261024`; Lane X. No files were deleted, moved or uploaded. Canonical checkout, Private trees and frozen prediction bytes were untouched.

**Evidence boundary:** SIM-TICK, SIM-SUM, SIM-CPSAT, EMU and MEAS-PHYS are distinct classes. Paths containing predictions, recordings or scores are **not** reproducible build products. Never retire them based on file age or a text-reference count. Tick glossary and validation limits: `docs/research_notes/2026-10-24_tick_stack_report_v1.md:5-55`. The physical evidence rule is `AGENTS.md:75-80`.

## Top-level directory inventory

Last touch is `git log -1 --format=%H|%cs -- <directory>`, shown as local commit date and short commit ID. "Tests" means tests located **in** the directory (not comprehensive external coverage); "run" indicates execution *in this hygiene pass*. Tests skipped here are not claims of failure. Every last-touch cell supplies a commit identifier, and purpose is inferred from the directory contents at that commit.

| Directory | Purpose / evidence | Last touched (commit) | Tests present / run | Recommendation |
| --- | --- | --- | --- | --- |
| `benchmarks/n64` | N64 ROM sources, benchmark build/test/capture helpers | 2026-10-24 (`95a8d5324a`) | yes (8 shown); not run | KEEP; build outputs only are disposable |
| `codesign/a2_p2_quant_router_v1` | A2 quant/router frozen simulation record (SIM-SUM) | 2026-10-22 (`ae1f3f7a16`) | none in directory; not run | KEEP; preserve evidence |
| `codesign/a2_p3_chunk_probe_v1` | A2 router chunk frozen predictions and score | 2026-10-22 (`2d58dccc8b`) | none in directory; not run | KEEP; preserve evidence |
| `codesign/ares_rsp_profiler` | RSP emulator profiler, frozen comparisons (EMU) | 2026-10-22 (`d570e6c695`) | none in directory; not run | KEEP; do not conflate with MEAS-PHYS |
| `codesign/candidates` | Candidate geometry and resource manifests | 2026-10-15 (`47c3d563c4`) | none in directory; not run | KEEP |
| `codesign/configs` | Hardware/evidence configuration inputs | 2026-10-06 (`cb410bf2a6`) | none in directory; not run | KEEP |
| `codesign/couse_study_v1` | Historical co-use simulation study and frozen probe records | 2026-10-22 (`7f8bd4dc1c`) | none in directory; not run | ARCHIVE candidate, only after provenance review; no move |
| `codesign/event_sim` | Tick event simulator, tests, capacity and policy models (SIM-TICK) | 2026-10-24 (`3b4aaed41f`) | yes (8+); 4 imports BLOCKED (SimPy missing) | KEEP active; frozen paths inviolate |
| `codesign/event_sim_freezes` | Frozen predictions and score evidence | 2026-10-23 (`e4370bb789`) | none in directory; not run | KEEP immutable |
| `codesign/graphics_interleave_v1` | Graphics contention simulation and physical score records | 2026-10-22 (`f8741b8699`) | yes (3 shown); not run | KEEP evidence; labels must remain separate |
| `codesign/heldout` | Held-out prediction declarations | 2026-10-06 (`619f95f86a`) | none in directory; not run | KEEP frozen evidence |
| `codesign/include` | C/C++ memory-map header shared by probes | 2026-10-17 (`3b20a9ff93`) | none in directory; not run | KEEP |
| `codesign/schemas` | Resource, measurement and manifest JSON schemas | 2026-10-06 (`35a21400b6`) | none in directory; not run | KEEP |
| `codesign/tensor64_codesign` | Shared co-design model/calibration package | 2026-10-18 (`56c18750d6`) | yes (shared codesign/tests); not run | KEEP active |
| `codesign/tests` | Co-design verification suite | 2026-10-19 (`4d2adf3795`) | yes (8 shown); not run | KEEP tests |
| `codesign/tools` | Co-design build/fit/analysis support scripts | 2026-10-24 (`2d9f990d7b`) | yes (8 shown); not run | KEEP; review one tool at a time |
| `experiments/cloud_probe` | Historical cloud capacity/training feasibility experiments | 2026-10-24 (`51d97a746d`) | none in directory; not run | ARCHIVE candidate, only after dependency review |
| `experiments/miniature` | Miniature model/export baseline | 2026-10-06 (`c1509aa9cc`) | none in directory; not run | ARCHIVE candidate, keep reproduction inputs |
| `experiments/n64_native` | N64-native architecture/training/numerics implementation | 2026-10-06 (`8c2d26d48c`) | yes (8 shown); not run | KEEP active |
| `experiments/neural_composer` | RSP musical composition prototype and guest tests | 2026-10-21 (`b35eb39053`) | yes (5 shown); not run | KEEP active |
| `experiments/neural_dream_sculpture` | Visual N64 dream-sculpture experiment and metrics | 2026-10-20 (`4c23e52c5a`) | yes (2 shown); not run | KEEP active |
| `experiments/neural_life` | N64 neural cellular simulation and captures | 2026-10-21 (`072f040740`) | yes (5 shown); not run | KEEP active |
| `experiments/open_checkpoints` | Published model/checkpoint comparators and exporters | 2026-10-15 (`0c6fcd9562`) | yes (2 shown); not run | KEEP reference |
| `experiments/t64_quality` | Primary candidate quality pipelines and evaluations | 2026-10-24 (`119a610b92`) | yes (8 shown); not run | KEEP active |
| `experiments/teacher_transfer_v1` | Teacher distillation/KD and bakeoff tooling | 2026-10-23 (`bd4587e307`) | yes (8 shown); not run | KEEP active |
| `scripts/assets` | Private artifact archive and hydration utilities | 2026-10-08 (`bf93b5a3ed`) | yes (3 shown); not run | KEEP safeguards |
| `scripts/ci` | Portable validation and private asset guard | 2026-10-08 (`571f3460b2`) | yes (1); 7 Python guard tests PASS | KEEP gates |
| `scripts/research` | Research acquisition metadata helper | 2026-10-15 (`3fc0f378c5`) | none in directory; not run | KEEP pending ownership review |
| `tools/cache_sentinel` | Cache sentinel Go utility and its tests | 2026-10-23 (`36f57da4aa`) | yes (sentinel_test.go); Go test PASS | KEEP; verify independent use |

## Ignore changes, narrowly tied to regenerators

| Output ignored | Reproducer | Evidence limit |
| --- | --- | --- |
| `benchmarks/n64/hang_recovery_probe/obj_*/`, `hang_probe_*.z64` | `benchmarks/n64/hang_recovery_probe/Makefile:9,53-73` | This ignores only that Makefile's object directories and ROM outputs; capture destination is a separate private OUT_DIR. |
| `benchmarks/n64/sd_pi_overlap_probe/build/`, `sd_pi_overlap_probe.z64` | `benchmarks/n64/sd_pi_overlap_probe/Makefile:13,26-45` | No benchmark data/result path is ignored. |
| `benchmarks/n64/heldout_x5_v6/obj/`, `e2e_decoder_v1.z64` | `benchmarks/n64/heldout_x5_v6/Makefile:49,63-86` | Build intermediates and rebuildable ROM only; frozen prediction/MEAS-PHYS records unchanged. |
| Existing `benchmarks/n64/build*/` (unchanged) | `benchmarks/n64/Makefile:7,491-499`; `.gitignore:4` | Already ignored; do not blanket-ignore all probe directories or `experiments/t64_quality/pod_pack`. |

**Important exception:** `experiments/t64_quality/pod3b_pack_v1.sh:2-4,22` and `pod10b_pack_v1.sh:2-5` invoke `pod_pack/pack_slice.py`. The absent or untracked `pod_pack` source is not a proved regenerable build output; neither ignore nor remove it. Its absence in this worktree is a dependency gap.

## No-reference, no-associated-test candidates (not retirement approvals)

The task-local reference scan inspected 154 tracked scripts from `scripts/`, `tools/` and `codesign/tools/` against tracked textual source and docs. A candidate was not found by exact filename-stem search in any **other** tracked text file and had no test reference. Generated invocations, external users and shell dispatch may be invisible; treat these as **HYPOTHESIS: unused**, and never automatically retire physical tooling.

| Script | Last touched (commit) | Recommendation |
| --- | --- | --- |
| `scripts/build_count_calibration_physical.sh` | `56c18750 2026-10-18` | KEEP pending owner/entrypoint check; archive candidate only |
| `scripts/build_falcon_hardware_verify.sh` | `56c18750 2026-10-18` | KEEP pending owner/entrypoint check; archive candidate only |
| `scripts/build_pi_frontier_physical.sh` | `56c18750 2026-10-18` | KEEP pending owner/entrypoint check; archive candidate only |
| `scripts/build_pi_research_physical.sh` | `56c18750 2026-10-18` | KEEP pending owner/entrypoint check; archive candidate only |
| `scripts/build_resident_rsp_block_v2.py` | `a14a6196 2026-10-15` | KEEP pending owner/entrypoint check; archive candidate only |
| `scripts/build_stage4_physical.sh` | `56c18750 2026-10-18` | KEEP pending owner/entrypoint check; archive candidate only |
| `scripts/fetch_model_configs.py` | `b4e0c37a 2026-09-30` | KEEP pending owner/entrypoint check; archive candidate only |
| `scripts/pack_engram_microbench_rom.py` | `6aed37e7 2026-10-15` | KEEP pending owner/entrypoint check; archive candidate only |
| `scripts/step0_console_sanity.py` | `9ce4336f 2026-10-17` | KEEP pending owner/entrypoint check; archive candidate only |

**Method:** task-local `find_unreferenced.py`; exact stem scan excludes self-reference, does not read Private/untracked files, and does not prove absence of runtime or external references. An associated test is detected by a reference in a tracked test file; no such reference was found for the rows above. Do not act on this list without a second static/dynamic entrypoint audit.

## Docs link checker

`tools/check_docs_links.py` checks inline Markdown links, link reference definitions and HTML href/src attributes in `docs/*.md` and `docs/research_notes/*.md`; it skips fenced/inline code, URL schemes and same-page anchors, decodes URL-encoded paths, and checks target existence only (not anchor IDs). `tools/test_check_docs_links.py` is isolated standard-library unit coverage.

Initial audit: **652 Markdown files; 522 local targets; 13 unresolved**. Full per-line machine-readable list is task artifact `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-053017-5e20/broken_links.json`.

Examples and classifications:
- `docs/CODESIGN_EXECUTION_CURSOR.md:257` refers to `docs/RESEARCH_512MB_ARCHITECTURES_AND_ADVANCED_COGNITION.md` from a `docs/` file (likely extra docs prefix).
- `docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md:19,26,27,37,53` uses `file:line` target syntax, not ordinary Markdown path targets.
- `docs/research_notes/2026-10-21_zarchive_integration_v1.md:13,58,118` uses cross-repository relative paths; those targets are not present at that relative location in this isolated worktree.
- `docs/research_notes/2026-10-23_upstream_first_training_infra_v1.md:39` points to a path with an extra parent level.

### Execution notes
- Baseline `git status --short`: empty; source `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-053017-5e20/status_before.txt`.
- Repo branch guard rejects detached HEAD because its lease verifier requires a branch (`scripts/check_upstream_main_only.sh:106-175`). This is an explicit task-vs-repo-policy conflict; no branch or tag was created.
- Baseline Tick four-module unittest invocation failed at import due to absent `simpy` for Python 3.15. Log: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-053017-5e20/fast_tests_before.log`. This is not a Tick regression.
- Before edit: `python3 -m unittest discover -s scripts/ci -p test_private_asset_guard.py`: 7 tests PASS; test checker: 2 tests PASS.
- Neither a link-checker complaint nor the historical archiving recommendation authorizes changing MEAS-PHYS, EMU, SIM-SUM, SIM-TICK or frozen predictions.
