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
| `benchmarks/n64/{e2e_decoder_v1,heldout_x5_v4,heldout_x5_v5,heldout_x5_pingpong_v1,heldout_x5_pingpong_v2,heldout_x5_pingpong_v3,w7_overlap_v1}/{obj/,e2e_decoder_v1.z64}` | Each named `Makefile:5-29` declares `BUILD_DIR ?= obj` and a ROM target `e2e_decoder_v1.z64` | Anchored `benchmarks/n64/.gitignore` rules only; no captured physical runs or historical predictions. |
| Existing `benchmarks/n64/build*/` (unchanged) | `benchmarks/n64/Makefile:7,491-499`; `.gitignore:4` | Already ignored; do not blanket-ignore all probe directories or `experiments/t64_quality/pod_pack`. |

**Important exception:** `experiments/t64_quality/pod3b_pack_v1.sh:2-4,22` and `pod10b_pack_v1.sh:2-5` invoke `pod_pack/pack_slice.py`. The absent or untracked `pod_pack` source is not a proved regenerable build output; neither ignore nor remove it. Its absence in this worktree is a dependency gap.

## Unreferenced tool candidates (checked with `rg`; no retirements)

The earlier name-stem scan was incomplete because it skipped raw transcript JSONL files; **six of its nine candidates have historical documentation references**. This was corrected with `rg --files-with-matches --fixed-strings <basename> scripts tools codesign benchmarks experiments docs`, excluding the self-index line in this inventory. Citations to transcripts count as references, not endorsements for live use. None of the listed scripts had an associated tracked test discovered by the initial test-name cross-reference scan. No scripts were retired.

| Candidate script (no active call or test established) | Repository references beyond this inventory | Assessment |
| --- | --- | --- |
| `scripts/build_resident_rsp_block_v2.py` | none by `rg -F` basename | HYPOTHESIS unused; retain pending active entrypoint review |
| `scripts/pack_engram_microbench_rom.py` | none by `rg -F` basename | HYPOTHESIS unused; preserve build reproducibility |
| `scripts/step0_console_sanity.py` | none by `rg -F` basename | HYPOTHESIS unused; retain hardware recovery tooling |
| `scripts/build_count_calibration_physical.sh` | `docs/transcripts/2026-10-11-hil-codesign/raw/transcript.jsonl` and `transcript_full.jsonl` | Historical reference, **not** unreferenced |
| `scripts/build_falcon_hardware_verify.sh` | same two archived transcript files | Historical reference, **not** unreferenced |
| `scripts/build_pi_frontier_physical.sh` | same two archived transcript files | Historical reference, **not** unreferenced |
| `scripts/build_pi_research_physical.sh` | same two archived transcript files | Historical reference, **not** unreferenced |
| `scripts/build_stage4_physical.sh` | same two archived transcript files | Historical reference, **not** unreferenced |
| `scripts/fetch_model_configs.py` | same two archived transcript files | Historical reference, **not** unreferenced |

To verify independently, run `rg -F -l 'build_pi_frontier_physical.sh' docs scripts` or `rg -F -l 'step0_console_sanity.py' scripts tools codesign benchmarks experiments docs`. This is a **reference census**, not a proof of dead code: dynamic invocation, external automation and private scripts may reference any candidate. Neither unreferenced files nor historical references authorize retirement.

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
- Turn 2: `bash scripts/ci/run-portable-gates.sh` PASS (7+9+17 tests), `python3 -m unittest discover -s tools` PASS (2), `go test ./...` PASS (cache sentinel). Complete co-design suite remains environment/asset-limited: canonical virtualenv has ONNX/protobuf but detached worktree lacks excluded checkpoint packs; Tick suite requires unavailable SimPy. The isolated co-design unittest suites passed 84 tests (44+5+7+10+6+5+7); its additional pytest-only probe tests passed 2. The full co-design discovery returned 203 tests, 24 errors and 2 skips both before and after, all from unavailable ignored checkpoint/pack paths; see the task-local logs. No physical probes or console tests ran.
- Neither a link-checker complaint nor the historical archiving recommendation authorizes changing MEAS-PHYS, EMU, SIM-SUM, SIM-TICK or frozen predictions.

## Turn 3: explicit ignore/evidence regression guard

- `tools/test_repo_hygiene.py:1-81` checks **20** synthetic Makefile-regenerable ROM/object paths and **18** intentionally unignored source, frozen-prediction, score and `experiments/t64_quality/pod_pack` paths using `git check-ignore --no-index`. This is path-policy verification only, not a physical measurement or evidence deletion.
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-053017-5e20/turn3_link_triage.md` maps all 13 unresolved documentation links to concrete repair suggestions with existence checks. Historical MEAS-PHYS source reports and cross-repository references were not edited.
- The full Tick import suite remains blocked by the locally absent `simpy==4.1.2` dependency (`codesign/event_sim/requirements.txt:1`). Full co-design discovery needs ignored model packs outside this worktree. Neither prerequisite was fabricated or pulled from a service.
