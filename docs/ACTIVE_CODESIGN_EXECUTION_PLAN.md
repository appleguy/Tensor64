# Active Tensor64 co-design execution plan

**Status date:** 2026-10-06
**Operational role:** canonical remaining-work queue for the current hardware/model co-design push.
**Read with:** `AGENTS.md`, `docs/REPOSITORY_WORKFLOW.md`, `docs/CURRENT_PROGRAM_STATUS.md`, `docs/CODESIGN_EXECUTION_CURSOR.md`, and `docs/ORIGINAL_CODESIGN_AUDIT_LIVING_ANSWER_2026-10-06.md`.

## Operating rules

- Work directly on `main`; run `scripts/check_upstream_main_only.sh` before every repository operation.
- Make frequent, small, coherent commits and push them. A checkpoint may contain documented unfinished work when that is safer than carrying a large uncommitted change across an interruption.
- Refresh `git status` before relying on ownership assumptions. Do not edit a file another active agent is modifying.
- Historical physical captures under `benchmarks/n64/results/physical-sc64/` and generated `codesign/results/` are not bulk-add targets.
- Physical N64 experiments are console-exclusive and must be serialized.
- Falcon remains a reference consumer and calibration workload, not the architecture optimization objective.
- No Ares timing may be promoted to physical calibration or used as a physical fallback.
- Update this document when a unit changes status, dependency, or conclusion. Keep completed units visible rather than silently deleting them.

## Current checkpoint

At plan creation, `main` was at **8f395c2** (`codesign: preserve PI destination alignment`). Latest implementation checkpoints include **7a234f1** (`bench: isolate RSP compute probe scope`), **4f883a4** (`bench: validate RSP compute probe evidence`), and **67b1dce** (`bench: add compute-only RSP calibration probe`), alongside the rev4 physical builder in **7149ba7**, scoped calibration suite in **9f845ca**, missing-contention preparation in **d3d4264** and **3ef4710**, and N64-native model/probe work through **827e844**. U01 is complete and the tracked tree is clean. The monolithic rev4 physical attempt under `20261006-042147-0700-cost-primitives-schema17-rev4-pi-align-185a254/` is retained as failed evidence because one SRAM record was garbled; U02 now prefers exact scoped captures and is not complete until their retained union provides validated rev4 evidence.

Already-landed foundations relevant to the remaining work include:

- pairwise contention policy plus overlap-specific slowdown intervals and scheduler integration;
- strict held-out validation with calibration/prediction reproducibility and fit-leakage rejection: `805d94b`;
- timing-free per-plan resource rooflines: `bebbb7c`;
- SP-DMA alignment preservation: `180b03a`;
- PI destination-alignment preservation: `8f395c2`;
- Phase-5 fixture compatibility with transfer dimensions: `e94ecc1`.

U01 source work is now clean and pushed. Schema-17 rev4 is partitionable into five exact physical scopes to reduce SRAM telemetry corruption risk: `pi_small` (54 cost + 54 verify rows), `pi_large` (24 + 24), `sp_in` (84), `sp_out` (42), and `cpu_rsp` (51). Their union is the complete 255-row rev4 suite. Commit `9f845ca` lands the scoped suite and commit `7149ba7` adds the reproducible physical builder.

The scoped U02 run is now in progress. `pi_large` completed physically on 2026-10-06 in `benchmarks/n64/results/physical-sc64/20261006-080010--0700-cost-primitives-schema17-rev4-pi-large-0804a11/`: extractor exit 0, validated-complete schema 17 revision 4, exactly 24 cost + 24 verification rows, all verification rows `match=1` and `guard_ok=1`, exact 32 KiB SRAM, and verified embedded ROM build ID `t64rom1:0804a11ccb90bfdfbb99ae89`. The retained ROM SHA-256 is `99711dff065a977e1e2000d96a8d9af17edc96464dd2eb9f35b92c351d29a505`; raw SRAM SHA-256 is `539337f5fff2142d6a5909cc368d2cf939c82182e6e52fac86e696ffea58a6b4`.

`pi_small` is also validated-complete in `benchmarks/n64/results/physical-sc64/20261006-080354--0700-cost-primitives-schema17-rev4-pi-small-0804a11/`: exactly 54 cost + 54 verification rows, all `match=1` and `guard_ok=1`, exact 32 KiB SRAM, and verified embedded build-ID association. Its retained ROM SHA-256 is `367f23672e8f587040bb55858ef1d27b1bb9e547c760c23db725d47d4f30d54b`; raw SRAM SHA-256 is `61339231a972f3d45f2e33d67e1034f413e02db9e5b924536c9b0576f41b0790`.

The first scoped `sp_in` attempt (`/tmp/tensor64-sc64-captures/20261006-083829-0700-cost-primitives-schema17-rev4-sp-in-0804a11/`) remains failed diagnostic evidence and must not enter calibration. Its CRC-valid payload had all 84 expected scope rows, but 43 rows reported `duration_upper_ticks` exactly one tick smaller than `raw_end_counter - raw_start_counter`; every lower bound matched its raw counters. A clean untouched reproduction of the exact same `0804a11` ROM under `/tmp/tensor64-sc64-captures/sp-in-repro-0804a11/` reproduced the same signature in 52/84 rows. The accepted rev3 capture still passes the same strict validator.

Generated MIPS for the failing scoped rev4 build read the final Count with `mfc0 v0,$9` and consumed `v0` immediately in the upper-bound subtraction; accepted rev3 happened to place one independent instruction before its first consumer. Commit `e7a7abb` added one explicit `nop` immediately after the final SP-DMA Count read, after the measurement endpoint and before any duration arithmetic, without changing extractor tolerance or timestamp boundaries. The exact committed build emits `mfc0 v0,c0_count; nop; subu upper; subu lower`.

The physical A/B result is now reproducible: both unspaced controls failed (43/84 and 52/84 one-tick upper-bound mismatches), while two independent runs of the exact `e7a7abb` spaced artifact passed unchanged strict validation with 84/84 scope rows and zero raw-counter mismatches. The canonical accepted bundle is `benchmarks/n64/results/physical-sc64/20261006-092846--0700-cost-primitives-schema17-rev4-sp-in-count-spacing-e7a7abb/`; replication is `benchmarks/n64/results/physical-sc64/20261006-093351--0700-cost-primitives-schema17-rev4-sp-in-count-spacing-repeat-e7a7abb/`. Both have verified embedded build ID `t64rom1:e7a7abbbc56adfa8a6e9abf2`, ROM SHA-256 `44c378b3d1f79101e006f5ff310a82a022f47fc3a2ab2e1332dad6ea3ec712a0`, and ELF SHA-256 `766b11013f6a9f44009a91d31d4764591309253a2f1e145118cb812e655f809d`; raw SRAM hashes are respectively `974bb3adf19fa96004620e128d46214e674b9ad30b9eb9e94af3a54f18c7ae2e` and `270bac12c4a4c2f581eca3f824ce15357d2f53b1db452eee6f4a04b0ec5f4204`. The earlier 09:31 replication archive attempt hit only a transient GitHub guard timeout after capture and is retained separately as partial archival provenance.

This A/B establishes a physical immediate-consumer/code-generation interaction for this loop strongly enough to accept the measured `sp_in` evidence because the added instruction occurs after the captured endpoint. It does **not** yet establish a general architectural R4300 `mfc0` hazard; keep that broader interpretation provisional.

`sp_out` is now validated-complete in `benchmarks/n64/results/physical-sc64/20261006-094133--0700-cost-primitives-schema17-rev4-sp-out-be0ca10/`: exactly 42 `SP_DMA_GROUP_DOT_TO_RDRAM` rows spanning seven sizes, both RDRAM mod-16 classes, and three samples; zero raw-counter redundancy mismatches; exact 32 KiB SRAM; strict extractor exit 0; and verified embedded build ID `t64rom1:be0ca1041b691fda9cae549b`. Retained ROM SHA-256 is `760408befd7cbe511bf87d0b93d8a2b706335d910ab2f4a05d0d1007874b44e5`, ELF SHA-256 is `878e5f5f9b577ab25c637caa25a8a6cd5abf831f5ad099f7a22192c16c86d2ec`, and raw SRAM SHA-256 is `6c5978cb5d1d2414f2ef1955ff6abaf46880b7d970c11453f5700b30382ed850`.

`cpu_rsp` is now validated-complete in `benchmarks/n64/results/physical-sc64/20261006-094505--0700-cost-primitives-schema17-rev4-cpu-rsp-ad861d6/`: exactly 51 rows across 17 physical points × three samples, comprising 9 `CPU_ACTIVATION_QUANTIZATION`, 15 composite `RSP_GEMV_CHUNK`, 18 `CPU_RSP_WAIT_AND_INVALIDATE`, and 9 `CPU_AFFINE_EPILOGUE` rows; zero raw-counter redundancy mismatches; exact 32 KiB SRAM; strict extractor exit 0; and verified embedded build ID `t64rom1:ad861d610beeb55614277361`. Retained ROM SHA-256 is `426a8586e6dcf2070f97acaf93932b27f8aadd68bc9bab88e1c34ee6cfd5f5db`, ELF SHA-256 is `b227130dccec42b22e6ae6826370210e135dd680be1959bf65cfd4742a5a8b05`, and raw SRAM SHA-256 is `ed696056337bde361cc3f2a937d5d087bec5b97c02dca0442638f9dd8e92262b`.

U02 is now complete: the accepted scoped union contains all five intended rev4 scopes (`pi_small`, `pi_large`, `sp_in`, `sp_out`, `cpu_rsp`) and therefore all 255 intended rev4 cost rows. U03 normalization/recalibration is the next critical-path unit.

U03 normalization has started. Ingesting each accepted rev4 scope independently from `codesign/configs/hardware/physical-safe-template.json` with the current evidence adapter yields exactly 255 unique normalized `COST_PRIMITIVE` rows across five run IDs. Every row has calibration revision `t64:calibration_revision:v1:113660772c09725d52632dee` and the same canonical runtime hardware-profile ID `t64:hardware_profile:v1:e7a57dae09d97fefd96922cc`. Re-normalizing the accepted rev3 capture with current code produces that same `e7a57d...` profile ID. The older generated rev3/bound artifacts use legacy ID `t64:hardware_profile:v1:0fae00e329ac4970a770ee19` because they predate canonical masking of volatile `RI_REFRESH` bit 16; rev3 and rev4 raw refresh values differ by exactly `0x10000`. Treat this as generated-artifact staleness, not a physical hardware-profile mismatch.

Scoped-union calibration input is now first-class: `f1f9d30` makes `tensor64_codesign.calibration --records` repeatable and tests aggregation across files; `31e4c51` documents the workflow. The full codesign suite passes 185/185 tests. Running the calibration CLI directly on all five normalized rev4 scopes yields 255 observations on profile `e7a57d...`; seven of eight plan models fit, and the only missing model is `RSP_GEMV_CHUNK`. All 15 U02 RSP rows are correctly excluded because their work boundary is `gemv_command_including_internal_sp_dma`, while every regenerated Falcon plan requires `rsp_vector_dot_compute_only`. This is the intended strict boundary gate and leaves U05 compute-only RSP evidence as the sole primitive-fit blocker.

U03 first-pass recalibration is now reproducible from the accepted raw capture bundles. Commits `6d99054`, `76e6bf3`, and `c2d1000` add an exact five-scope union validator, pin the accepted capture set, and rebuild normalization directly through the existing evidence adapter. The rebuilt union is byte-stable at SHA-256 `2f48a557c7b7ca8dd40f2bd7052f74c8dcfde21ce0fc8a7d8546a2563d6b9350`.

The current-profile artifacts regenerate cleanly under `t64:hardware_profile:v1:e7a57dae09d97fefd96922cc`. The accepted Count calibration remains `t64:count_calibration:v1:3ff7f99a72e857d4ea29200f`; its regenerated binding is `t64:count_clock_binding:v1:668f638c3f3679cb18735deb` with the unchanged 46,875,216.65783471 ticks/s estimate. Rebuilding the Falcon mapping/Chakra plans with the same retained RSP ELF SHA-256 `e7da2b268950d293cf6e2a0c59fe156435879b909ce38d788d84b0d821fdb38d` produces five plans on the canonical profile. The old legacy-profile plans correctly reject rev4 evidence as a mixed-profile input rather than silently rewriting lineage.

The generated first-pass bundle is under `codesign/results/rev4-scoped-u03/` and remains generated/untracked by repository policy. Its physical cost calibration is explicitly `incomplete`: 255 observations are retained, seven of eight required plan models fit, and all 15 composite-boundary `RSP_GEMV_CHUNK` observations are preserved but excluded. `RSP_GEMV_CHUNK` is the sole missing model until U05 supplies `rsp_vector_dot_compute_only` evidence. Key generated hashes are: evidence manifest `a3a96e00bed9f1654f0474f41c9dd019368d1c4bd681c8ace6040baac0b6ed29`, bound resource manifest `467042c96c768fadbcc31f125b986e672fc8c64ea71118db678cac499b563ab3`, Count binding `496a721bc8a797543379237c71e66883ce398cf560f60949f74182fb98db4c2f`, Chakra manifest `527599d7f86f6df6e58e9c1f707f93e233587ea744850b47f0c62425afab9cc6`, and partial calibration `733aa834db9d2a8f14b6c145b2740b9fec0d5948d47be7b5a6a9eecdfc6008db`.

The rev3 comparison is intentionally not a silent replacement. Re-normalizing its 72 physical rows with current identity code yields the same canonical `e7a57d...` profile, but all 72 predate explicit work-boundary annotation and therefore fail today's exact-boundary calibration gate. Keep the retained rev3 calibration as historical legacy-boundary evidence rather than retroactively certifying it. Relative to that retained artifact, rev4 changes PI and SP DMA from sparse global affine fits to alignment-indexed monotone piecewise surfaces, extends PI from 1 KiB–256 KiB to 8 B–256 KiB, and extends SP DMA from sparse 128/256-byte minima through at most 1 KiB to two alignment surfaces spanning 32 B–2 KiB. Production-form CPU probes also materially change the measurements: activation-quantization affine slope falls from about 21.03 to 6.79 ticks per logical byte-work unit, while affine-epilogue slope stays close at about 3.92 versus 3.82; drained wait/invalidate gains six sizes and a substantially smaller residual envelope.

Three-sample state effects remain explicit rather than averaged away. Rev4 `RSP_GEMV_CHUNK` still has a pronounced cold first sample at 2,048 MACs: sample 0 is about 3,449 ticks versus about 1,597 ticks for the mean of samples 1–2, roughly +116%. Small CPU shapes, tiny PI transfers, and SP-DMA cells show smaller first-sample effects, so the current surfaces should be treated as empirical envelopes, not proof of a fully identified state model.

## Dependency graph

Primary physical/simulator critical path:

```
U01 rev4 source finalization
  -> U02 clean rev4 physical capture
  -> U03 rev4 normalization / first-pass recalibration
      -> U06 transfer-surface fit / gap analysis
      -> U09 complete physical calibration

U04 compute-only RSP probe preparation
  -> U05 compute-only RSP physical capture + fit
      -> U09 complete physical calibration

U07 missing-contention probe preparation
  -> U08 missing-contention physical capture + fit
      -> U09 complete physical calibration

U09 complete physical calibration
  -> U10 five-candidate Chakra prediction refresh
  -> U11 freeze/select held-out composed cases
  -> U12 held-out physical capture
  -> U13 held-out scoring / residual analysis
```

Model/architecture track, largely independent of the physical critical path:

```
U20 whole-model candidate-manifest schema
  -> U21 whole-model resource/token rooflines
  -> U22 initial N64-native candidate library
      -> U23 shape-faithful synthetic probe generator
      -> U24 controlled training/evaluation sweeps

U13 + U21 + U24
  -> U25 performance/quality Pareto integration
```

All physical executions from U02, U05, U08, U12, and later U23 experiments share one console lock and therefore serialize even when their software preparation is independent.

## Work units

### U01 — Finalize schema-17 rev4 calibration suite
**Status:** DONE 2026-10-06 in `9f845ca`; reproducible scoped physical builder landed in `7149ba7`.
**Dependencies:** none.
**Parallelism:** independent of model-manifest/training work.
**Goal:** finish the current rev4 benchmark/extractor expansion and checkpoint it from committed source.

Current intended coverage includes:

- PI sizes down to small-transfer regimes plus destination mod-16 classes;
- SP-DMA size/alignment classes already preserved in calibration;
- larger RSP GEMV shapes through 768 rows / 49,152 MACs;
- drained wait/invalidate sizes through Falcon-relevant ranges;
- production-form CPU quantization and epilogue probes already landed.

**Done when:** focused extractor tests pass, ROM builds, required native Falcon golden/regression checks pass, diff is reviewed, and the rev4 source is committed/pushed separately from later physical results.

### U02 — Capture clean physical rev4 evidence
**Status:** DONE 2026-10-06. All five scoped rev4 captures are validated-complete and retained with exact provenance.
**Dependencies:** U01 DONE.
**Console:** EXCLUSIVE.
**Goal:** obtain the canonical schema-17 rev4 physical calibration capture from committed source.

Requirements:

- build from the committed revision only;
- autonomously boot/run the direct-cost suite;
- avoid AUX/SRAM access during timing;
- preserve exact ROM, ELF, build manifest/config, SRAM/raw telemetry, hashes, and counters;
- retain the capture as new evidence rather than silently replacing rev3.

**Done when:** capture is validated-complete, extractor accepts the expected rev4 payload, and exact artifacts/provenance are retained.

### U03 — Normalize rev4 and perform first-pass recalibration
**Status:** DONE 2026-10-06 for first-pass recalibration in `6d99054`, `76e6bf3`, and `c2d1000`. Full eight-model calibration remains intentionally blocked on U05 rather than being hidden inside U03.
**Dependencies:** U02.
**Parallelism:** software-only after the capture.
**Goal:** bind rev4 to the accepted physical hardware profile / Count calibration and compare it explicitly with rev3.

Check:

- work-boundary semantics;
- production CPU probes;
- first-sample/state effects;
- nonlinear or piecewise behavior;
- candidate-required feature-domain coverage;
- rev3-vs-rev4 deltas rather than silent replacement.

**Done when:** a reproducible rev4 calibration artifact exists with explicit completeness/incompleteness and a comparison report against rev3.

### U04 — Build a true compute-only RSP characterization probe
**Status:** DONE 2026-10-06 in `67b1dce`, hardened in `4f883a4`, and isolated from unrelated calibration ROMs in `7a234f1`.
**Dependencies:** none.
**Goal:** isolate `rsp_vector_dot_compute_only` timing across useful tile/tail shapes without internal SP-DMA work.

The diagnostic overlay copies the production `rsp_gemv_i4v.S` vector body instruction-for-instruction, preloads its own DMEM outside the timed window, times only compute plus submit/drain bounds, stores output after timing, and requires numerical equality with a production-kernel reference. The extractor rejects `rsp_compute` evidence unless the work boundary is `rsp_vector_dot_compute_only`, geometry is exactly 32 rows × 64 columns, and `verify_match=1`.

The five physical points are 2,048, 4,096, 8,192, 16,384, and 49,152 MACs with three samples each. The reproducible builder now supports `rsp_compute`; the clean candidate under `dist/cost-primitives-rev4/rsp_compute/` is bound to source `7a234f1`, expects 15 rows, and has ROM SHA-256 `d6fd51c8e949092f75df1aaea0acb0687449ae8c42981a4397edf3ecf46b4958`.

The overlay is linked only for `COST_PRIMITIVE_SCOPE=rsp_compute`, so U02 PI/SP calibration ROMs are not perturbed by diagnostic code.

**Done when:** source/test/build support is committed and ready for a physical run without contaminating U02. DONE.

### U05 — Capture and fit compute-only RSP curves
**Status:** BLOCKED on a reproducible compute-probe startup hang after a confirmed real console power-cycle; U04 software is complete and the exact ROM remains staged.
**Dependencies:** U04.
**Console:** EXCLUSIVE.
**Goal:** establish the physical compute-only RSP model required by the Chakra plan.

A fresh clean `rsp_compute` artifact was built from commit `6b88059` with embedded build ID `t64rom1:6b880597c1e4fb5c0aba0697`, expected 15 cost rows, ROM SHA-256 `faa10a7c27ce5fda53122a4cea0381e8cb053541aec8e614114a9bbff5653637`, and ELF SHA-256 `f1af0eb6b2d742cf257a216b87cab971f239212ec3167caee4194bd1b653c10a`. The first physical attempt is retained only as diagnostic evidence at `benchmarks/n64/results/physical-sc64/20261006-095849-0700-rsp-compute-schema17-rev4-6b88059/`. After a ten-second host-quiet window it contained only the new ROM build ID, `SC64_AUX_INIT`, and `RECOVERY_PREVIOUS,kind=0`; the extractor correctly classified it as validated-partial, with no schema-17 primitive rows or STATUS record. The failure therefore occurred before the compute-only probe began and must not be used for calibration.

A subsequent AUX reboot attempt received no guest echo and did not start a second measurement. `sc64_live.py diagnose --last-recovery warm-relaunch` therefore originally required a physical reset as the next recovery step. `scripts/run_u05_rsp_compute_after_reset.py` encodes that sequence fail-closed: `--verify-only` checks the exact source/ROM/ELF/build-ID contract without touching hardware, while `--ack-physical-power-cycle` is required before the physical path can upload, enforce the quiet window, archive evidence, and run strict post-capture acceptance.

That physical-reset hypothesis has now been tested. On 2026-10-06 at 21:09 PDT, immediately after a user-confirmed real power-cycle, the guarded runner uploaded the exact staged ROM and performed a 15-second host-quiet window. The retained capture at `benchmarks/n64/results/physical-sc64/20261006-210955--0700-u05-rsp-compute-schema17-rev4-6b88059-after-power-cycle/` is again validated-partial with only the build ID, `SC64_AUX_INIT,ready=1`, and `RECOVERY_PREVIOUS,kind=1`. Its live checkpoint is `T64_HW_STAGE_CASE` (30), current=0,total=0, which is emitted by the direct-cost-suite status checkpoint after `rspq_init()`. Therefore another reset is not the next action: instrument/bisect `vec_init()` and the compute-probe init/reference/preload/compute waits with persistent checkpoints, then perform one more physical run only after that diagnostic ROM is staged.

**Done when:** physical evidence is complete, calibration accepts the exact compute-only work boundary, validity ranges/tails are explicit, and no composite SP-DMA work is double-counted.

### U06 — Fit PI/SP-DMA piecewise and alignment-aware transfer surfaces
**Status:** DONE 2026-10-06 for the current five-candidate set. Existing transfer-surface machinery plus the accepted rev4 union cover every currently required PI/SP point without extrapolation.
**Dependencies:** U03 for normalized rev4 evidence.
**Goal:** turn the new size/alignment measurements into calibrated service surfaces rather than one global affine approximation.

The existing `piecewise_monotone_transfer_surface_v1` fit already preserves exact dimension buckets, uses monotone empirical envelopes with piecewise-linear interpolation, and forbids extrapolation. PI selects exact `rdram_mod_16` surfaces; SP DMA selects exact `rdram_mod_16` + `rsp_dmem_mod_16` surfaces.

The accepted `pi_small` + `pi_large` captures normalize to 78 unique PI observations. Their union provides two alignment surfaces with 13 measured sizes each from 8 B through 256 KiB, including the candidate-required 221,184-byte point directly at both alignments. The captures originally normalized to different hardware-profile IDs solely because `RI_REFRESH` bit 16 reflected the live refresh-bank phase. Commit `5002ca6` centralizes the repository's existing refresh-bank identity rule: bit 16 is masked only for stable hardware identity while the raw register remains preserved in provenance. The two accepted PI captures now normalize to the same profile ID `t64:hardware_profile:v1:e7a57dae09d97fefd96922cc`. Focused tests and the full codesign suite pass (185 tests).

The accepted `sp_in` + `sp_out` captures also normalize to that same canonical profile. Each of the activation, weight, and group-dot-output events has 42 observations: two exact alignment surfaces (`rdram_mod_16=0/8`, `rsp_dmem_mod_16=0`) with seven directly measured sizes from 32 B through 2,048 B. Current Chakra source emits `{rdram_mod_16=0,rsp_dmem_mod_16=0}`, and all five current candidates require exactly 128 B activation DMA, 1,024 B weight DMA, and 128 B output DMA. Each required point is therefore directly measured, not extrapolated or merely interpolated. No extra SP size/alignment capture is required for the current five-candidate set.

Commits `f1f9d30` and `31e4c51` make scoped evidence union reproducible at the calibration CLI: repeat `--records <normalized.jsonl>` for each accepted scope, after which the existing strict calibration logic still rejects mixed hardware profiles/revisions and duplicate stable primitive samples.

Use exact measured dimensions and fail closed outside them. U03 has now regenerated the complete five-scope union and current-profile plans. Across all five regenerated plans, the required SP points are exactly `(128 B, rdram_mod_16=0, rsp_dmem_mod_16=0)` for activation, `(1024 B,0,0)` for weight, and `(128 B,0,0)` for output; all are directly measured rev4 points. PI likewise directly measures the required 221,184-byte, `rdram_mod_16=0` slab. If a future candidate introduces a transfer outside these measured size/alignment domains, create a narrowly targeted follow-up capture rather than extrapolating.

**Done when:** all candidate-required PI/SP-DMA points are in measured interpolation domains or are explicitly marked unresolved.

### U07 — Prepare missing contention experiments
**Status:** DONE 2026-10-06. CPU↔PI calibration plumbing landed in `d3d4264`; minimal DAG-aware experiment planning landed in `3ef4710`.
**Dependencies:** current pairwise scheduler/policy infrastructure is already landed.
**Goal:** design only interference experiments capable of changing a schedule/architecture decision.

Highest priority:

- CPU ↔ PI, currently unmeasured and conservatively serialized;
- any higher-order combination that a real candidate schedule could exploit and whose uncertainty could reverse ranking.

Do not build an exhaustive Cartesian-product benchmark for its own sake.

**Done when:** minimal discriminating experiment set and extraction/calibration plumbing are committed.

### U08 — Capture and fit missing contention policies
**Status:** BLOCKED on U07 and console availability; recommended after U02.
**Dependencies:** U07.
**Console:** EXCLUSIVE.
**Goal:** close contention-policy gaps needed for ranking eligibility.

**Done when:** relevant pairs/groups have physical policy + slowdown uncertainty, or are explicitly proven irrelevant to the candidate set.

### U09 — Assemble complete candidate-valid physical calibration
**Status:** BLOCKED.
**Dependencies:** U03 + U05 + U06 + U08, except a dependency may be waived only when proven irrelevant to every candidate plan.
**Goal:** produce the first calibration whose primitive domains and contention policies cover every operation required by the five current Chakra candidates without extrapolation or emulator fallback.

**Done when:** calibration validation is complete and candidate comparison gating can become physically eligible.

### U10 — Re-run all five Chakra candidate predictions
**Status:** BLOCKED on U09.
**Dependencies:** U09.
**Goal:** regenerate predictions for all five candidates using fresh physical primitive fits plus measured contention.

Produce:

- makespan lower/estimate/upper;
- critical path;
- resource occupancy;
- contention policy annotations;
- slowdown uncertainty;
- comparison eligibility;
- resource roofline cross-check.

**Done when:** all five predictions reproduce from committed inputs and ranking is either physically eligible or explicitly unresolved for a named remaining reason.

### U11 — Freeze held-out composed validation cases
**Status:** SOFTWARE PREP can start before U10; final freeze depends on U10.
**Dependencies:** U10 for prediction-before-observation discipline.
**Goal:** choose composed schedules not used for fitting, persist their prediction artifacts before observing the corresponding physical timing, and define acceptance metrics.

Use the strict validator from `805d94b`; do not let held-out physical wall times flow back into the calibration being evaluated.

**Done when:** cases, predictions, exact fit-record set, and run plan are immutable/reproducible before physical capture.

### U12 — Run held-out composed physical validation
**Status:** BLOCKED on U11.
**Dependencies:** U11.
**Console:** EXCLUSIVE.
**Goal:** obtain unseen physical composed schedules with complete plan-node correlation.

**Done when:** complete physical runs are retained with stable IDs and are disjoint from calibration-input run IDs.

### U13 — Score held-out prediction error and classify residuals
**Status:** BLOCKED on U12.
**Dependencies:** U12.
**Goal:** use `heldout_validation.py` to quantify wall/node residuals and uncertainty coverage, then classify systematic errors before adding model complexity.

Track at least ranking usefulness and absolute-error gates described in the architecture synthesis plan.

**Done when:** residual report identifies whether the simulator is ready to prune candidates and what, if anything, requires another calibrated primitive/model refinement.

### U20 — Define whole-model candidate manifest v1
**Status:** DONE 2026-10-06 in `a013e6c`.
**Dependencies:** none; builds on `bebbb7c` roofline semantics.
**Goal:** define a compact architecture/model manifest that composes semantic operations into a token execution without pretending each current projection plan is a whole token.

The manifest should carry:

- stable model/candidate identity;
- layer/block counts and repeated/shared application counts;
- hidden/FFN/mixer geometry;
- quantization/layout choices;
- semantic-op invocation counts per token;
- persistent recurrent/KV state;
- transient memory requirements;
- cartridge-resident versus reusable/pinned weights;
- architecture family metadata needed by training and synthetic probes.

**Done when:** schema/validator/tests exist and token-normalized aggregation is mechanical rather than handwritten.

Implemented shape: `model_candidate_manifest.schema.json` plus `model_candidate.py` now provide deterministic model-candidate IDs, mapped-vs-shape-only operation bindings, explicit per-token operation multiplicity, unique weight-set residency/load policy, state growth, and mechanically derived cartridge/memory accounting. Plan/roofline bindings and training metadata do not perturb model-candidate identity.

### U21 — Aggregate whole-model resource/token rooflines
**Status:** DONE 2026-10-06 in `a46390b`.
**Dependencies:** U20.
**Goal:** extend the timing-free per-plan roofline into honest whole-model totals.

Promote:

- cartridge bytes/token;
- CPU explicit work/token;
- RSP MACs/token;
- SP-DMA bytes/token;
- persistent state bytes;
- transient peak working set;
- synchronization/dependency depth or repeated serial structure.

Physical lower-bound seconds/ticks should be a separate layer using independently measured service rates.

**Done when:** every model manifest can be rejected/bounded on resources before a checkpoint or full runtime exists.

### U22 — Build the first N64-native architecture candidate library
**Status:** DONE 2026-10-06 in `55686b3`.
**Dependencies:** U20/U21 for persisted manifests and resource aggregation.
**Goal:** instantiate several genuinely different N64-native families rather than Falcon tiling variants.

Candidates should vary meaningful structural choices such as recurrence/state-space vs attention/hybrid, sharing/reuse, active parameter set, FFN shape, vocabulary/output strategy, and state footprint.

**Done when:** a small candidate set has exact manifests, resource rooflines, and explicit hypotheses worth testing.

### U23 — Generate shape-faithful synthetic physical probes
**Status:** SOFTWARE PLAN GENERATION DONE 2026-10-06 in `827e844`; physical execution remains console-exclusive and should wait for the calibration/validation console queue.
**Dependencies:** U20 + candidate definitions from U22.
**Software:** parallel.
**Physical runs:** console-exclusive when executed.
**Goal:** generate benchmark workloads from candidate manifests so the hardware can answer performance questions before trained checkpoints exist.

**Done when:** a manifest can generate deterministic probe geometry, movement, synchronization, and expected accounting.

### U24 — Run controlled training/evaluation sweeps
**Status:** IN PROGRESS 2026-10-06. Commit `e3919cd` adds a fail-closed training-experiment provenance contract; `f71b391` further distinguishes topology-faithful float pilots from fully candidate-faithful numerical training. Proxy runs cannot attach candidate identity, and topology-only runs may name a candidate but remain ineligible for final quality/performance joining. Commit `93d6601` adds deterministic bounded-validation budgets to the existing miniature harness. F2 now has an exact topology-faithful MLX reference in `48df624`: `[R,R,R,A]×5`, hidden 384, recurrent/FFN width 768, 6Q/1KV attention, untied rank-128 head, and exactly 54,044,032 parameters matching the candidate manifest. Commit `58be451` adds a bounded WikiText pilot-data builder for the pinned Falcon 32K tokenizer, and `22f133d` adds the deterministic F2 pilot trainer.

The first committed-source F2 smoke run is retained locally at `eval_outputs/n64-native-training/f2/topology-smoke-32t-seed42/`, using tokenizer SHA-256 `7f4447f316d59461f0e642b4d01c2413bdfad5def8fe20178a937f35b2eb804a` and source revision `22f133d`. Experiment ID `t64:training_experiment:v1:302e7b744a7d5ebee7ba12f6` trained 32 tokens at context 16; validation NLL over the fixed first 64 targets moved from 10.409511 to 10.401775. Checkpoint SHA-256 is `922e21b4de5a270c9e2e571b72dd270a8e3ed83014d80a5d0758d594ce73ebf6`. This proves forward/backward/checkpoint/provenance plumbing only; `quality_join_eligible=false` remains mandatory until target fake quantization/integer numerics are represented.

A first controlled three-seed topology sweep is also complete and retained under `eval_outputs/n64-native-training/f2/topology-8192t-seed{42,43,44}/`, with aggregate artifact `topology-8192t-summary.json`. Each run used the same 8,192-token budget, context 32, fixed first 512 validation targets, 3e-4 peak learning rate, 16-step warmup, exact 54,044,032-parameter F2 topology, and the same Falcon tokenizer/data manifest. `experiments/n64_native/summarize_sweep.py` validates those matched budgets/provenance before aggregation. Final validation NLLs were 6.876523, 6.928824, and 6.950183; the mechanically validated mean is 6.918510 with population standard deviation 0.030943, and mean perplexity is 1011.29. This is reproducible evidence that the float F2 topology learns under the pilot setup, not a candidate-quality result: all three runs remain `topology_faithful` and `quality_join_eligible=false`. Commits `74c1224`, `d5600e6`, and `52f5a49` have begun the target-numerics path with exact integer recurrence, Q8.8→Q15 sigmoid-LUT, and attention probability-mass references. Commit `17123e8` adds a float-to-integer recurrence adapter so topology outputs can be checked against the exact per-step state contract without changing the default trainer. The target-numerics path has since added scalar INT2/INT4 and activation references (`27c3838`), fixed-scale and eight-row shared-scale fake quantization (`0bf0d2b`, `6ac4f9a`, `6b5b946`, `8c990d6`), exact sigmoid-LUT and recurrent-update fake quantization (`c2c827d`, `c8cf792`), and an opt-in recurrent-contract model/trainer path (`efc2946`, `1bb06ac`). `5e4aeab` also prevents a topology-only implementation from becoming quality-join eligible merely by relabeling its fidelity; candidate-faithful experiments now require explicit `numeric_fidelity=candidate_exact`.

The first controlled recurrent-contract sweep is retained at `eval_outputs/n64-native-training/f2/recurrent-contract-512t-seed{42,43,44}/` with aggregate artifact `recurrent-contract-512t-summary.json`. Every run used exactly 512 training tokens, context 32, the fixed first 128 validation targets, and `numeric_mode=recurrent_contract`; `6573407` makes mixed numeric-mode sweeps fail closed. Final validation NLLs were 8.576676, 8.847405, and 8.661761; mean 8.695281 with population standard deviation 0.113038. This is evidence that the partial target recurrent numerics train stably at tiny budget, not candidate-quality evidence: all runs remain `topology_faithful` and `quality_join_eligible=false`. Proposal tanh, dense target fake-quant integration throughout the model, attention/KV numerics, integer softmax/remaining LUT behavior, norm/output contracts, and full candidate-exact provenance still gate candidate-faithful evidence.
**Dependencies:** U22.
**Goal:** establish quality as a co-equal axis in architecture selection.

Start with cheap rejection sweeps, then scale promising candidates. Retain config, seed, checkpoint, training tokens, quality metrics, and evaluation outputs.

**Done when:** candidate quality can be compared under controlled budgets and joined back to its hardware/resource manifest.

### U25 — Integrate physical performance and model quality Pareto frontier
**Status:** BLOCKED.
**Dependencies:** U13 + U21 + useful U24 results.
**Goal:** rank architecture choices on measured/predicted N64 cost together with model quality rather than optimizing either axis in isolation.

**Done when:** the next training/hardware experiment is selected from an explicit Pareto frontier with uncertainty and evidence provenance.

### U30 — Legacy Stage-4 Case-18 failure
**Status:** DEPRIORITIZED / CONDITIONAL.
**Dependencies:** none, but physical-console use must not preempt higher-priority calibration/validation work.
**Goal:** investigate only if the failure exposes a generalized primitive, memory-safety, runtime, or modeling defect.

Do not chase 38/38 Stage-4 completion as an end in itself.

### U90 — Continuous repository/CI hygiene
**Status:** ONGOING cross-cutting unit.
**Goal:** preserve reproducibility and interruption tolerance.

Includes:

- tiny commits and frequent plan/status updates;
- CI/test maintenance when contracts evolve;
- deterministic artifact IDs/provenance;
- explicit ownership of dirty files;
- no indiscriminate capture/result commits;
- documentation updates whenever conclusions materially change.

## Recommended console queue

Unless new evidence changes priorities:

1. U02: one clean rev4 calibration run.
2. U05: compute-only RSP characterization.
3. U08: CPU↔PI / other ranking-relevant contention gaps.
4. Any narrowly targeted transfer-surface follow-up required by U06.
5. U12: frozen held-out composed validation cases.
6. U23 candidate-specific synthetic probes after manifests exist.

Do not interleave two physical jobs. Finish capture/provenance for one before staging the next.

## What can proceed immediately in parallel

While U01 remains active elsewhere, safe independent work is:

- U04 compute-only RSP probe design in new files or non-overlapping code;
- U07 missing-contention experiment design in non-overlapping files;
- U20 whole-model candidate manifest/schema;
- architecture hypotheses for U22;
- training harness/config planning for U24;
- documentation/CI work that does not touch U01's dirty trio.

The best default independent next step is **U20**, because it unlocks whole-model rooflines, architecture manifests, synthetic probes, and training without consuming the console.

## Wake prompt

Resume `docs/ACTIVE_CODESIGN_EXECUTION_PLAN.md` and take the highest-priority READY work unit that does not collide with another agent's dirty files or console ownership; make one concrete advance, test it, commit/push a small checkpoint, update the plan, and continue. If the top unit is blocked, record the blocker and immediately advance the highest-priority independent READY unit instead of waiting.
