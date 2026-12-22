# Tensor64 document index

**Current work (2026-12-21):** the [project plan](../../PLAN.md) and [workspace entry page](../../CURSOR.md), both in the workspace outside this repo. The "Current" section below was checked on 2026-10-29 and is a guide to older material, not the present plan.

This guide is for navigation, not approval of results. “Current” means a useful present-day entry point based on the repository text checked on 2026-10-29. “Historical” means dated evidence or a past state. “Superseded” below groups candidates named by the repository-organization proposal; candidate status is not proof that files are duplicates or safe to remove.

For **n-gram memory**, start with [Engram research, N1 measurements and SD layout](research_notes/2026-12-20_ngram_memory.md).

## Names and evidence labels

- **Nintendo 64 (N64)** is the target console.
- **Tick** is Tensor64’s event-based timing simulator. A prediction from Tick is a simulation, not a physical measurement.
- **Q6** is the project shorthand for the production quantized runtime path studied by the multi-position probe. Its exact integer behavior is in [`q6_candidate_contract.json`](../benchmarks/n64/rsp_multipos_i4_probe/q6_candidate_contract.json).
- **Reality Signal Processor (RSP)** is the console’s vector processor; **Peripheral Interface (PI)** is its cartridge and transfer interface; **Rambus dynamic random-access memory (RDRAM)** is its main memory.
- **Cross-entropy (CE)** is the student-training baseline loss. **Knowledge distillation (KD)** trains a student using outputs from a larger teacher.
- **UNCLEAN** means data-overlap or train/evaluation separation risks remain unresolved. Keep the residual list with each affected result; do not claim clean data. Held-out and locked data are excluded from training; the lockbox role is never scored.
- Evidence labels: **PHYS** means a physical-console run; **EMU** means an emulator run; **SIM** means a simulation; **HOST** means work measured or performed on a host computer; **ANALYTIC** means arithmetic or reasoning rather than a run.
- **SCO-147** is the Paperclip task proposing repository organization; its approved first three steps are inventory, this index, and front-door pointers.

## Current

- [Output-head rank × English tokenizer decision space](research_notes/2026-11-03_headrank_english_tokenizer_decision_space.md) — provisional 16K/rank-128 ABI, completed CPU-only Tick sweep, quality/memory limitations and [separate execution handoff](../missions/headrank-english-tokenizer-20261103/HANDOFF.md). Not a model freeze.
- [Project `SPEC.md`](../SPEC.md) — the project objective and owner-directed priorities.
- [Planning iterations](PLANNING_ITERATIONS.md) — the evidence and experiment loop, current queue, and standing rules.
- [Lightning teacher-match mission `SPEC.md`](../missions/lightning-teacher-match/SPEC.md) — the teacher-to-student training mission. Its [progress record, Routing section](../missions/lightning-teacher-match/PROGRESS.md#routing) records the owner’s 2026-10-29 06:06Z decision lifting the operational hold for existing Lightning work under owner-accepted residual risk. The same entry keeps results **UNCLEAN** and excludes held-out and locked evaluations from training.
- [N64 runtime mission `SPEC.md`](../missions/n64-runtime/SPEC.md) — the physical runtime and hardware-measurement mission. It says the production-shaped Q6 probe is not yet registered as a measurement.
- [Diffusion text-model mission `SPEC.md`](../missions/diffusion-text-lm/SPEC.md) — the mission contract. **Unverified status:** this file says the mission is active, while a note in [Planning iterations](PLANNING_ITERATIONS.md) says diffusion remains parked. Resolve the lane status from current owner direction before routing new work.
- [Current co-design front door](../codesign/README.md) — points to the planning queue and simulator. The project `SPEC.md` and planning file describe current simulator and hardware/software co-design priorities.
- [Tick simulator guide](../codesign/event_sim/README.md) — simulator scope, evidence limits, and implementation notes.
- [RSP multi-position probe](../benchmarks/n64/rsp_multipos_i4_probe/README.md) and [RDRAM geometry probe](../benchmarks/n64/rdram_geometry_probe/README.md) — local front doors for the two active hardware-probe areas.
- [N64 research reference index](../n64-reference/INDEX.md) — the local research repository and its subject areas. Contribute source metadata and provenance notes under the matching `n64-reference/` topic; preserve edition, version, and licensing information.
- [Repository-organization proposal for SCO-147](research_notes/2026-10-29_repo_organization_proposal_v1.md) — the inventory and the duplicate/superseded-note candidate list used below.

### Private physical-evidence pointers

These are path pointers only; private contents were not inspected for this index. Physical-console captures and related raw evidence are stored under `/Volumes/NVM/Tensor64-Private/working/physical-sc64/`. The RSP screen-readout note cites `/Volumes/NVM/Tensor64-Private/working/physical-sc64/rsp-multipos-i4/screen-readout/`, including a private owner-photo path. Treat the private path’s contents and current status as **unverified status** here. The checked-in [screen-readout summary](research_notes/2026-10-27_rsp_multipos_i4_screen_readout_v1.md) says it is a physical-screen transcription, not analyzer-grade data.

## Historical

- [RSP multi-position screen readout](research_notes/2026-10-27_rsp_multipos_i4_screen_readout_v1.md) — dated physical-screen summary; its own limitations say it is not analyzer-grade and is not a registered Tick prediction.
- [RDRAM geometry expansion report](research_notes/2026-10-29_rdram_geometry_expansion_v1.md) — dated physical measurement report with stated limits and follow-up proposals. It does not establish a universal timing or placement result.
- [Training history log](research_notes/t64-training/LOG.md) — chronological record. Older hold statements describe earlier conditions; use the current Lightning progress routing entry above for the 2026-10-29 decision.
- [Diffusion mission `SPEC.md`](../missions/diffusion-text-lm/SPEC.md) remains the mission contract, but its execution status is **unverified status** because the repository contains conflicting current/parked notes.
- `docs/research_notes/archive/` contains dated cursor and handoff records. `docs/research_notes/archive-historical-2026-10-27/` is a narrower historical owner-order record; the proposal lists `2026-10-25_codesign_owner_asks_exact_v1.md` and `2026-10-27_old_owner_asks_disposition.md` in that directory. Their present authority is **unverified status**.

## Superseded or duplicate candidates

The following candidates come from the SCO-147 proposal. Their **unverified status** means no full duplicate comparison, owner confirmation, or reference audit was done for this index. This section grants no authority to move, rename, delete, or combine them.

- [`docs/N64_NATIVE_ARCHITECTURE_DESIGN_STUDY_2026-10-03.md`](N64_NATIVE_ARCHITECTURE_DESIGN_STUDY_2026-10-03.md) and [`docs/N64_NATIVE_ARCHITECTURE_STUDY_2026-10-03.md`](N64_NATIVE_ARCHITECTURE_STUDY_2026-10-03.md) — same-title, overlapping-study candidate with differing provenance statements; **unverified status**.
- [`docs/CURRENT_PROGRAM_STATUS.md`](CURRENT_PROGRAM_STATUS.md), [`docs/ACTIVE_CODESIGN_EXECUTION_PLAN.md`](ACTIVE_CODESIGN_EXECUTION_PLAN.md), [`docs/CODESIGN_EXECUTION_CURSOR.md`](CODESIGN_EXECUTION_CURSOR.md), and [`docs/research_notes/2026-10-13_principal_architect_cursor.md`](research_notes/2026-10-13_principal_architect_cursor.md) — overlapping “current status” or queue roles. The proposal calls the first historical and flags the others for reconciliation; present authority is **unverified status**.
- `eval_outputs/open-checkpoints/` and `eval_outputs/open_checkpoints/` — hyphen/underscore path-collision candidate containing separate ignored trees; duplication and current ownership are **unverified status**.

Keep each candidate in place until its original owner and incoming references are checked. The proposal’s candidate list is a review aid, not a cleanup instruction.

- [`sc64/gateware-ideas/GATEWARE-IDEAS.md`](../sc64/gateware-ideas/GATEWARE-IDEAS.md) — SC64 gateware idea register (Engram, n-gram, SD, raw sector, SC64, gateware); paper only, not approved work.
