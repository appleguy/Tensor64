# Tensor64 portfolio lanes

**Status:** active agent-routing layer  
**Updated:** 2026-10-15  
**Read with:** `AGENTS.md`, `docs/CURRENT_PROGRAM_STATUS.md`, `docs/CODESIGN_EXECUTION_CURSOR.md`, and the live steering cursor [`docs/research_notes/2026-10-13_principal_architect_cursor.md`](research_notes/2026-10-13_principal_architect_cursor.md) alongside [`docs/research_notes/ULTRA_DECISION_LEDGER.md`](research_notes/ULTRA_DECISION_LEDGER.md).

Tensor64 now has enough independent work that agents should not all chase the same locally convenient next task. This document is the coarse portfolio view above the detailed Uxx execution graph and active owner table.

A **lane is an ownership/routing choice, not a replacement for dependencies**. Each agent should pick one primary lane for a working session, then take the highest-value ready work unit inside that lane without violating the detailed cursor, console serialization, evidence rules, or another agent's tracked work.

The portfolio deliberately uses only four coarse lanes.

## Lane H — Hardware & Execution

**Question:** What does the real N64 cost, and what execution shapes actually work well on the machine?

This lane owns the physical machine and the target-side mechanisms that turn architecture hypotheses into measurable execution:

- physical N64 / Expansion Pak / SummerCart64 telemetry;
- benchmark ROMs and autonomous-console reliability needed to obtain that data;
- CPU, RSP, PI, SP-DMA, RDRAM/RI, cache, synchronization, contention, alignment, queueing, and overlap characterization;
- RSP kernels, target numerical kernels, DMEM/IMEM tiling, packing/layout, ownership boundaries, and runtime scheduling when the work is driven by a concrete hardware question;
- candidate-shaped synthetic probes and later partial/end-to-end physical model execution.

**Current highest-value H work:**

1. recover the physical console lane and obtain strict compute-only RSP evidence (U05);
2. measure ranking-relevant CPU↔PI contention (U08);
3. later run frozen held-out composed schedules (U12);
4. only after the calibration/validation queue, run candidate-specific U23 physical probes that can change an architecture decision.

**Do not:** accumulate telemetry because it is easy, consume the console for a lower-value probe ahead of the serialized queue, or quietly treat Ares/host timing as physical truth.

## Lane C — Co-design & Validation

**Question:** Can Tensor64 predict unseen candidate execution accurately enough to choose architectures before implementing them end to end?

This lane owns the bridge from physical evidence and candidate geometry to trustworthy performance prediction:

- evidence normalization, calibration, feature domains, uncertainty, and contention models;
- whole-model resource accounting and lower bounds;
- ONNX/Timeloop/Chakra/Perfetto adapters and mapped execution plans;
- simulator/scheduler behavior, memory lifetimes, layout bindings, and candidate prediction;
- prediction-before-observation discipline;
- held-out case selection, residual scoring, and model-error classification;
- performance-side Pareto inputs and experiment selection based on uncertainty.

**Current highest-value C work:**

1. as soon as U05/U08 evidence lands, bind it into candidate-valid calibration (U09);
2. refresh candidate predictions (U10);
3. prepare and then freeze held-out validation cases without leakage (U11);
4. score U12 physical results and resist adding simulator complexity until the residuals justify it (U13).

C may prepare software while H is blocked, but should not embellish the simulator speculatively. Prefer a falsifiable prediction plus held-out physical check over another unvalidated feature.

## Lane M — Models & Quality

**Question:** Which N64-native architecture can actually learn enough language quality under the machine's resource envelope?

This lane owns model hypotheses and the quality side of the co-design loop:

- candidate architecture families and exact model geometry;
- F1/F2/F3 and new controls such as shared/recurrent depth when evidence justifies adding them;
- tokenizer/vocabulary and embedding/output-head design;
- quantization-aware and integer-contract training numerics;
- transfer, pruning, recovery, distillation, and from-scratch training;
- common evaluation, matched-budget comparisons, long-horizon recurrent behavior, routing/load-balance metrics, and quality provenance;
- quality-side Pareto inputs.

**Current highest-value M work:**

1. finish F2 S2 candidate-exact integration and make the fully integrated mode actually runnable through the trainer/provenance path;
2. run a deliberately cheap matched candidate-faithful F2 rejection sweep (S3);
3. prevent F2 from monopolizing the lane: bring up the exact F1 topology/parameter/provenance reference and transfer pilot next;
4. add a cheap shared-depth architecture control before making F3/MoE a large investment;
5. study tokenizer/vocabulary/head tradeoffs before expensive survivor training, reporting generated-text efficiency rather than only tok/s.

A topology-only or partial-numerics training run is useful evidence but must not be relabeled as candidate-faithful quality evidence.

## Lane X — Agent & Project Systems

**Question:** Can multiple agents advance Tensor64 safely without repeatedly rediscovering specialist knowledge or corrupting the evidence trail?

This is a bounded leverage lane, not a substitute for scientific progress. It owns:

- specialist agent Skills / concise N64, RSP, PI/SC64, evidence, and model guidance distilled from the repository's research;
- repository routing, handoff quality, and interruption recovery;
- CI and deterministic tests;
- artifact/provenance schemas and reproducibility infrastructure when the need is cross-cutting rather than specific to H/C/M;
- documentation consolidation that materially reduces agent error or duplicate work.

**Current highest-value X work:** package the hard-won specialist invariants now scattered across `AGENTS.md`, research reports, architecture studies, and handoffs into small task-oriented agent Skills. Keep this effort bounded and reuse/link canonical documents instead of copying giant bodies of prose.

X should usually yield to a ready high-information H/C/M experiment. It is a good lane when another agent owns the relevant scientific files, the console is blocked, or a recurring coordination failure is measurably slowing the project.

## Portfolio bias

The current program should behave like **two primary fronts plus one evidence bridge**:

- **H and M are the primary discovery fronts.** H learns what the machine wants; M learns what useful language models can survive those constraints.
- **C is the evidence bridge.** It converts H measurements and M candidate manifests into predictions, then tries to falsify those predictions on held-out hardware.
- **X is a small force multiplier.** Improve it when the leverage is obvious, but do not let project-process work become the project.

The near-term milestone is not "a better benchmark ROM" or "a model that trains." It is a small set of genuinely different candidate architectures with comparable quality evidence, candidate-valid resource accounting, and at least one physically validated unseen execution prediction. That is the first meaningful Tensor64 architecture/performance/quality Pareto frontier.

## Pick-a-lane router

At the start of a working session:

1. Run the repository upstream/main guard and inspect HEAD, `origin/main`, and tracked dirty state. Re-read the execution cursor if main moved.
2. If the user explicitly assigned a lane or work unit, use it.
3. If a healthy/reset physical console is available and the next serialized H unit is ready, **H has temporary preemption** because physical access is scarce and its evidence unlocks C.
4. Otherwise choose the highest-value ready lane that does not collide with another agent:
   - choose **M** for candidate architecture/training/quality work;
   - choose **C** when new evidence needs binding/prediction/validation or when held-out software preparation is ready;
   - choose **X** for bounded coordination/Skill/CI work when H/C/M is blocked, already owned, or the cross-cutting leverage is clearly higher.
5. Inside the chosen lane, take the smallest useful ready increment. Do not hop lanes merely because another nearby task looks convenient.
6. A small cross-lane support edit is fine when required to complete the chosen increment. If the support work becomes a separate project, checkpoint, update the cursor/handoff, and explicitly reroute instead.
7. Report the chosen lane in the first user-visible work update and in any handoff. Do not require lane prefixes in commit messages; commits should describe the actual change.

## Existing work-unit mapping

The detailed cursor remains authoritative. Current units route approximately as:

| Portfolio lane | Existing work |
| --- | --- |
| **H — Hardware & Execution** | U05 physical capture, U08 physical contention, U12 physical held-out capture, U23 physical candidate probes, target kernels/ROM/runtime work serving those experiments |
| **C — Co-design & Validation** | U05 fit/binding, U09-U11, U13, candidate prediction/resource/scheduler/trace work, U25 performance-side integration |
| **M — Models & Quality** | U24 F2/F1/F3 training and numerics, new candidate/control definitions, tokenizer/head work, evaluation, U25 quality-side integration |
| **X — Agent & Project Systems** | U90 plus Skills, routing, CI/provenance and cross-cutting documentation |

Some units intentionally cross a boundary, especially U05 and U25. Route by the *question being answered*: physical capture belongs to H; fitting that capture belongs to C. Training quality belongs to M; joining quality and performance into a decision is a C/M boundary activity and should be done only when both evidence sides are eligible.

## Concurrency and ownership rules

- One agent should normally have **one primary lane** at a time.
- Only H may own the physical-console experiment slot, and the existing console queue remains strictly serialized.
- Multiple agents may work in the same portfolio lane only when their files and experiments are clearly independent; inspect tracked dirty state first.
- Generated/untracked historical physical captures are not an ownership signal and must not be bulk-added.
- Long training/inference jobs should be preserved. Other agents should choose source/tests/docs work that does not disturb active compute state.
- Every lane uses the same evidence discipline, tiny-commit policy, and fail-closed provenance rules from `AGENTS.md`.
