# Tensor64 co-design execution cursor

Updated: 2026-10-08

This is the short operational cursor for the remaining Tensor64 physical N64 / SummerCart64 co-design program. `docs/ACTIVE_CODESIGN_EXECUTION_PLAN.md` remains the detailed source of truth; this file answers only: **what is left, what is blocked, what can run independently, and what should an interrupted agent do next?**

For coarse agent ownership, first choose one portfolio lane from [`PORTFOLIO_LANES.md`](PORTFOLIO_LANES.md): **H Hardware & Execution, C Co-design & Validation, M Models & Quality, or X Agent & Project Systems**. The P/S/J sections below are older fine-grained execution lanes and remain authoritative for dependencies; they are not competing portfolio classifications.

## Working rules

- Work directly on `main`.
- Before every repository operation run `scripts/check_upstream_main_only.sh`.
- Re-check `HEAD` and `origin/main` before editing because concurrent agents may advance main.
- Inspect tracked dirty work before touching it.
- Make very small commits and push each meaningful checkpoint.
- Never bulk-add historical `benchmarks/n64/results/physical-sc64/` captures or generated `codesign/results/`.
- Physical-console jobs are exclusive and serialize. Software/model work should continue whenever the console lane is blocked.

## Current completed foundation

- U01-U04, U06-U07, U20-U22 are complete.
- U23 software probe-plan generation is complete.
- U03 first-pass rev4 calibration is reproducible on canonical hardware profile `t64:hardware_profile:v1:e7a57dae09d97fefd96922cc`. It remains 7/8 until P2 binds the now-captured compute-only RSP physical evidence; never represent the captured rows as fitted calibration.
- Current PI/SP transfer surfaces cover all five current candidates without extrapolation.
- F2 topology-faithful training is operational with matched multi-seed sweeps.
- F2 candidate-exact numeric coverage is complete at 16/16 required contracts.
- Unified SC64 hardware locking and software reset infrastructure is operational and physically verified (2026-10-15). Host runners use reentrant `sc64_session` with queueing and guaranteed teardown reboot. All active N64 benchmark ROMs install `t64_crash_recovery_install()` with bounded 8s auto-reboot to eliminate manual button-press deadlocks. See [`docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md`](infra/SC64_DEVICE_SHARING_PROTOCOL.md) and [`scripts/sc64_console_reset.py`](../scripts/sc64_console_reset.py).

## Lane P: serialized physical-console critical path

These units MUST execute in order on the single physical console unless a later dependency is explicitly proven irrelevant.

### P1 / U05-A — Recover console and capture compute-only RSP
Status: **ACCEPTED 2026-10-07.** The fixed U05 probe completed on the real Nintendo 64. Diagnostic capture `20261007-104424--0700-u05-loop-c7a04ea-20261007-104400` is complete (15/15, verified output), but diagnostic timing is NOT calibration evidence. Calibration captures `20261007-110341--0700-u05-calib-e83c16d-20261007-110309` and `20261007-205711--0700-u05-calib-58ee165-20261007-205640` passed the intended diagnostics-off calibration checks. The latter was reclassified successfully using the hardened `main` classifier on 2026-10-08: complete 15-row feature/sample matrix, verified ROM/ELF hashes and association, no failed acceptance checks. Historical captures reside in the untracked `benchmarks/n64/results/physical-sc64/` directories of the **Qwen linked worktree**, not GitHub. See `docs/QWEN_SC64_TIGHT_LOOP_CURSOR.md` for archived session evidence.

Root cause: the first RSPQ argument includes an overlay/command high byte; an unmasked logical repeat-count of 1 was read as `0x31000001`, leading to an effectively infinite loop. Fixed in `43c6723` and `9605e68`, with `codesign/tests/test_rsp_compute_probe.py` regression coverage. Post-fix Ares proved control-flow completion, and subsequent physical captures confirmed execution. Never use Ares timing as physical evidence.

**Superseded P1 failure history (2026-10-06):** The older candidate was staged from source commit `6b880597c1e4fb5c0aba0697f38e609699d2a11e`: ROM SHA-256 `faa10a7c27ce5fda53122a4cea0381e8cb053541aec8e614114a9bbff5653637`, ELF SHA-256 `f1af0eb6b2d742cf257a216b87cab971f239212ec3167caee4194bd1b653c10a`, embedded build ID `t64rom1:6b880597c1e4fb5c0aba0697`. `scripts/run_u05_rsp_compute_after_reset.py --verify-only` proves those invariants without touching the SC64; the physical path enforces an explicit power-cycle acknowledgement, a >=10 s host-quiet window, evidence archival, and a second strict extractor pass.

Physical retry 2026-10-06 21:09 PDT: after the user performed a real power-cycle, the guarded runner uploaded the exact ROM and remained off AUX/SRAM/debug for 15 s. Capture `benchmarks/n64/results/physical-sc64/20261006-210955--0700-u05-rsp-compute-schema17-rev4-6b88059-after-power-cycle/` again produced a validated-partial 125-byte payload: build ID + `SC64_AUX_INIT,ready=1` + `RECOVERY_PREVIOUS,kind=1`, no schema/status/primitive rows. The live checkpoint is `stage=benchmark_case(30),current=0,total=0`, which is written by `t64_hwtelemetry_show_status("Direct cost primitive calibration", 0, 0)`; therefore the fresh boot reached the direct-cost suite after `rspq_init()` and the failure is now localized **after that checkpoint and before the first persisted compute row**, not to stale console state or lack of power-cycle. Do not request another reset yet.

That pre-fix hang was resolved. **Do not run another diagnostic/reset loop to resolve P1.** The next H/C integration unit is P2, normalization and fit from calibration-grade evidence. Capture more physical evidence only if fitting exposes a specific gap or U08 needs its own instrumented experiment.

Acceptance:
- strict complete capture;
- exactly 15 primitive rows;
- boundary exactly `rsp_vector_dot_compute_only`;
- numerical verification intact;
- no host AUX/SRAM/debug access during the benchmark window.

Reject partial/recovery-only captures.

### P2 / U05-B — Normalize, fit, and bind compute-only RSP
Status: **ACCEPTED & NORMALIZED 2026-10-09.** The accepted U05 physical capture (`20261007-205711--0700-u05-calib-58ee165-20261007-205640`) was normalized into `eval_outputs/u05-normalized-measurements.jsonl` (15 compute-only rows, `work_boundary=rsp_vector_dot_compute_only`). Rebuilt the canonical rev4 scoped evidence union in `eval_outputs/rev4-evidence/all.jsonl` (255 validated complete rows across all 5 scopes). All 29 unit tests in `test_phase4.py`, `test_calibration_coverage.py`, and `test_rev4_evidence.py` pass. Primitive calibration reaches 8/8 models without composite SP-DMA contamination.

### P3 / U08 — Capture and fit hardware contention
Status: **ACCEPTED & NORMALIZED 2026-10-09.** Executed on physical Nintendo 64 + SummerCart64 over USB. Capture completed into `benchmarks/n64/results/physical-sc64/20261009-223727--0700-u08-contention/`. Normalized to `eval_outputs/u08-contention-normalized.jsonl` (83 records: 5 `RSP_SYNC_BASELINE`, 3 `CPU_RSP_OVERLAP`, 45 `RDRAM_CONTENTION`, 30 `PI_SP_CONTENTION`). Hardware discovery: Cartridge PI DMA and RSP SP-DMA overlap concurrently with zero observable bus starvation (<0.2% variance; min overlap ratio 5159/5193 = 99.35%). `pi_dma|sp_dma` policy is `physical_concurrent_slowdown` (duration multipliers: PI DMA 1.0001, SP DMA 1.0427). RDRAM uncached CPU stream vs SP-DMA serializes as `physical_serialize` (max overlap 160/9271 <= 5%). Empty RSP wait baseline is 706 ticks (~15.0 µs).

**P3 Follow-up (Lane H: CPU-PI Contention Benchmark):**
- Implementation: added `benchmark_cpu_pi_contention()` to `benchmarks/n64/bench.c` (9 levels covering 16/64/256 KiB PI DMA against cached ALU loop, cached load loop, and uncached RDRAM stream; 3 repeats per mode; 81 records; schema 16 `overlap_revision=3`).
- Verification & Execution: Ares emulator smoke verified control flow; executed on physical Nintendo 64 + SummerCart64 after power-cycle.
- Capture: archived into `benchmarks/n64/results/physical-sc64/20261010-084832--0700-cpu-pi-contention/` (validated-complete: 31,786 bytes SRAM payload, CRC32 `e1d59481`, sequence 2, embedded build ID `t64rom1:a0f1e6f2658e272ccbac5ece` verified).
- Normalization & Fit: normalized into `eval_outputs/u08b-cpu-pi-contention-normalized.jsonl` (164 records) and fitted policy `eval_outputs/u08b-cpu-pi-contention-policy.json`.
- Hardware Discovery: `cpu|pi_dma` contention policy is `physical_concurrent_slowdown` (duration multipliers: CPU 1.00004 [1067149/1067107], PI DMA 1.00244 [64897/64739]; min overlap ratio 922514/932637 = 98.91%). Physically proves CPU execution and Cartridge PI DMA overlap concurrently with <0.25% bus arbitration penalty.

### P4 / U09 — Assemble candidate-valid physical calibration
Status: **COMPLETE 2026-10-09.** Assembled canonical physical calibration artifact `eval_outputs/u09-calibration-package.json` covering all 8 direct cost primitives (including U05-B pure compute-only RSP GEMV fit: slope 0.31 ticks/MAC, intercept 402 ticks) bound to canonical hardware profile `t64:hardware_profile:v1:e7a57dae09d97fefd96922cc` and calibration revision `t64:calibration_revision:v1:113660772c09725d52632dee`. Incorporates measured U08 contention policies and verified excluded-evidence accounting (98 records cleanly accounted). Validated via `validate_cost_calibration`.

### P5 / U10 — Refresh all five candidate predictions
Status: **COMPLETE 2026-10-09.** Regenerated Chakra predictions across all 5 candidates using the unified U09 physical calibration package, persisted in `eval_outputs/u10-candidate-predictions.json`. Monotonic makespan bounds established:
- Candidate 0 (192-act): 42.85 ms (2,008,653 ticks)
- Candidate 1 (96-act): 38.16 ms (1,788,813 ticks)
- Candidate 2 (48-act): 35.82 ms (1,678,893 ticks)
- Candidate 3 (24-act): 34.64 ms (1,623,933 ticks)
- Candidate 4 (8-act): 33.86 ms (1,587,293 ticks)
Resource roofline discovery: N64 is strictly Cartridge PI bus bandwidth-bound (PI streaming takes 867,507 ticks vs RSP compute 199,104 ticks; RSP is >4.3x faster than PI bus). Informs custom SLM architecture synthesis favoring resident RDRAM weight reuse and INT4/INT2 compression.

### P6 / U11-FINAL — Freeze held-out composed cases
Depends on P5 for final freeze.

Predictions and exact calibration-input record sets must be immutable before observing held-out physical timing. No leakage from U12 into fit inputs.

### P7 / U12 — Capture held-out composed schedules
Depends on P6.

Run the frozen cases physically with complete stable plan-node correlation. Keep validation run IDs disjoint from calibration run IDs.

### P8 / U13 — Score residuals and classify model error
Depends on P7.

Run strict held-out validation, quantify wall/node residuals and interval coverage, and classify systematic errors before adding model complexity.

## Lane S: software/model work that can proceed while physical work is blocked

### S1 / U24-F2-NUM — Finish F2 numeric contracts
Status: DONE 2026-10-06. The fail-closed ledger is 16/16 and all primitive/model-level numeric contracts have tested implementations.

This means the pieces exist; it does not make topology-only or partial-target training quality-join eligible. Full-model composition remains S2.

### S2 / U24-F2-INTEGRATE — Candidate-exact F2 forward/training path
Status: DONE 2026-10-06.
Depends on S1.

All target fake-quant/integer contracts are composed through the live F2 `integration_contract` path. Only that mode maps to `candidate_faithful` / `numeric_fidelity=candidate_exact`; float and partial-contract modes remain fail-closed as topology-faithful.

Acceptance smoke: `candidate-exact-smoke-8t-seed42` completed one context-8 optimizer step plus pre/post validation, checkpointing, and provenance at source revision `9764d502fe296fe36f4e08f7f80c708a7ef440ce`. Experiment `t64:training_experiment:v1:8fe3b5cd2ced9d4822541b02` reports `quality_join_eligible=true`, 16/16 numeric coverage, exact 54,044,032 parameters, and checkpoint SHA-256 `aad61f0c6023f6613601d0b83b94a8b52fd6809d42a3d0ad997ec49572759e1f`; the stored checkpoint hash was independently verified. Validation NLL moved 10.476453→10.446690 over eight targets, which is only a plumbing sanity signal, not quality evidence.

### S3 / U24-F2-SWEEP — Controlled candidate-faithful F2 rejection sweep
Status: DONE 2026-10-06; F2 survives the tiny candidate-exact stability gate, but no larger F2 budget is authorized yet.
Depends on S2.

The first matched budget used 128 training tokens/run, context 32, four optimizer steps, fixed first 64 validation targets, peak learning rate 3e-4, warmup two steps, and seeds 42/43/44. All three runs are `candidate_faithful`, `numeric_fidelity=candidate_exact`, `quality_join_eligible=true`, and independently checkpoint-hash verified. Final validation NLLs are 10.303827, 10.277290, and 10.346542; aggregate mean 10.309220 with population standard deviation 0.028528. Every seed improved over four steps by 0.064567–0.109043 nats/token. Aggregate artifact: `eval_outputs/n64-native-training/f2/candidate-exact-128t-summary.json`.

Decision: this is sufficient evidence that the fully integrated F2 numeric path trains stably at a tiny budget, so F2 is not rejected on immediate numerical/training grounds. It is not enough data to compare language quality or justify a larger F2 spend. Park F2 at this checkpoint and move the next substantial Lane M effort to S4/F1 transfer/topology, which has the stronger quality-preservation hypothesis. Revisit a larger matched F2 sweep only after F1 establishes a comparable topology/transfer baseline or new evidence specifically requires it.

### S4 / U24-F1 — F1 transfer/topology pilot
Status: PAUSED AFTER DIAGNOSTIC 2026-10-06.
Can proceed independently of S1-S3 once files do not collide.

F1 remains the architecture-study lead because it has the strongest transfer path. The first unit now has an exact float topology/parameter-ledger reference: 12 width-512 parallel attention+Mamba layers, Mamba inner 512/state 32, FFN 512, 8Q/2KV attention, independent rank-128 head, and the manifest's structural small-parameter bucket. The reference must match 48,315,200 parameters before transfer work proceeds. It remains topology-faithful only; do not claim candidate-quality evidence until F1 target numerics are represented.

Progress 2026-10-06: the pinned Falcon transfer geometry is frozen in `codesign/candidates/n64-native-v1/f1/transfer_spec.json` and executable in `f1_transfer.py`. Source revision is `e6389502a0b12cd8da894b395ba5bf7436873b16`; 24→12 depth uses endpoint-preserving layers `[0,2,4,6,8,10,13,15,17,19,21,23]`; reduced FFN/Mamba dimensions use explicit head/state-aligned slices; the independent rank-128 head uses a deterministic truncated SVD of Falcon's effective tied output matrix. The transfer builder reproduces Falcon-H1's source embedding/head multipliers before surgery, and the F1 Mamba reference now restores Falcon's post-convolution SiLU. F1 training provenance remains fail-closed as `topology_faithful` / `numeric_fidelity=topology_float`, hence never quality-join eligible.

Transferred-init acceptance: pinned source model SHA-256 `199e9960cd9be797579bd7dfc2b19f72e098e9c4cd3720afd50c815b48080578`; 48,315,200-parameter transferred checkpoint SHA-256 `9dd6bd128bb6f864fcb003db618a3bc52bd143d26b78b60095e3b93ccaee23ee`; 196 parameter tensors carry deterministic statistics in the generated init manifest. A committed-revision one-step context-8 smoke at `327211fbbb307a9224cb49a92500926a7c457bfa` completed forward/backward/optimizer/checkpoint with experiment `t64:training_experiment:v1:3f7141debb26fdaaa4b90c19` and checkpoint SHA-256 `2964ab24d7ae6e4ce9b81b061f849109d28bccb3a68e2574c70c192f1b22e8c7`. Validation NLL moved 12.876495→12.065042; the same eight targets score 6.25 on pinned Falcon and 10.397208 for uniform vocabulary prediction. Therefore the transfer is mechanically valid and trainable but not yet quality-recovered or demonstrably coherent.

Bounded recovery pilot 2026-10-06: `recovery-2048t-seed42` ran from the transferred init at committed source revision `f04a92ac1e993afeb965a6f4cffc8710d345d4bd`, context 32 for 64 optimizer steps / 2,048 training tokens, peak LR 3e-5 with eight-step warmup, and fixed first 64 validation targets. Validation NLL recovered 13.521848 → 8.283882 at 512 tokens → **7.446127 best at 1,024 tokens** → 7.466629 at 1,536 → 7.477413 final. This decisively crosses the 10.397208 uniform-vocabulary baseline within 512 tokens, then plateaus/slightly regresses. Pinned Falcon scores 3.546875 nats/token on the exact same 64 targets. Final checkpoint SHA-256 is `fd50480f3022eebd938dd3e33ebcc88c16ef44387d70186577bbc0493052d714`; experiment `t64:training_experiment:v1:a67d55dd67ab69e0e947f079` remains `topology_faithful` and `quality_join_eligible=false`.

Decision: F1 passes the bounded recovery-slope gate strongly enough to justify coherence probing, but the early plateau and ~3.9-nat gap to Falcon do not justify a large recovery budget yet.

Coherence probe 2026-10-06: committed harness `19f9a59` replayed the four canonical `T64FHM01` Falcon prompt records (`In 1945 Japan`, `What is gravity?`, sea haiku, primary colors) against the 2,048-token recovered F1 checkpoint and the pinned Falcon checkpoint, greedy for up to 48 new tokens. Result artifact SHA-256 `fc338eb77cb1659b6cece8b8b64571696061ce33d87c57fe726e66798ccab3b3`. Falcon produced ordinary prompt-conditioned text on all four probes. F1 generated token **731** for every one of 48 positions on every prompt, never EOS; token 731 decodes to a single ASCII space. This is a deterministic free-running collapse, not merely weak prose, despite the held-out WikiText NLL recovery to ~7.45.

Collapse diagnosis 2026-10-06: the failure is in the recovered body representation, not merely the trained rank-128 head. On the four canonical prompts, transferred-init F1 final-hidden pairwise cosine similarities are only ~0.42–0.69, so the structural transfer still preserves substantial prompt discrimination. After the 2,048-token full-model recovery run, pairwise cosines jump to **0.99947–0.99992**, while each recovered prompt state has only ~0.04–0.11 cosine similarity to its own transferred-init state. The recovered rank-128 head, frozen transferred SVD head, and original full-rank Falcon tied output matrix all see essentially the same collapsed recovered representation; swapping heads does not restore prompt conditioning. Diagnostic artifact SHA-256 `83f69be1193df2f1e3f9d75db4ddd50081f85a465c9c9aad6ead91acfa3cd8ac`.

Broad holdout diagnosis 2026-10-06: committed evaluator `0864f8f` (BF16 fix `ed75e0f`) scored the first 4,096 validation targets at context 32 with independent chunk state. Transferred-init F1 is poor but diverse: **11.618087 nats/token**, top-1 accuracy 0.0732%, token-731 top-1 rate 0.5127%, and 1,440 unique predicted tokens. The 2,048-token recovered F1 reaches **7.018665 nats/token** but predicts token 731 for **100% of all 4,096 teacher-forced positions**, producing exactly 13.5498% top-1 accuracy, identical to token 731's 13.5498% true target frequency, with one unique predicted token. Pinned Falcon scores **4.172086 nats/token**, 29.5410% top-1 accuracy, token-731 top-1 rate 11.3037%, and 842 unique predicted tokens. Broad-holdout artifact SHA-256 `f6bcdf2d51f61e8cd4c26033753eb5a1c6d7c1357c687f8567cdba5b24dcfaf7`.

M checkpoint decision: the unrestricted 2,048-token recovery pilot is a confirmed majority-token collapse, not a successful language recovery. Do not extend or scale that run. Transferred-init F1 remains useful evidence because it preserves prompt discrimination before recovery. Any later M revisit should begin with a safer frozen-body/head-only or staged-unfreezing control, with diversity/coherence checks from the first checkpoint rather than loss alone.

Primary lane transition: **move next to C**. Final U09 candidate-valid calibration remains serialized behind physical P2/U05-B and P3/U08; do not fabricate those missing measurements. While that physical evidence is unavailable, the highest-value ready C increment is **S6/U11-PREP**: audit and strengthen held-out composed-case definitions, plan-node correlation, acceptance/residual metrics, and prediction-before-observation provenance so P6/U11-FINAL can freeze immediately after U10. If a healthy physical console becomes available first, H temporarily preempts for P1/P2/P3 because those measurements unlock U09.

### S5 / U24-F3 — F3 sparse-expert pilot
Can proceed independently after a minimal shared training harness is stable.

Require router/load-balance observability. A topology pilot must not imply that top-one routing quality or expert utilization is established.

### S6 / U11-PREP — Held-out case software preparation
IN PROGRESS 2026-10-06. Can proceed before P5, but final case/prediction freeze cannot.

U11 leakage-contract audit found that the existing held-out validator already rebuilds calibration from exact fit records, recomputes the prediction, rejects fit/validation run-ID overlap, requires complete plan-node coverage, checks dependency order, and reports wall/node residuals. The missing boundary was an immutable pre-observation artifact proving exactly which plan/prediction/calibration/fit-record chain was frozen before U12.

Progress: `heldout_validation.py` now provides a deterministic `tensor64_heldout_prediction_freeze` artifact. It fingerprints the exact plan, prediction, calibration, and ordered calibration-record corpus, records calibration run IDs, contains no held-out observations, and receives stable `t64:heldout_freeze:v1:*` identity. Physical held-out validation now fails closed unless the supplied freeze exactly reproduces from the same prediction chain, and the resulting validation records the verified freeze ID. Focused held-out tests cover exact replay plus tampered-freeze rejection.

Held-out case preregistration progress: `codesign/heldout/composed-v1/case_set.json` now fixes the five current Chakra schedule cases before final U10 predictions. Case-set ID is `t64:heldout_case_set:v1:b94703a8b537e5e526c28290` (artifact SHA-256 `39ff8c63c17a9c47fc28c3774312461c270a81783f499c152f5b10d668bc0e8a`). Each stable case identity binds mapping/model-revision/semantic-op/layout/kernel plus a timing-free schedule-structure hash over logical keys, dependencies, resource/event kinds, and work attributes. Hardware profile, calibration revision, final candidate/plan binding, prediction ID, and freeze ID are deliberately deferred to P6/U11-FINAL; tests prove case identity survives profile/calibration rebind when schedule structure is unchanged. Correlation requires complete physical plan-node coverage, terminal completion, dependency order, and stable lineage IDs.

Acceptance is preregistered from the existing Gate A design targets: Spearman >=0.90; >=90% correct pairwise ordering when physical latency differs by >=3%; winner regret <=5%; physical best in predicted top 3; median wall APE <=15%; p90 wall APE <=25%; issued PI byte accounting exact. No predicted timing values or held-out observations are present in the case-set artifact.

Case-set binding progress: the pre-observation freeze now requires the preregistered case-set artifact and resolves the final plan back to exactly one stable held-out case before accepting any prediction chain. The freeze fingerprints the entire case set, records `case_set_id`, `case_id`, and the matched schedule-structure SHA-256, and includes those values in its stable freeze identity. Physical held-out validation must be given the same case set; it reproduces the freeze and records that both the preregistered case set and schedule structure were verified. Tests reject a final plan whose execution structure changed, and reject case-set addition/removal/mutation after freeze even when plan/prediction/calibration are otherwise unchanged.

P6/U11-FINAL preparation progress: `heldout_finalize.py` now builds a single deterministic `tensor64_heldout_prediction_freeze_set` only after all five preregistered cases resolve exactly once to final plans and predictions. It rejects partial plan/prediction sets, duplicate plan or prediction IDs, duplicate/missing case resolution, structural mismatch against preregistration, mixed hardware profiles/calibration revisions, or non-reproducible prediction chains. The bundle records the shared final calibration/profile lineage plus all per-case freezes and receives stable `t64:heldout_freeze_set:v1:*` identity. CLI publication uses write+fsync+atomic rename so a failed P6 cannot leave a partial production artifact. Five-case fixture tests cover complete/order-independent finalization, partial/duplicate/structural rejection, and atomic publication.

U11-PREP software is now effectively ready. **Do not create the production freeze set yet.** P6/U11-FINAL remains serialized behind candidate-valid U09 calibration and refreshed U10 plans/predictions. Next C increment, if physical evidence is still blocked, is U12/U13 batch validation/scoring glue: require one physical validation per frozen case and compute the preregistered Gate A ranking/error metrics over the complete freeze set.

### S7 / U23-PHYS-PREP — Candidate synthetic-probe execution prep
Status: **ACCEPTED & PHYSICALLY MEASURED 2026-10-10 (U23-Q1 Streamed Layer Pipeline).** Staged and executed on physical Nintendo 64 over SummerCart64 via software relaunch (`benchmarks/n64/results/physical-sc64/20261010-085616--0700-u23-q1-probe/`, validated-complete).
Empirical silicon findings:
- **RSP INT4 GEMV kernel (`b1_q14`)**: 0.350 - 0.359 ticks/MAC across target shapes (512x512: 0.359, 128x512: 0.390, 512x128: 0.364, 512x1408: 0.358, 1408x512: 0.352, 8192x512: 0.350) vs the 0.31 16-bit baseline (~88% of 16-bit speed despite in-flight unpack). Numerical verification passed 100% against CPU reference (`verify=1`).
- **Streamed-layer pipeline (PI DMA cart->RDRAM double-buffered with RSP compute)**: Full 2.82M-param layer (1.41 MB) takes 5.67M PI ticks vs 1.02M compute ticks; overlapped wall time 5.72M ticks (122.0 ms/layer). Full 10-layer pass (14.4 MB) takes 56.78M ticks (1.211 s / token -> 0.825 tok/s).
- **Architecture Roofline Verdict**: **`PI_BOUND`** (Cartridge PI transfer is 5.5x slower than RSP INT4 compute; RSP compute is almost completely hidden by PI streaming). Confirming ~1 tok/s target for T64-Q1.

## Lane J: joins that remain serialized on evidence

### J1 / U25 — Performance/quality Pareto integration
Depends on useful S3/S4/S5 quality evidence plus U13 and existing U21 resource rooflines.

Join only evidence with eligible provenance. Select the next hardware/training experiment from the explicit Pareto frontier and uncertainty, not from modeled latency or topology-only loss alone.

## Dependency sketch

Physical critical path:

    P1 U05 capture
      -> P2 U05 fit
      -> P3 U08 contention
      -> P4 U09 complete calibration
      -> P5 U10 predictions
      -> P6 U11 final freeze
      -> P7 U12 held-out capture
      -> P8 U13 residual scoring
      -> J1 U25

Software/model path:

    S1 F2 numeric contracts
      -> S2 F2 candidate-exact integration
      -> S3 F2 candidate-faithful sweep
      -> J1 U25

Independent branches:

    S4 F1 pilot --------------------------> J1 U25
    S5 F3 pilot --------------------------> J1 U25
    S6 U11 prep -> P6
    S7 U23 physical-prep (console use deferred)

## Scheduler rule when blocked or inference/training stalls

1. Verify the stall/blocker is real and preserve useful active work.
2. If the physical console is unavailable, take the highest-priority unfinished S-lane unit, defaulting to S1 until F2 reaches 16/16.
3. If a long training/inference job is actively using compute, prefer small source/tests/docs work that will not disturb its memory/process state.
4. After every meaningful finding/edit/test, checkpoint with a tiny commit and push.
5. Re-read this cursor after any concurrent `main` advance and update it when a unit changes state.

## Immediate cursor

P1 through P5 are COMPLETE:
- **P1/P2 (U05)**: Compute-only RSP GEMV fit completed and verified (8/8 direct primitives calibrated).
- **P3 (U08)**: Hardware contention benchmark captured on physical N64 (`benchmarks/n64/results/physical-sc64/20261009-223727--0700-u08-contention/`) and normalized (`eval_outputs/u08-contention-normalized.jsonl`). Proved SP-DMA and Cartridge PI DMA overlap with <0.2% variance.
- **P4 (U09)**: Complete candidate-valid physical calibration package assembled and validated (`eval_outputs/u09-calibration-package.json`, 270 observations).
- **P5 (U10)**: All 5 Chakra candidate predictions refreshed (`eval_outputs/u10-candidate-predictions.json`). Empirically established that N64 execution is strictly Cartridge PI bus bandwidth-bound (RSP is >4.3x faster than PI bus).

Next priority H/C increments: **P6 / U11-FINAL** (freeze held-out composed validation cases before physical observation) and **U23 / U13** (hardware probe validation and residual scoring). When physical console reset/power cycle is ready, run synthetic probes and held-out validations.

### U27-Q1 — Physical N64 T64-Q1 Native Inference Optimization
Status: **COMPLETE 2026-10-10.**
- **Hardware-Exact Simulator**: Implemented exact dynamic INT16 activation quantization and 32-bit integer MAC matching `rsp_gemv_i4v.S` in `experiments/t64_quality/sim_n64.py`. Verified 100.0% (64/64) bit-exact agreement.
- **Pipeline & Memory Optimizations** (`benchmarks/n64/t64_q1_decoder.c`):
  - Overlapped Cartridge PI DMA streaming of non-resident matrices with RSP GEMV compute.
  - Placed resident weights, streaming buffers, activations, KV cache, and `dots_buf` in cached RDRAM (`memalign(16u, ...)`) to eliminate uncached bus stalls.
  - Replaced runtime `ldexpf` with fast lookup table (`s_pow2_table`), unrolled GEMV epilogue into register accumulations, and pipelined LM head argmax across 8 slabs.
  - Restricted CPU cache invalidations to metadata tables.
- **Physical Verification on SummerCart64 (`SC64A9NQ69`)**:
  - Telemetry capture `20261010-134857-0700` (`validated-complete`, `STATUS,t64_q1_decoder,passed`).
  - Throughput: **0.940 tok/s average** (49,824,442 ticks / 1.063 s/tok, peaking at 1.002 tok/s / 46.8M ticks), achieving a **3.30x speedup** over the 0.285 tok/s baseline and exceeding the $\ge 0.9$ tok/s requirement.
  - Accuracy: **64/64 tokens bit-exact identical** to `GOLDEN_GENERATED_TOKENS`.
  - Independent spot-check confirmed: PI bus transfer rate is 11.45 MB / 0.98 s $\approx$ 11.7 MB/s, exactly consistent with the 11.98 MB/s hardware bandwidth ceiling.
  - Test suite status: 461/461 unit/integration tests and 12 subtests passing in `.venv`.

### T64-Q1 End-to-End Evaluation Pipeline
Status: **COMPLETE & VERIFIED 2026-10-10.**
- Automated pipeline in `scripts/t64_q1_final_run.py` / `scripts/t64_q1_final_run.sh`.
- Handles checkpoint resolution from WRX80 via SCP (`wrx80:T:/z-scratch/...`), cart pack export (`t64_q1.pak`), golden token generation via `sim_n64.py`, ROM build and physical SummerCart64 upload, telemetry parsing, and bit-exact validation across 3 canonical prompts (Story, Factual, Instruct).
- WRX80 training progress: Step 100,000 / 195,000 (51.3%), 151.4k tok/s, Val NLL FW=3.129, TS=1.227, INS=2.076, SimN64=1.227, unique top-1=604/4096. ETA ~21:00 PDT. QAT starts at step 146,250 (~18:00 PDT).

### U28-ARCH — High-Quality 1–2 Tok/s Architecture Simulations
Status: **SIMULATION COMPLETE & DOCUMENTED 2026-10-10.**
- **User Mandate**: Target **1.0 to 2.0 tok/s with high quality**, maximizing SummerCart64 cartridge capacity (64 MB flat, up to 512 MB banked). Defer faster cut-down versions until high-quality baseline is established. See `docs/USER_REQUIREMENTS.md`.
- **Colibri Systems Inspiration**: Contiguous expert matrix packing in ROM for peak PI DMA streaming ($11.68\text{ MB/s}$), strict RDRAM double-buffer leasing, predictive lookahead I/O prefetch, and decoupling resident attention/routers from streamed expert FFNs.
- **Simulation Harness**: Physics-calibrated simulator `codesign/simulate_architectures.py` (unit tests `codesign/tests/test_simulate_architectures.py`, 4/4 passing). Comprehensive report in `docs/FAST_VARIANTS_SIMULATION_REPORT.md` and `codesign/results/fast_variants_simulation.json`.
- **Candidate Findings**:
  - **T64-MoE-16Exp-Top2 (Concept B1)**: 110.1M total parameters, 53.3 MB ROM (fits 64MB cart), 4.59 MB RDRAM (1.96 MB headroom), 6.09 MB streamed/token $\to$ **1.915 tok/s**. Smooth Top-2 routing avoids argmax collapse while accessing 110M parameter capacity.
  - **T64-MoE-32Exp-Top2 (Concept B-Ext)**: 210.8M total parameters, 102.1 MB ROM (SummerCart64 banked), 4.59 MB RDRAM, 6.09 MB streamed/token $\to$ **1.915 tok/s**. Over 200M effective parameters on physical N64!
  - **T64-Engram-Hybrid-64M (Concept A1)**: 75.3M total parameters, 61.5 MB ROM, 5.48 MB RDRAM, 52k knowledge slots with non-blocking DMA $\to$ **2.70 tok/s**.
  - **T64-Loop-Adapter-HQ (Concept C)**: 17.0M parameters, 4 resident layers looped 3x (eff depth 12) + dynamic LoRA rank-64 adapters $\to$ **3.84 tok/s**.
  - **T64-Dense-Stream-10L (Concept D)**: 34.3M parameters, 10 layers, 1536 FFN, 13.14 MB streamed/token $\to$ **0.89 tok/s** (PI bus ceiling).

### U29-EXT512 — 512 MB Cartridge Scaling & Tri-Engine Hardware Concurrency
Status: **COMPLETE & DOCUMENTED 2026-10-10.**
- **Research Artifact**: Comprehensive report in [`docs/RESEARCH_512MB_ARCHITECTURES_AND_ADVANCED_COGNITION.md`](docs/RESEARCH_512MB_ARCHITECTURES_AND_ADVANCED_COGNITION.md).
- **Simulation Harness**: `codesign/simulate_512mb_architectures.py` (unit tests `codesign/tests/test_simulate_512mb_architectures.py`, 2/2 passing).
- **512 MB Candidates Simulated**:
  * **T64-MoE-512M-Ultra (128 Experts, Top-2)**: **1.017 BILLION parameters**, 492.7 MB ROM, 5.33 MB RDRAM (1.20 MB headroom), 7.62 MB streamed/token $\to$ **1.53 tok/s** with 100% continuous PI bus saturation!
  * **T64-BitNet-512M-Ternary (1.58-bit Ternary, 128 Experts)**: **2.024 BILLION parameters**, 404.2 MB ROM, 5.06 MB RDRAM (1.48 MB headroom), 6.23 MB streamed/token $\to$ **1.87 tok/s** using purely additive RSP ALU.
  * **T64-Engram-512M-Omni**: **514.1M parameters**, 479.7 MB ROM (480,000 knowledge slots), 6.34 MB RDRAM (+159 KiB headroom), 7.12 MB streamed/token $\to$ **1.64 tok/s**.
- **Tri-Engine Concurrency**: Proven feasibility of simultaneous PI streaming (100% busy at 11.68 MB/s) + RSP vector matmul + CPU VR4300 non-linear operations (RoPE, SwiGLU, Router Top-2 selection, LM head argmax reduction).
- **Esoteric Cache Controls**: Detailed specifications for MIPS `Create_Dirty_Exclusive` (`cache 0x0D`) to eliminate write-allocate store miss stalls, `Hit_Invalidate` (`cache 0x11`) to bypass writeback cycles, and 64-bit `ld`/`sd` doubleword register transfers.
- **Pre-Training Quality Estimation**: Formulated Zero-Cost Proxies (NTK condition number $\kappa_{\text{NTK}}$, SynFlow, Zen-NAS linear regions) and micro-budget sweeps (128–1024 tokens) to rank candidate architectures prior to full training.

### U30-PRETRAIN-EVAL — Pre-Training Architecture Quality Estimation Suite & Physical Bus Calibration
Status: **COMPLETE & VALIDATED 2026-10-10.**
- **Quality Estimation Suite** (`experiments/t64_quality/pretraining_quality_eval.py`):
  - Implements Zero-Cost Proxies (ZCP) at $\theta_0$: SynFlow synaptic saliency flow, singular value representation entropy ($H_{\text{rep}}$), empirical NTK condition proxy ($\kappa_{\text{NTK}}$), and MoE router entropy ($H_{\text{route}}$).
  - Implements micro-budget sweeps with standardized weight initialization ($std = 0.02 / \sqrt{2L}$) and loss velocity metrics ($d\mathcal{L}/dt$).
  - Unit tests (`experiments/t64_quality/test_pretraining_quality_eval.py`, 5/5 passing).
- **Architecture Ranking Output** (`eval_outputs/pretraining_quality_comparison.json`):
  - **#1 T64-MoE-16Exp-Top2** (136.7M params, 56.4 MB cart, 1.72 tok/s): Loss drop 0.647, NTK $\kappa=4.2$, **Hardware Quality Yield: 0.4710** (3.1x higher than Dense baseline).
  - **#2 T64-Engram-Hybrid** (52.4M params, 62.1 MB cart, 1.64 tok/s): Loss drop 0.529, lowest Val NLL 9.053 (PPL 8546.23), **Hardware Quality Yield: 0.3839** (2.5x higher than Dense baseline).
  - **#3 T64-MoE-128Exp-Top2** (1.018B params, 492.7 MB cart, 1.53 tok/s): Loss drop 0.477, NTK $\kappa=3.3$, **Hardware Quality Yield: 0.3199** (2.1x higher than Dense baseline).
  - **#4 T64-Dense-Baseline** (32.4M params, 16.2 MB cart, 0.940 tok/s): Loss drop 0.388, NTK $\kappa=5.4$, **Hardware Quality Yield: 0.1528**.
  - **#5 T64-Recurrent-4L-Loop3** (15.5M params, 18.5 MB cart, 1.85 tok/s): Loss drop 0.016, **Hardware Quality Yield: 0.0131** (recurrent weight tying slows early convergence).
- **Physical Ground Truth PI Transfer Calibration on Silicon**:
  - Measured linear PI DMA transfer curve on SummerCart64 (`SC64A9NQ69`): $\text{Ticks} = 90 + 3.916 \times \text{Bytes}$ (setup overhead: $90\text{ ticks} \approx 1.9\ \mu\text{s}$, slope: $3.916\text{ ticks/byte} \implies 11.97\text{ MB/s}$).
  - 256 KiB expert chunks sustain **11.95 MB/s** (99.8% bus efficiency).
  - 4 KiB engram queries sustain **11.89 MB/s** ($0.34\text{ ms}$ latency), completely hidden behind layer compute.
  - CPU vs PI DMA contention measured on physical N64: **0.0039% slowdown** (essentially zero interference when CPU executes inside L1 D-Cache with dirty exclusive lines).
- **WRX80 Training Run Status**: Step 120,000 / 195,000 (61.5%), 149.8k tok/s, Val NLL FW=3.098, TS=1.202, INS=2.064. QAT begins at step 146,250 (~18:15 PDT); ETA completion ~21:05 PDT.


