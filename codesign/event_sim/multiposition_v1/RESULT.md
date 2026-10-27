# Tick multi-position and resident-loop pricing result

## What changed

Added the opt-in `codesign.event_sim.multi_position_v1` sidecar. It prices a shared-weight batch of M target positions, exposes per-position conditional acceptance probabilities, calculates accepted-output efficiency, records the pre-registered 1–16 reference sweep, and separates cartridge residency from repeated RDRAM-to-DMEM traffic and RSP work. Its optional `--tick-loop-sweep` runs the existing read-only Tick event engine for the A2 MoE plus SD8 stand-in shape at loop counts 1–4 with a rank-128 16K head transform.

The existing `predict.py` front door, calibrations, frozen files, and held-out registry are unchanged. New values retain `MEASURED-PHYS`, `SIM-TICK / EXTRAPOLATED`, or `ANALYTIC` labels at their source; no whole-token wall time is inferred from RSP busy ticks.

## Evidence and source locators

- The physical 512x512 base and batch-k slope envelope come from `docs/research_notes/2026-10-19_probe_rom1a_physical_results_v1.md:22,32-38`. The 120.662 MMAC/s trunk rate and 121.866 MMAC/s head rate are in `docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md:8,18` and `docs/research_notes/2026-10-20_vocab_cost_n64_v1.md:10-11`.
- Existing calibrated transforms remain opt-in at `codesign/event_sim/capacity.py:108-115`; the output-head scaling precedent is `codesign/event_sim/vocab_whatif.py:152-184`. The structural loop generator's current repeated-pass rule is `codesign/event_sim/shape_generator.py:48-60`.
- The study's route parameter and missing-event table is `/Volumes/NVM/AI_Agent_Runtime/state/t64-lanes/multi-position-study/RESULT.md:57-66`; it provides a modeling checklist, not durations.

## Preregistered inputs

Before running a new Tick calculation or test, commit `docs/research_notes/tick_multi_position_preregister_v1.md` at `b6e4367d`. It records all M=1–16 point/band forecasts, the fixed G5×L2 MoE+Engram geometry and 16K rank-128 head, R=1–4 arithmetic work, an acceptance formula, explicit omissions, and falsifiers. The study `RESULT.md` was later found at `/Volumes/NVM/AI_Agent_Runtime/state/t64-lanes/multi-position-study/RESULT.md`; its route-specific Tick input and missing-event lists are appended to that note as a post-run amendment. No numerical forecast changed.

## Verification

The opt-in A2 loop sweep completed from existing SHA-verified P1/P2 calibrations. Its router anchor is regenerated per loop shape; the first attempt reused the R=2 ordinal and stopped before token 4 (`ResimError: expected four full tokens`). The corrected sweep derives P1/P2 router anchors after each shape is generated.

| R | SIM-TICK wall ms/token | RSP busy ms/token | RSP busy ticks/token | PI busy ms/token | SD busy ms/token |
|---:|---:|---:|---:|---:|---:|
| 1 | 982.477 | 242.885 | 11,385,230 | 933.292 | 7.401 |
| 2 | 947.242 | 457.117 | 21,427,346 | 933.281 | 7.401 |
| 3 | 1,286.866 | 671.349 | 31,469,463 | 933.104 | 7.401 |
| 4 | 1,675.838 | 885.580 | 41,511,579 | 933.104 | 7.401 |

All four rows are **SIM-TICK / EXTRAPOLATED**. R=1 is slower than R=2 in this run even though it has less RSP work; the calibrated PI schedule and resource overlap affect wall time, so the RSP-work table is not a whole-token ordering oracle. Each added loop increases modeled RSP busy time by about 10.042 million CP0 ticks, within the preregistered analytical rate band. That agreement is an internal model consistency check, not independent validation. The combination uses MoE A2 plus an eight-sector SD timing stand-in and the opt-in rank-128 16K output-head transform. The separate 272-byte input row and CPU decode are excluded; real Engram timing is absent.

Focused tests: **10 passed** in `test_multi_position_v1.py`. Full event_sim regression: **304 passed, 2 skipped, 36 subtests passed in 164.28s**. All seven SHA entries in `codesign/event_sim/frozen/SHA256SUMS` verified; `heldout_registry.json` and the frozen directory had no diff. No physical console, GPU, or paid service was used by this lane. The module's Tick sweep reads existing SHA-verified C calibrations only and writes to stdout; it does not modify frozen outputs or registry entries.

## Limits and open evidence

- The M>1 cost transfers the 32×64 and 512×512 resident-tile marginal slopes to a whole-layer shared-weight pass. Existing full-case batch-k cases are command-overhead dominated; no production-shaped M>1 verifier has passed the serial oracle.
- Acceptance probabilities are inputs, not Tensor64 measurements; no quality or output-rate claim is made.
- The loop sweep uses the validated A2 MoE event calibration with SD8 stand-in timing plus rank-128 head scaling. Real Engram+MoE timing, exact target Engram schedule, attention softmax, PI short reads, SP-DMA service time, quality, and physical memory high-water remain unmodeled or unknown.
- The loop MAC table is ANALYTIC work converted using physical throughput anchors. It is not a whole-token latency prediction or a trained-model quality comparison.

## Champion multi-position IO correction and regression

The opt-in `--champion-io-sweep` now prices the Champion's per-pass PI/SD terms alongside the earlier RSP/acceptance and one-factor loop screens. For M verified positions it uses `W_s + W_h + Σ_l B×|∪_m S[m,l]| + M×272 B + B_reload(M)` when expert banks can be regrouped; without regroup/reuse it charges `Σ_mΣ_l B×|S[m,l]|` instead. Champion constants are `W_s=8,751,360 B`, streamed one-pass rank-128 head `W_h=1,089,792 B` (zero steady PI bytes when resident), 10 routed layers, 10 top-1 experts/layer, and `B=495,360 B` per expert/layer. When route IDs are absent, expected union size is explicitly ANALYTIC under independent uniform top-1 routes; no Champion route trace is available.

Engram-v2 is priced separately at `8M` random 512-byte sectors (`4,096M B`) per verifier pass. The service extrapolation multiplies one existing 346,900-COUNT-tick SD8 stand-in job by M; it is not eight calibrated sector events or real Engram-v2 timing. The PI comparison divides bytes by the declared physical pipeline-rate assumption; there is no calibrated M-position PI/SD Tick event or whole-token wall prediction. Crossover and residency qualifications are in the lane result at `/Volumes/NVM/AI_Agent_Runtime/state/t64-lanes/night-20261027/tick-multipos/RESULT.md`.

Added route-union, no-regroup, per-position SD, resident-head, expected-union and crossover coverage to `test_multi_position_v1.py`. Focused sidecar tests: **17 passed**. The first full `event_sim` run had one failure in `test_isolated_temp_copy_csv_determinism_and_git_status`, whose before/after Git-status assertion observed a change; the isolated test then passed, and a second full run completed **311 passed, 2 skipped, 36 subtests passed** in 150.03 s. This preserves the intermittent status-observation result rather than hiding it. After the run, all seven entries in `codesign/event_sim/frozen/SHA256SUMS` verified and `git diff` showed no changes under `codesign/event_sim/frozen` or `codesign/event_sim_freezes`. No console or GPU was used.
