# SCO-296 tick calibration: reproduced, no justified code fix

**HOST diagnosis / SIM versus historical PHYS / UNCLEAN. Calibration remains
FAIL at 32.473182%.** The failure belongs to the opt-in instruction library in
`codesign/pipeline/`, which uses the parser in `codesign/event_sim/rsp_pipe.py`.
It is separate from the calibrated whole-token event predictor. This package
adds a minimal reproducer and diagnostic evidence only; no simulator, parameter,
capture, or immutable prediction was changed.

## Symptom → cause → evidence

| Link | Finding | Reproducible evidence |
|---|---|---|
| Symptom | `empty_tiles64_fixture0` predicts 2,832.75 Count ticks against one observed 4,195-tick sample: −1,362.25 ticks, −32.473182%, outside the frozen 2% limit. | `repro.py` recomputes the 3,330-instruction trace and its 3,777 RSP clocks from the unchanged source. The other four frozen points and scores also reproduce exactly. |
| Established model/comparison deficiency | A body-only issue estimate is scored against a wider CPU wall interval, with no calibrated observation model. | `codesign/pipeline/stopwatch_validation.py::build` publishes `r.cycles * 3/4`; launch/wait is a separate unmeasured prior with point 0 and range 0..4,096. `benchmarks/n64/rsp_stopwatch_probe/main.c:132` starts Count before `rsp_run_async`, waits through `rsp_wait`, then reads Count again. |
| Mechanism and limit | Instruction issue clocks omit CPU launch/register setup, wait-loop execution, completion observation and possible startup state. Their contribution is not identified by the score. | `codesign/pipeline/rsp.py::simulate_rsp` schedules RSP instructions only. The source crosswalk below confirms the wrapper boundary. A nominal 3/4 clock conversion does not make this a measured wall-time model. |
| Root-cause limit | The incomplete measurement boundary is proven. The physical source of the complete 1,362.25-tick residual is **not uniquely determined**. | No body-only counter, matched wrapper timing, independently varied startup state or repeated fixture-0 empty64 measurement exists in the original five-case score. A source-level instruction bug is not established. |

This is a reproduced calibration failure, not a reproduced software crash or a
numerical-kernel failure. Calling the entire residual “fixed launch overhead”
would exceed the evidence. A DMEM bank, hazard, or clock-ratio patch is equally
unsupported by this case.

## Minimal repro and verification

Run from the canonical Tensor64 root using the assigned existing environment:

```sh
env PYTHONDONTWRITEBYTECODE=1 \
  /Volumes/NVM/AI_Agent_Runtime/tensor64/eventsim-venv/bin/python \
  codesign/event_sim/diagnosis_sco296_v1/repro.py
```

**Expected exit 1.** This is the original 2% calibration criterion. The script
executes one existing source trace, simulates it, and compares its converted
cycles with the disclosed score. It verifies the source against its frozen
digest before execution. It needs no private capture, Git subprocess, hardware,
network or output directory. It works from another working directory too.

Two explicit diagnostic modes are available:

```sh
env PYTHONDONTWRITEBYTECODE=1 \
  /Volumes/NVM/AI_Agent_Runtime/tensor64/eventsim-venv/bin/python \
  codesign/event_sim/diagnosis_sco296_v1/repro.py --verify-diagnosis

env PYTHONDONTWRITEBYTECODE=1 \
  /Volumes/NVM/AI_Agent_Runtime/tensor64/eventsim-venv/bin/python \
  codesign/event_sim/diagnosis_sco296_v1/repro.py --verify-private-evidence
```

Both exit 0 when the diagnosis reproduces; **neither means calibration PASS**.
The first checks all five frozen cycle counts, instructions, dual issues,
stalls, signed errors and verdicts, plus the offset contradiction below.
The optional second invokes the existing read-only scorer, verifies its entire
result equals the preserved score, validates the original 108-row ordered
capture, and reproduces the diagnostic aggregates. It requires the historical
private capture, ROM and ELF artifacts already named by that scorer. All modes
read existing evidence without rewriting it. Python was 3.15.2 in this run.

## Why a universal offset is not a fix

For an additive correction `c`, each original case needs
`0.98 * observed - predicted <= c <= 1.02 * observed - predicted`.

| Original case | Required additive correction, Count ticks |
|---|---:|
| empty64 | 1,278.35 .. 1,446.15 |
| hoist64 | −571.25 .. 1,119.75 |

These intervals do not intersect. Across all five cases the lower endpoint is
1,278.35 and the upper endpoint 1,119.75. Consequently no single additive
correction can satisfy even the per-case bounds, irrespective of the aggregate
criterion. This is a post-hoc falsification of a proposed shortcut, not a fit.
The broad 0..4,096 prior contains the observed discrepancy but is unmeasured;
coverage by that prior cannot convert the original point-score FAIL to PASS.

## Additional disclosed-capture diagnosis

The original score selects fixture 0 only. A read-only diagnostic aggregation
of all four empty-control fixtures in the same validated historical capture
gives the following. This does not replace the selected score or create a new
holdout, replication, or calibration dataset.

| Tiles | SIM body ticks | PHYS median, n=4 | PHYS min..max | Median PHYS − SIM |
|---:|---:|---:|---:|---:|
| 64 | 2,832.75 | 3,660 | 3,637..4,195 | 827.25 |
| 256 | 11,328.75 | 11,945.5 | 11,945..12,015 | 616.75 |
| 1,024 | 45,312.75 | 45,994.5 | 45,930..46,024 | 681.75 |

The original 4,195 ticks are the first timing sample in the run. Later fixtures'
empty64 median is 3,644 ticks, 551 below it. That supports an order/startup-state
effect as a **hypothesis**, while a substantial residual remains afterward.
Fixture, order and machine state were not independently randomized; these are
not four repeat measurements of fixture 0. A universal per-tile penalty is also
not established by residuals of different magnitudes at these lengths.

The later four-mode launch-to-HALT result already disclosed on SCO-296 has
PHYS-minus-frozen-body residuals 87.25, 32.25, 33.25 and 22.25 ticks, again with
the first mode elevated. That is another single ordered capture of a different
ROM, not a transferable 1,362.25-tick correction or a new pass for this score.
Its raw measurements were not used to alter any prediction in this work.

## Source and artifact bindings

- Starting source revision: `d7c06493` on canonical main. The scored freeze is
  `d5c638da`; the frozen prediction digest starts `f265cbf6`.
- Immutable prediction: `docs/research_notes/2026-10-29_tick_pipeline_stopwatch_predictions_v1.json`.
  Preserved score: `docs/research_notes/2026-10-29_tick_pipeline_score_v1.json`.
  The score stores the full model/source/ROM/capture digests and provenance.
- Exact private capture: `/Volumes/NVM/Tensor64-Private/working/rsp_stopwatch_probe/run_20261024_1901/capture.log`,
  digest prefix `b0def501`. It remains private. `evidence.json` contains only
  derived diagnostic aggregates and the additive-offset calculation.
- Wrapper source: `benchmarks/n64/rsp_stopwatch_probe/main.c:122` loads IMEM and
  DMEM before timing; lines 132–136 bracket async launch and wait. No DMA is
  intentionally issued inside this microcode body.
- Pinned libdragon source cross-check:
  `/Volumes/NVM/n64-research/n64-reference/frameworks/libdragon/source/trunk-e356bf3f56f7/src/rsp.c:91`
  waits for DMEM DMA to complete; lines 152–168 program PC/status and poll HALT
  plus DMA-idle. This is source-derived boundary corroboration, not proof that
  this snapshot exactly matches the linked historical SDK or its timing.
- Existing source guidance: SGI RSP Guide, cover v1.1 / footer rev.1.0,
  pp.39–44; corpus `manuals/sgi/RSP_PROGRAMMERS_GUIDE_SOURCE_NOTES.md`.
  Vendor instruction rules do not price the CPU observation wrapper.
- Primary issue evidence: [SCO-296 (Calibrate the N64 pipeline simulator)](https://mac.local/SCO/issues/SCO-296),
  its calibration report and accepted ordered-capture comment. The original
  source audit is `docs/research_notes/2026-10-29_tick_pipeline_audit_v1.md`.

## Disposition and next seat

No production fix was made: the repro does not prove an instruction parser,
interlock, branch, bank or event-engine implementation wrong. Altering such a
rule or fitting an offset would tune disclosed data without identifying its
cause. The acceptance path for “no fix” is used: the default repro remains
red and documents the failure explicitly.

HOST checks: **75 passed** in the focused pipeline/parser/cache/SP-DMA/residual
suite; all five predictions and scores reproduce; private scorer equals its
saved result exactly. This adds no physical-console validation.

Next useful evidence would separate RSP body work from the CPU wrapper and
independently vary first-start versus warm state, with predictions frozen before
unseen results. It needs a separately scoped prospective experiment. No GPU,
SC64, N64, WRX80, new ROM, emulator run, provider send or external publication
occurred here. No new experiment or waiting lane was scheduled.

Residuals: observation costs uncalibrated; physical residual cause underidentified;
single-console historical capture UNREVIEWED; correlated ordered fixtures;
no independent clock/noise bounds; no CPU/PI/SP/RI arbitration or numerical
kernel correctness validation; no whole-token or clean-data claim.
