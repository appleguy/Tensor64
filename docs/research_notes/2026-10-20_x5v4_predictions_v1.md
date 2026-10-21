# X5 v4 held-out console run: FROZEN predictions v1 (2026-10-20 21:5x PDT, t64-codesign)

Frozen before any X5 v4 console session (no X5 v4 ROM has run on hardware or an emulator; build receipt
`2026-10-20_heldout_x5_v4_build_receipt_v1.md`, ROMs F1024 `68822549...`, F1344 `ce0bf792...`). Scoring: a point is a HIT if
the measured median of 3 sessions lies inside its 80% interval. Binary items are scored as stated. Nothing below is measured.

## Basis and labels

- **ANALYTIC phase model** `codesign/tools/x5v4_phase_model_v1.py` (output `2026-10-20_x5v4_phase_model_output_v1.json`):
  a hand schedule model of the 3-slot ring (load k -> slot k%3, overwrite after load k-3's last pass, ISR re-issue,
  127 untimed prefill steps without head + 1 timed token with head), SD policies coded from `x5v4_main.c`.
  Fitted **in-sample** to W7 ROM B v3 `p5_ring_irq` (MEASURED-PHYS, capture `20261020-121858_bv3_s1`): token 469.97 ms;
  model waits for L0..L5 0/0/0/9.33/0/18.14 vs measured 0/0/0/9.64/19.09. The fit needs ~24.9 ms of untimed work between
  prefill steps (the PI's head start at the timed token); its cause is not identified, so the SD-case points carry
  model-structure error and the intervals below are wider than the model's own range.
- **Structural reading from the fit** (ANALYTIC, testable with the v4 trace): with 3 slots the timed token's critical path is
  embed + layer-passes 0-2 on the CPU -> load L3 (slot-gated, it waits for pass 2 to end) -> L4 -> L5 back to back on the PI ->
  passes 9-11 + head on the CPU. Any CPU time added before pass 2 ends (quiesce wait, SD job, Engram stand-in) lands on
  the token nearly 1:1, even though the token shows ~28 ms of fence waits.
- **SD read cost** MEASURED-PHYS `2026-10-19_sd_tail_probe_physical_results_v1.md`: 8 reads with PI before = 7.11 ms p50,
  single read 0.889 ms p50. Model uses 7.2 ms per job (range 7.1-7.6).
- **Engram stand-in** ANALYTIC: 512x512 INT4 GEMV = 262,144 MACs at 120.7 MMAC/s = 2.2 ms + dequant/quantize/submit
  ~0.8 ms -> 3.0 ms (range 2-5).
- **SIM v2.3 reference** (`codesign/results/g2_wave_sim_v1/predictions.json`, ledger 134808d; configuration mismatch: the SIM
  rows use the polled ring and the real Engram compute, not P5 and the stand-in): Engram-on-SD cost in the ring regime
  +26.2 ms (COMBOnoC4 568.2 - x5g3 ring 542.0); C4 (F1344) +104.0 ms in the ring regime. Scored as deltas only.

## Per-case predictions (ms per decoded token, median of 3 sessions; 80% intervals)

| ROM | case | point | 80% interval | label / basis |
|---|---|---:|---|---|
| F1024 | `p5_notrace` | 470.0 | [469.3, 471.5] | ANALYTIC = W7 v3 p5 469.97 (MEASURED-PHYS); v4 adds only the `sd_hold` test and NULL hook tests |
| F1024 | `p5` (traced) | 470.7 | [469.5, 473.5] | p5_notrace + trace overhead |
| F1024 | `ring_cr` (traced) | 493.5 | [492.3, 497.0] | W7 v3 control 492.76 (MEASURED-PHYS) + trace overhead |
| F1024 | `p5_sd8_tokstart` | 507 | [490, 525] | ANALYTIC model 507.4 (model range 506.3-511.0) |
| F1024 | `p5_sd8_deferred` | 486 | [476, 500] | ANALYTIC model 486.0 (model range 485.9-486.4) |
| F1024 | `p5_sd8_async` | stub | - | `ERROR,X5V4_ASYNC_STUB` exactly as designed, no timing |
| F1344 | `p5` (traced) | 571 | [560, 592] | ANALYTIC model 570.7: PI-bound, 6 x 93.46 ms loads + head - head start |
| F1344 | `p5_sd8_tokstart` | 606 | [585, 630] | ANALYTIC model 606.4 (model range 600.8-614.5) |
| F1344 | `p5_sd8_deferred` | 578 | [568, 595] | ANALYTIC model 577.9 (model range 577.8-579.5) |
| F1344 | `p5_sd8_async` | stub | - | as F1024 |

## Derived quantities

| quantity | point | 80% interval | label |
|---|---:|---|---|
| `trace_overhead_ms` (F1024 p5 - p5_notrace) | 0.7 | [0.0, 2.5] | ANALYTIC (~2,000 events x ~0.6 us, about half on the critical path); P(< 0.5 ms target) = 0.4 |
| F1024 tokstart - p5 | +37 | [+15, +55] | ANALYTIC; SIM v2.3 reference +26.2 |
| F1024 deferred - p5 | +16 | [+8, +30] | ANALYTIC; SIM v2.3 reference +26.2 |
| F1344 p5 - F1024 p5 | +100 | [+88, +120] | ANALYTIC 100.7; SIM v2.3 reference +104.0 |
| SD job per token (`job_ticks`) | 7.2 ms | [7.0, 7.8] | MEASURED-PHYS basis (sd_tail_probe) |
| SD read p50 within the job | 0.89 ms | [0.86, 0.95] | MEASURED-PHYS basis |
| tokstart `sd_pi_wait` (quiesce wait at token start), F1024 | 27 ms | [5, 60] | ANALYTIC (model 27.5) |
| tokstart `sd_pi_wait`, F1344 | 46 ms | [10, 85] | ANALYTIC (model 46.1) |
| deferred `sd_pi_wait`, F1024 / F1344 | 0 / 5 ms | [0, 10] / [0, 25] | ANALYTIC (model 0.0 / 4.8) |
| Engram stand-in (`engram_ticks`) | 3.0 ms | [2.0, 5.0] | ANALYTIC |
| RDRAM high-water F1024 (p5 cases) | 6,810,000 B | [6,550,000, 7,150,000] | ANALYTIC: W7 v3 p5 6,595,680 (MEASURED-PHYS) + Engram matrix 132,096 + trace 73,728 + SD buffers |
| RDRAM high-water F1344 minus F1024 (same case) | +743,040 B | [+735,000, +760,000] | ANALYTIC: 3 slots x 247,680 B larger layer |

## Binary predictions (probability)

- Deferred never finds an idle-PI poll point before layer-pass 1, so `deadline_hits` = 1 on the decoded token, both widths:
  P = 0.85 (the pass-0 fence loop does not spin because L0 is already loaded at token start; the job then runs at the
  pass-1 deadline).
- deferred < tokstart for both widths: P = 0.85.
- Every non-stub case of both ROMs passes the strict verifier (oracle token, invariants, zero dropped events) in the first
  session: P = 0.75 (the SD, Engram and trace code paths are untested on hardware). All 3 sessions of both ROMs pass: P = 0.65.
- RDRAM high-water under the per-width limit in every case (7,597,480 / 8,357,228 B): P = 0.95.
- Session spread (max - min over 3 sessions) <= 0.5 ms for non-SD cases: P = 0.85; SD cases <= 2.0 ms: P = 0.7.
- The trace shows L3 issued at the end of layer-pass 2 (slot-gated, PI idle before it) in F1024 `p5`: P = 0.7.

## What it would change

- If tokstart and deferred land near their points, the SD lookup costs 16-37 ms per token in this decoder, not the 7.1 ms
  bus time, because the 3-slot ring couples CPU delay into the PI chain; the fix is placement (run the job inside the
  pass-0 to pass-2 window while the PI is idle, or give the job a 4th slot's slack), not a faster SD read.
- F1344 p5 near 571 ms keeps COMBO_C4 inside 667 ms with the SD job (deferred ~578) before the real Engram compute.
- A miss on F1024 `p5` or `p5_notrace` would mean the v4 changes (or trace) changed the baseline, and every SD delta is
  re-based on the measured v4 `p5`.
