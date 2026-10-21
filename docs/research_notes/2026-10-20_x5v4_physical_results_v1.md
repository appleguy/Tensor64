# X5 v4 held-out console run (G2 combo: P5 ring + 8 SD reads/token + Engram stand-in): physical results v1 (2026-10-20, t64-codesign)

Evidence class: **MEASURED-PHYS** (physical N64 + Expansion Pak + SC64, under `sc64_session`) unless marked ANALYTIC or HYPOTHESIS.
Predictions frozen before the first session: `2026-10-20_x5v4_predictions_v1.md` at **705634f** (committed 21:11:03 PDT; the first
console session started 21:11:45; the file's header says "21:5x", a typo for 21:1x). Build receipt and review:
`2026-10-20_heldout_x5_v4_build_receipt_v1.md` (ROM F1024 `68822549...`, F1344 `ce0bf792...`, sources b526ab8 + aa3bf0d).
Scorer: `codesign/tools/score_x5v4_predictions_v1.py` (eb5c418; rules fixed in task 8edb6d6 before its first run; its test checks
every constant against the md at 705634f). Raw output: `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v4/captures/`.

## Sessions

Batches: 21:11:45 (`batch_20261020-211145.log`, stopped after session 1 F1024, see below) and 21:19:25-21:45:31 PDT
(`batch_20261020-211925_resume.log`, script = the receipt's "Exact HIL commands" + `--wait-lock 600`, stop on first failure, no retry).
Every session ran under `sc64_session` and parked the console on teardown (park ROM `019da4e5`); no reset was needed.

| Session | F1024 capture | F1344 capture | strict verifier |
|---|---|---|---|
| 1 | `20261020-211145_s1_f1024` | `20261020-211925_s1_f1344` | F1024: runner FAIL (false positive, below), offline PASS with 938fc74; F1344 PASS |
| 2 | `20261020-212343_s2_f1024` | `20261020-212928_s2_f1344` | PASS / PASS |
| 3 | `20261020-213532_s3_f1024` | `20261020-214115_s3_f1344` | PASS / PASS |

Each PASS includes the oracle token id + logits CRC, the trace invariants (<= 1 PI DMA in flight, no SD read during a DMA, no slot
overwrite before its owner's last pass, no pass before READY, Engram rows before layer-pass 1), zero dropped trace events, the USB
trace CRC-bound to the SRAM record, and the host Engram oracle CRC equal to the device scratch CRC on every SD case.

**Verifier false positive (session 1 F1024), fixed in 938fc74 before any later session.** The runner's strict check failed only
invariant 4 on `ring_cr` (the polled-ring control): "pass 0/2 began before load 762 was fenced/READY". In the polled ring the
previous step's poll completes, invalidates and marks load 762 READY *before* the token window, so the window holds no SLOT event
for it; its in-window fence (`FENCE_BEG/END 762`, 298 ticks) found it ready. Token id, logits CRC, Engram oracle and every other
invariant passed. 938fc74 accepts a load only when it has no in-window SLOT/PI event and its fence ended before the pass (test
covers the accepted and the still-rejected case). Session 1 F1024 was re-verified offline with 938fc74 (PASS); the runner's original
verdict is kept as `strict_runner_v1.json` in that capture. The batch stopped there under its stop-on-first-failure rule and resumed
with the remaining five sessions (`batch_*_resume.log`). Predictions were not touched.

## Score against the frozen predictions

| verdict | item | prediction | measured | residual | n |
|---|---|---|---|---:|---:|
| HIT | f1024 p5_notrace | 470.0 [469.3, 471.5] | 470.560 | +0.1% | 3 |
| HIT | f1024 p5 | 470.7 [469.5, 473.5] | 471.804 | +0.2% | 3 |
| HIT | f1024 ring_cr | 493.5 [492.3, 497.0] | 495.398 | +0.4% | 3 |
| MISS | f1024 p5_sd8_tokstart | 507.0 [490.0, 525.0] | 557.257 | +9.9% | 3 |
| MISS | f1024 p5_sd8_deferred | 486.0 [476.0, 500.0] | 522.071 | +7.4% | 3 |
| MISS | f1344 p5 | 571.0 [560.0, 592.0] | 556.179 | -2.6% | 3 |
| MISS | f1344 p5_sd8_tokstart | 606.0 [585.0, 630.0] | 658.385 | +8.6% | 3 |
| MISS | f1344 p5_sd8_deferred | 578.0 [568.0, 595.0] | 617.448 | +6.8% | 3 |
| HIT | f1024 p5_sd8_async | stub | stub, no timing |  | 3 |
| HIT | f1344 p5_sd8_async | stub | stub, no timing |  | 3 |
| HIT | trace_overhead_ms | 0.7 [0.0, 2.5] | 1.244 | +77.7% | 3 |
| MISS | f1024_tokstart_minus_p5 | 37.0 [15.0, 55.0] | 85.453 | +131.0% | 3 |
| MISS | f1024_deferred_minus_p5 | 16.0 [8.0, 30.0] | 50.267 | +214.2% | 3 |
| MISS | f1344_p5_minus_f1024_p5 | 100.0 [88.0, 120.0] | 84.375 | -15.6% | 3 |
| MISS | sd.job_ms (pooled) | 7.2 [7.0, 7.8] | 6.793 | -5.7% | 12 |
| MISS | sd.read_p50_ms (pooled) | 0.89 [0.86, 0.95] | 0.825 | -7.3% | 12 |
| HIT | sd.engram_ms (pooled) | 3.0 [2.0, 5.0] | 2.897 | -3.4% | 12 |
| MISS | sd.sd_pi_wait_ms f1024 p5_sd8_tokstart | 27.0 [5.0, 60.0] | 76.286 | +182.5% | 3 |
| MISS | sd.sd_pi_wait_ms f1344 p5_sd8_tokstart | 46.0 [10.0, 85.0] | 92.987 | +102.1% | 3 |
| MISS | sd.sd_pi_wait_ms f1024 p5_sd8_deferred | 0.0 [0.0, 10.0] | 40.765 |  | 3 |
| MISS | sd.sd_pi_wait_ms f1344 p5_sd8_deferred | 5.0 [0.0, 25.0] | 51.605 | +932.1% | 3 |
| HIT | f1024 max high-water (non-stub cases) | 6810000 [6550000, 7150000] | 6838256 | +0.4% | 5 |
| HIT | f1344 p5 minus f1024 p5 high-water | 743040 [735000, 760000] | 748752 | +0.8% | 3 |

| # | binary item | P | outcome | Brier | n |
|---|---|---:|---|---:|---:|
| 1 | deferred deadline_hits==1 in every session, both ROMs | 0.85 | 1 | 0.023 | 6 |
| 2 | median deferred < median tokstart, both ROMs | 0.85 | 1 | 0.023 | 3 |
| 3 | session 1 of both ROMs passed | 0.75 | 1 | 0.062 | 2 |
| 4 | all 3 sessions of both ROMs passed | 0.65 | 1 | 0.122 | 6 |
| 5 | every case RDRAM high-water under the per-width limit | 0.95 | 1 | 0.003 | 24 |
| 6 | spread <= 0.5 ms for non-SD timed cases | 0.85 | 1 | 0.023 | 4 |
| 7 | spread <= 2.0 ms for SD timed cases | 0.7 | 1 | 0.090 | 4 |
| 8 | L3 slot-gated in F1024 p5 (PI_COMPLETE 764 < PASS_END 2; 0 <= PI_ISSUE 765 - PASS_END 2 <= 1.0 ms) | 0.7 | 1 | 0.090 | 3 |

Scorer output: `captures/score_v1/{score.txt,score.json,score.md}` (`--since 20261020-211145`). Totals: interval items **7/21 hits**
(cases 3/8, derived 1/4, SD 1/7, RDRAM 2/2) + both stubs as designed; binary **8/8 true**, mean Brier 0.054. With the as-run verifier
verdict for session 1 F1024 (FAIL, the false positive) items 3 and 4 are 0 and the mean Brier is **0.154**; I report that as the
honest pre-registered score, since the frozen item named the strict verifier as it stood.

Reading: every non-SD baseline point hit to within 0.4% (the v4 changes did not move the P5 baseline; trace overhead 1.24 ms is
inside its interval but above the 0.5 ms target). Every SD timing miss has one cause: the SD job waits for the weight DMA that is
already in flight at token start (`sd_pi_wait` 76.3 / 93.0 ms tokstart = one full load; 40.8 / 51.6 ms deferred = the rest of it after
pass 0). SD bus time itself came in lower than the probe basis (job 6.79 ms, read p50 0.825 ms vs 7.11 / 0.889 in
`sd_tail_probe`; just outside the narrow intervals). The F1344 p5 miss is the window-vs-steady-state mismatch (Caveats).

## What the trace shows (MEASURED-PHYS, `trace/*.csv` of each capture; times in ms from TOKEN_BEG)

| quantity (median of 3; per-session spread <= 0.3 ms) | F1024 | F1344 |
|---|---:|---:|
| L2 (load 764) complete, p5 | 76.68 | 93.5 |
| layer-pass 2 end = L3 (765) issue, p5 (slot-gated, issue <= 0.02 ms after pass end) | 103.2 | 120.6 |
| slot-gated PI idle before L3 | 26.5 | 27.1 |
| L5 (767) complete (L3-L5 back to back on the PI) | 333.3 | 400.9 |
| passes 9-11 + head after L5 (CPU; PI idle, no next-token loads queued) | 138.5 | 155.3 |
| p5 token | 471.80 | 556.18 |
| deferred: wait for PI idle after pass 0 / SD job / stand-in | 40.8 / 7.0 / 3.0 | 51.6 / 7.0 / 2.9 |
| deferred - p5 (measured) vs wait + job + stand-in (sum) | 50.3 vs 50.8 | 61.3 vs 61.5 |
| tokstart: wait at token start / SD job / stand-in | 76.3 / 6.7 / 2.9 | 93.0 / 6.7 / 2.9 |
| tokstart - p5 (measured) vs sum | 85.5 vs 85.9 | 102.2 vs 102.6 |
| RDRAM high-water (all non-stub cases) | 6,838,256 B | 7,587,008 B |

The frozen structural reading held: CPU time added before layer-pass 2 ends lands on the token ~1:1 (the sums above match the
measured deltas within 0.5 ms), because L3 is slot-gated on pass 2 and L3-L5 then run back to back on the PI. Values for L2..L5 are
from session 1 (F1024 s1-s3: C764 76.680/76.679/76.677, PE2 103.225/103.275/103.210 ms).

## Model-structure verdict on the phase model's ~24.9 ms "untimed inter-step work"

The ANALYTIC phase model (`codesign/tools/x5v4_phase_model_v1.py`) needed ~24.9 ms of untimed work between prefill steps to fit
W7 v3 p5. The trace says that gap is not untimed work: it is a **slot-gated PI idle gap inside the token**. Load L2 (764) is issued
at the token boundary (its completion lands one full DMA after TOKEN_BEG: F1024 76.7 ms vs 76.67 ms per load, F1344 93.5 vs 93.46),
then the PI idles until layer-pass 2 ends, because L3 (765) reuses L0's slot and L0's last pass is pass 2 (F1024 76.7 -> 103.2 ms,
26.5 ms idle; F1344 93.5 -> 120.6 ms, 27.1 ms idle). The model's placement gave L2 a head start, which mattered only for the SD
cases: both SD policies wait for L2's DMA, and that wait is the whole SD miss (tokstart waits the full DMA; deferred waits from
the end of pass 0 to L2's completion). The p5 cases were unaffected, which is why the in-sample fit and the p5 points held.

## What it changes

- **G2 combo (COMBOnoC4, F1024), MEASURED-PHYS:** P5 ring 471.8 ms/token; with 8 SD reads + Engram stand-in 522.1 (deferred) /
  557.3 (tokstart) ms/token = 1.92 / 1.79 tok/s, inside the 667 ms (1.5 tok/s) line with 145 ms to spare on deferred. The SD
  lookup costs **+50.3 ms per token as placed today**, 7.4x its 6.8 ms of bus time; the SIM v2.3 reference (+26.2 ms incl. real
  Engram compute, polled ring) is optimistic about placement in this decoder.
- **The fix is placement, as the frozen note said, but the measured mechanism points to a specific one (ANALYTIC, not run):**
  hold L2 at the token boundary until the SD job ends (set `sd_hold` before the previous token's pass 11 releases slot 2), run the
  8 reads first, then issue L2. L2 then completes at ~83.5 ms (F1024), still before pass 2 ends (now ~113 ms), so the PI slack
  absorbs the bus time and only the CPU time lands: ~6.8 ms job + ~3.0 ms stand-in = **~+10 ms per token (~482 ms F1024, ~566 ms
  F1344 window)** instead of +50 / +61. Next probe: an `sd_hold_at_boundary` case in an X5 v5 ROM, predictions frozen first.
  Larger HYPOTHESIS lever: an async SD read (SC64 fills its buffer while the CPU computes) would remove most of the 6.8 ms CPU
  spin; blocked on the SD -> SDRAM path (finding 5).
- **COMBO_C4 (F1344), MEASURED-PHYS window:** 556.2 p5 / 617.4 deferred / 658.4 tokstart ms/token, all inside 667 ms; RDRAM
  high-water 7,587,008 B, under even the strict 7,597,480 B limit (10,472 B spare; the +10% stretch tier is not needed). Steady
  state is PI-bound (ANALYTIC): >= 560.8 ms + 6.8 ms SD bus = **~568 ms/token with the boundary-hold fix** (1.76 tok/s), before the
  real Engram compute (SIM v2.3 adds up to ~26 ms) -> ~594 ms, still inside 667. COMBO_C4 stays a full candidate (owner 20:3x
  time-budget rule); the per-load cost is exact (93.46 ms), the open risk is the real Engram compute and the steady-state tail.
- **SIM / model:** the phase model's L2 head start was wrong; replace the fitted 24.9 ms step gap with the measured structure (L2
  issued at the boundary, slot-gated L3, last-token tail empty) and add a steady-state mode with next-token loads before using it
  for F1344-class points. The trace (Chrome JSON per case, opens in Perfetto) is the input for schedule-tooling step 2 (SimPy replay).

## Caveats

- The decoded token is the last of 128, so no next-token loads are queued: the window ends with the PI idle through passes 9-11 +
  head (F1024 ~138 ms, F1344 ~155 ms). For F1024 the per-token PI demand (6 x 76.67 = 460 ms) is below the measured token, so the
  window is close to steady state. For **F1344 it is not**: 6 x 93.46 = 560.8 ms of PI per token exceeds the measured 556 ms window,
  so steady-state COMBO_C4 decode is PI-bound at >= 560.8 ms (+ SD bus time 6.8 ms = 567.6 ms) (ANALYTIC). The frozen F1344 points
  were steady-state (PI-bound) numbers; the ROM measures the last-token window. Both are reported; the miss direction on F1344 p5
  comes from this mismatch, not from a wrong per-load cost.
- The Engram stand-in is a 512x512 INT4 GEMV on stand-in rows (real hash over a 256 MiB bank span, not the trained model's
  Engram v2 tables); the real Engram compute is not measured here. The SIM v2.3 reference (+26.2 ms Engram-on-SD in the ring
  regime) includes the real compute and the polled ring, so it is compared as a delta only.
- `p5_sd8_async` is a documented stub (SD -> SC64 SDRAM path broken on hardware, `2026-10-19_sd_tail_probe_physical_results_v1.md`
  finding 5); no async number exists.
