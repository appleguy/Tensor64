# Task: X5 v5 frozen-prediction scorer (2026-10-20 23:1x PDT)

From `t64-codesign`. Bounded code. Host only; no console, no GPU, no network. Do NOT run anything that touches the SC64.
Pattern to copy: `codesign/tools/score_x5v4_predictions_v1.py` + its test (eb5c418) and their task
`docs/research_notes/2026-10-20_task_x5v4_prediction_scorer_v1.md` (same CLI, session selection, output format, constant check).

## Inputs
- Frozen predictions: `git show 39153f8:docs/research_notes/2026-10-20_x5v5_predictions_v1.md` (pre-registration record;
  never edit it).
- Captures (read-only, private store, never stage): `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v5/captures/`
  dirs `<YYYYmmdd-HHMMSS>_s<1|2|3>_<f1024|f1344>/` with `strict.json` (schema: `experiments/t64_quality/verify_heldout_x5_v5.py`
  `validate_capture` + `scripts/run_heldout_x5_v5_physical.py`) and `telemetry.txt`. A console batch is writing them now
  (~23:05-23:50 PDT); use whatever exists as a smoke input only, never as test data in Git.
- Cases: single-token `p5`, `p5_sd8_deferred`, `p5_sd8_hold` (metric `cases.<c>.ms_per_decoded_token`); steady
  `p5_steady`, `p5_sd8_deferred_steady`, `p5_sd8_hold_steady` (metric `cases.<c>.steady.steady_ms`; per-token
  `cases.<c>.steady.tok{0..3}_ms`).

## Deliverable: `codesign/tools/score_x5v5_predictions_v1.py` + `codesign/tools/test_score_x5v5_predictions_v1.py`
CLI as v4 (`--root`, `--since`, `--json-out`, `--md-out`). Constants live in the scorer; the test parses the md at 39153f8 and
asserts every constant (points, intervals, per-token points, deadline_hits lists, P values) equals the frozen file.

Rules (fixed here, before the first run):
- Sessions: as v4 (timing medians from `passed: true` sessions; failed ones listed with errors, count only for pass/fail
  binaries; print n per item; 0 sessions = PENDING, not MISS).
- Per-case table (12 rows = 2 ROMs x 6 cases): median over sessions of the case metric; HIT iff lo <= median <= hi (inclusive);
  residual % = (median - point) / point * 100; spread = max - min. Steady rows also print median tok0..tok3 vs the table's
  j0-j3 points (info, residual % only, not scored).
- deadline_hits (scored, one item per SD case per ROM = 8 items): measured per timed token = single-token
  `cases.<c>.sd.deadline_hits`; steady `cases.<c>.steady_sd.tokens[j].deadline_hits` for j = 0..3. HIT iff every passed session
  equals the table's list exactly. sd_pi_wait ms per token: info only (point, measured median, no verdict).
- Derived (difference of medians; also per-session paired values), intervals from the md "Derived quantities" table:
  hold - p5 (F1024, F1344); hold_steady - p5_steady (F1024, F1344); hold window `sd.sd_pi_wait_ms` of `p5_sd8_hold` (one item
  per ROM, [0, 1] ms).
- RDRAM (per ROM, two items: max over single-token cases, max over steady cases, of `rdram_highwater_bytes` medians):
  HIT iff point - 4,096 <= measured <= point + 16,384. Points: F1024 6,911,984 / 7,010,288; F1344 7,660,736 / 7,759,040.
- SRAM payload: bytes of `telemetry.txt` per session; HIT iff every session in [15,000, 24,000] B (point 18,500).
- Binary items (outcome 0/1, Brier = (P - outcome)^2), names and P exactly from the md "Binary predictions":
  1. median hold < median deferred (single-token), both ROMs (.95);
  2. |median hold_steady - median deferred_steady| < 2 ms, both ROMs (.8);
  3. F1344 median `p5_steady` steady_ms >= 558 (.8);
  4. `p5_sd8_hold` `sd.deadline_hits == 0` in every passed session, both ROMs (.85);
  5. max over steady cases and passed sessions of `steady.gap_max_ms` < 0.5 (.8);
  6. all 3 sessions of both ROMs `passed: true` (.7);
  7. no session's `telemetry.txt` contains `T64HW,TRUNCATED` and no strict error mentions "truncated" (.95);
  8. every case `rdram_highwater_bytes` < 7,597,480 (F1024) / 8,357,228 (F1344) in every passed session (.95);
  9. every F1344 case measured > 7,597,480 AND model-relevant (measured - 147,456, and also - 98,304 for steady cases)
     < 7,597,480, every passed session (.85).
- Output as v4: one line per item (verdict, prediction, measured, residual, n), totals (interval hits/scored by group, binary
  outcomes, mean Brier); `--json-out` rows; `--md-out` markdown tables for the results note.
- Tests: synthetic strict.json + telemetry.txt fixtures (tmp_path): HIT/MISS edges incl. inclusive bounds, a failed session,
  0 sessions (PENDING), deadline_hits list mismatch on one token, TRUNCATED, RDRAM model-relevant edge, and the 39153f8
  constant check.

## Finish
`python3 -m pytest codesign/tools/test_score_x5v5_predictions_v1.py -q` (anaconda python3, repo root), then one smoke run:
`--root <captures> --since 20261020-230000` (stdout in your receipt only; commit no outputs). Git:
`bash scripts/check_upstream_main_only.sh` first; `git add` only your two files; `git commit -m "..." -- <paths>`; push to main.
Receipt (final message, short): commit sha, test count, smoke stdout head, every rule you found ambiguous (quote it; do not
resolve it silently).
