# Task: X5 v6 frozen-prediction scorer (2026-10-21 09:5x PDT)

From `t64-codesign`. Bounded code. Host only; no console, no GPU, no network. Do NOT run anything that touches the SC64
(`scripts/run_*`, `scripts/sc64_*`). Pattern to copy: `codesign/tools/score_x5v5_predictions_v1.py` + its test (19bc5c7) and
their task `docs/research_notes/2026-10-20_task_x5v5_prediction_scorer_v1.md` (same CLI, session selection, PENDING handling,
output format, constant check). Where this file and the v5 task differ, this file wins.

## Inputs
- Frozen predictions: `git show 2ef3997:docs/research_notes/2026-10-21_x5v6_predictions_v1.md` (pre-registration record; never
  edit it).
- Captures (read-only, private store, never stage): `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6/captures/`
  dirs `<YYYYmmdd-HHMMSS>_s<1|2|3>_<g3l2|g4l2|g3l3|g5l2>/` with `strict.json` (schema `tensor64-x5v6-capture-v1`:
  `experiments/t64_quality/verify_heldout_x5_v6.py` `validate_capture` + `scripts/run_heldout_x5_v6_physical.py`), `telemetry.txt`
  and `trace/<case>.csv` (columns `t_ticks,engine_src,type,arg,detail`; 46,875,000 ticks/s). A console batch is writing them now
  (~09:57-11:10 PDT); use whatever exists as a smoke input only, never as test data in Git.
- Builds: g3l2, g4l2, g3l3, g5l2 (all F1344). Cases per build: `p5_steady`, `p5_sd8_hold_steady` only.

## Deliverable: `codesign/tools/score_x5v6_predictions_v1.py` + `codesign/tools/test_score_x5v6_predictions_v1.py`
CLI as v5 (`--root`, `--since`, `--json-out`, `--md-out`). Constants live in the scorer; the test parses the md at 2ef3997 and
asserts every constant (points, intervals, per-token points, deadline_hits lists, fence-wait points/intervals, derived points/
intervals, RDRAM points, P values and thresholds) equals the frozen file.

Rules (fixed here):
- Sessions: as v5 (timing medians from `passed: true` sessions; failed ones listed with errors, count only for pass/fail binaries;
  print n per item; 0 sessions = PENDING, not MISS).
- Per-case items (scored, 16 = 4 builds x 2 cases x 2 metrics): (a) timed `steady_ms` (`cases.<c>.steady.steady_ms`) against the
  table's "timed steady_ms" interval; (b) wall period against the "wall period" interval. Wall period per session = (`cases.<c>.steady.period1_ms` + `period2_ms`) / 2 (the v5 results note's column, same fields;
  v5 strict.json also has `period0_ms`, `gap_max_ms`, `tok0..3_ms`); if a v6 strict.json lacks them, compute period j = TOKEN_BEG
  of timed token j+1 minus TOKEN_BEG of token j from `trace/<case>.csv` and flag it. Say in the
  receipt which source you used. HIT iff lo <= median <= hi (inclusive); residual % = (median - point) / point * 100; spread =
  max - min. Also print median tok0..tok3 vs the table's j0-j3 points (info only).
- deadline_hits (scored, 8 items = 4 builds x 2 cases): `cases.<c>.steady_sd.tokens[j].deadline_hits`, j = 0..3; a `p5_steady`
  case has no SD job, so its measured list is 0 0 0 0 if the field is absent. HIT iff every passed session equals the list exactly.
- Fence wait (scored, 8 items): per timed token, the sum over that token's FENCE_BEG -> FENCE_END pairs (paired by `arg`) between its
  TOKEN_BEG and TOKEN_END in `trace/<case>.csv`, ms; per session the mean of tokens 1 and 2; median over sessions vs the "Fence wait"
  table interval. Reference implementation of the metric (it reproduces the md's v5 check, 45.0 / 44.7 ms on
  `heldout_x5_v5/captures/20261020-230533_s1_f1344/trace/p5_steady.csv` tokens 1-2): walk events in order; TOKEN_BEG opens a token;
  FENCE_BEG records t by arg; FENCE_END adds t - t_beg[arg] to the open token. Put a test on that v5 value only if the file is
  readable at test time (skip otherwise; never copy capture data into Git).
- Derived (scored, 8 items; difference of medians, also per-session paired values; intervals from the md "Derived quantities"):
  hold_steady - p5_steady wall for each build (4); g4l2 - g3l2, g3l3 - g3l2, g5l2 - g3l2 on `p5_sd8_hold_steady` wall (3);
  (g5l2 - g3l2) / 2 on `p5_steady` wall (1).
- RDRAM (scored, 8 items = 4 builds x 2 cases): median `rdram_highwater_bytes` per case; HIT iff point - 4,096 <= measured <=
  point + 16,384.
- Binary items (outcome 0/1, Brier = (P - outcome)^2), numbering, wording and P exactly from the md "Binary predictions" (1, 2, 3,
  4, 5a, 5b, 6-12; item 3's "fence wait per token" is the fence-wait metric above; item 10 uses `steady.gap_max_ms`; item 12 uses
  `telemetry.txt` bytes; v5 measured references 560.87 / 580.31 ms for item 1 are constants).
- Output as v5: one line per item (verdict, prediction, measured, residual, n), totals (interval hits / scored by group, binary
  outcomes, mean Brier); `--json-out` rows; `--md-out` markdown tables for the results note, plus a per-build summary table:
  build, shape (G x 2 x R), backlog row (g3l2 = C4 control, g4l2 = CDB1, g3l3 = CDB2, g5l2 = CDB3), measured wall period
  `p5_steady` and `p5_sd8_hold_steady` (median, spread), tok/s = 1000 / hold_steady wall.
- Tests: synthetic strict.json + telemetry.txt + trace csv fixtures (tmp_path): HIT/MISS edges incl. inclusive bounds, a failed
  session, 0 sessions (PENDING), a deadline_hits mismatch on one token, TRUNCATED, the fence-wait metric on a hand-made trace,
  the wall-period computation, and the 2ef3997 constant check.

## Finish
`python3 -m pytest codesign/tools/test_score_x5v6_predictions_v1.py -q` (anaconda python3, repo root), then one smoke run:
`--root <captures> --since 20261021-095600` (stdout in your receipt only; commit no outputs). Git:
`bash scripts/check_upstream_main_only.sh` first; shared checkout and index: `git add` only your two files;
`git commit -m "..." -- <paths>`, never `git add -A`; push to main.
Receipt (final message, short): commit sha, test count, smoke stdout head, the wall-period source, every rule you found ambiguous
(quote it; do not resolve it silently).
