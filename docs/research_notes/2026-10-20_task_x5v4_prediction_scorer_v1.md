# Task: X5 v4 frozen-prediction scorer (2026-10-20 21:2x PDT)

From `t64-codesign`. Bounded code. Host only; no console, no GPU, no network. Do NOT run anything that touches the SC64.

## Inputs
- Frozen predictions: `git show 705634f:docs/research_notes/2026-10-20_x5v4_predictions_v1.md` (the commit is the
  pre-registration record; never edit that file).
- Captures (read-only, private store, never stage): `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v4/captures/`
  dirs `<YYYYmmdd-HHMMSS>_s<1|2|3>_<f1024|f1344>/` each with `strict.json` (schema in
  `experiments/t64_quality/verify_heldout_x5_v4.py::validate_capture` and `main`) and `trace/<case>.csv`
  (`t_ticks,engine_src,type,arg,detail`). A console batch is still writing them (until ~22:10 PDT); `20261020-211145_s1_f1024`
  should be complete when you start. Use it as a smoke input, never as test data in Git.
- Tick rate: 46,875,000 ticks/s.

## Deliverable: `codesign/tools/score_x5v4_predictions_v1.py` + `codesign/tools/test_score_x5v4_predictions_v1.py`
CLI: `--root DIR --since YYYYmmdd-HHMMSS` (select dirs whose timestamp >= since and that contain strict.json), `--json-out PATH`,
`--md-out PATH`. Prediction constants live in the scorer; the test parses the md at 705634f (`git show`) and asserts every
constant equals the frozen value (point, lo, hi, P), so the scorer cannot drift from the frozen file.

Rules (fixed here, before the first run):
- Sessions: timing medians use sessions whose `strict.json` has `passed: true`; failed sessions are listed with their errors
  and count only for the pass/fail binary items. Print n_sessions per item; an item with 0 sessions is PENDING, not MISS.
- Per-case table (8 timed rows + 2 stubs): median over sessions of `cases.<case>.ms_per_decoded_token`; HIT iff lo <= median <= hi;
  residual % = (median - point) / point * 100; spread = max - min. Stub rows: HIT iff the case appears in `stubs` of every
  session and has no timing.
- Derived deltas (difference of the medians; also print per-session paired values): trace overhead = F1024 p5 - p5_notrace;
  F1024 tokstart - p5; F1024 deferred - p5; F1344 p5 - F1024 p5.
- SD items, pooled over every session of `p5_sd8_tokstart` and `p5_sd8_deferred` of both ROMs (print the per-(ROM, case)
  medians as info): `sd.job_ms`, `sd.read_p50_ms`, `sd.engram_ms`. Per (ROM, case) scored items: `sd.sd_pi_wait_ms` for
  tokstart F1024, tokstart F1344, deferred F1024, deferred F1344 (4 items, intervals from the md).
- RDRAM: F1024 item = max over F1024 non-stub cases of `rdram_highwater_bytes` (print each case); F1344-minus-F1024 item for case
  `p5` (print other shared cases as info).
- Binary items (outcome 0/1, Brier = (P - outcome)^2, print both):
  1. every session of `p5_sd8_deferred`, both ROMs, has `sd.deadline_hits == 1` (P .85);
  2. median deferred < median tokstart for both ROMs (P .85);
  3. session 1 of both ROMs has `passed: true` (P .75); 4. all 3 sessions of both ROMs pass (P .65);
  5. every case `rdram_highwater_bytes` < 7,597,480 (F1024) / 8,357,228 (F1344) (P .95);
  6. spread <= 0.5 ms for every non-SD timed case (F1024 p5, p5_notrace, ring_cr; F1344 p5) (P .85);
  7. spread <= 2.0 ms for every SD timed case (both ROMs, tokstart + deferred) (P .7);
  8. L3 slot-gated in F1024 `p5` in every passed session: decoded step 127 -> loads 762..767, L3 = load 765 (slot 0, the slot of
     load 762, whose last pass is layer-pass 2). TRUE iff PI_COMPLETE(arg 764) < PASS_END(arg 2) and
     0 <= PI_ISSUE(arg 765) - PASS_END(arg 2) <= 1.0 ms. Print the three times (ms from TOKEN_BEG) per session (P .7).
- Output: one line per item (verdict, prediction, measured, residual, n), then totals: interval hits/scored (cases, derived,
  SD, RDRAM), binary outcomes and mean Brier. `--json-out` = same rows; `--md-out` = markdown tables for a results note.
- Tests: synthetic strict.json + CSV fixtures (tmp_path) covering HIT/MISS edges, a failed session, 0 sessions (PENDING),
  stub rows, slot-gating TRUE and FALSE, and the 705634f constant check.

## Finish
Run the tests (`python3 -m pytest codesign/tools/test_score_x5v4_predictions_v1.py -q`, anaconda python3, repo root), then one
smoke run on whatever captures exist: `--root <captures> --since 20261020-211145` (stdout in your receipt only; do not commit
outputs). Git: `bash scripts/check_upstream_main_only.sh` first; `git add` only your two files;
`git commit -m "..." -- <paths>`; push to main. Receipt (short, final message): commit sha, test count, smoke stdout head, any
rule you found ambiguous (quote it; do not resolve it silently).
