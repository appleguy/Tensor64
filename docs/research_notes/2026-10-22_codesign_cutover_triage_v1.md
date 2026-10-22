# Cutover triage: A2 fast PI and overlap replay layout

2026-10-22 16:24 PDT, t64-codesign (Codex gpt-6.1-sol medium), lane C. No console operation in this triage.

## A2: two valid pairs, mixed Tick verdict

`codesign/tools/score_paired_batch_v1.py` scored only strict-PASS sessions in the private `heldout_x5_v6_a2moe/captures/a2fast_batch_v1.jsonl`, against immutable `codesign/event_sim_freezes/a2_pifast_v1/heldout_a2_pifast_v1_prediction.json` (f14850cc). Raw score: private `heldout_x5_v6_a2moe/score_a2fast_n2_v1.json`.

| Case | MEASURED-PHYS control | MEASURED-PHYS fast | Paired delta | SIM-TICK delta | Verdict |
|---|---:|---:|---:|---:|---|
| p5, no SD | 936.775 | 885.269 | -51.506 | -41.046 | MISS: +10.460 ms error, 20.3% of delta |
| real Engram hold | 956.459 | 913.851 | -42.608 | -45.258 | PASS: -2.650 ms error, 6.2% of delta |

Units ms/token; wall uses TOKEN_BEG periods, not SRAM compute-only time. Fast hold wall SIM-TICK 911.128 versus 913.851 MEASURED-PHYS also passes 1%. Scheduled-SD was never frozen for A2, so the scorer now omits that report-only case when absent; p5 and hold remain mandatory. The accepted dense fast-v3 three-pair score reproduces its previous results unchanged after this fix.

`a2f_r3` failed extraction with `invalid META schema at line 2`; no strict report. Preserve as infrastructure failure, not a timing datum. `a2c_r3` was not run. Two-pair status is provisional; no numerical-model refit or successful-family claim from the mixed verdict.

## Overlap: replay fixture was wrong; original capture re-verifies

The initial `ovl_r1` strict report rejected all real-Engram tokens, with matching K/V projection CRCs but differing pre-Engram states and final logits. Source inspection found `build_heldout_x5_v6.py` wrote `x5_full` into the CPU replay fixture even for overlap builds. That blob repacks WG/WU into independent 192-row windows; the unmodified CPU backend expects the original full-matrix tiling. The existing host overlap arithmetic check already uses `x5_full_control` for that reason.

Changing **only** the derived manifest's replay weight pointer to the already-built `oracle/x5v6_g5l2_f1344.bin` makes the entire original capture strict PASS, zero errors. ROM f4803ae9, raw SRAM, USB output, replay executable, and original capture/strict.json remain unchanged. Derived manifest, README, verifier stdout and strict report: private `heldout_x5_v6_overlap/reanalysis_replay_layout_v1/`. Original: private `heldout_x5_v6_pifast/captures/20261022T230533Z_ovl_r1/`.

This establishes a replay-input defect, not a demonstrated hardware race. The builder now supplies original CPU-layout weights to real-Engram replay for overlap builds; target ROM inputs remain chunk-packed.

Provisional n=1 MEASURED-PHYS hold period ≈760.64 ms/token versus frozen SIM-TICK 761.032 (ac3e16e5/cb26f2f3), from rounded strict-report period1/period2 values. This is encouraging, but no three-pair held-out verdict is claimed. Next: preserve corrected replay provenance, collect remaining paired overlap/control repetitions with the same ROM, then score canonical full-precision trace periods against the unchanged freeze.

## Remaining work

Pipe WP0 correction dispatched to agy Flash high as zd `20261022-162121-ba8c`: accepted fast-v3 inputs, original output retained, results in `tmp/t64-codesign/pipe-wp0/out_v2/`; review pending. Tick turn 11 pending. Panel freeze awaits owner selector: preserve earlier A2/training-review timing or explicitly freeze with verdict pending; no panel dispatch while that choice is unresolved.

Validation: 50 focused host tests passed (`test_heldout_x5_v6_engram_real.py` and `test_heldout_x5_v6.py`); original-capture re-verification strict PASS; accepted dense fast-v3 scorer results unchanged; `git diff --check` clean. No new physical capture or target-code change.
