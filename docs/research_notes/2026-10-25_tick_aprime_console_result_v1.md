# Tick FFN-width test on the console: the FFN-1152 shape measured against the registered prediction (t64-codesign, 2026-10-25 11:55 PDT)

Test of the prediction registered before any probe in `2026-10-25_tick_aprime_prediction_registered_v1.md` (commits 8bbbd633 and 4a0eb186, both pushed before the first upload). That note called the shape A'; here it is "the FFN-1152 shape": 10 blocks = 5 groups x 2 layers x 2 loops, width 512, fast PI, real Engram, hold policy, steady state. The registered numbers are not edited by this note.

## Verdict

**MEASURED-PHYS inside the registered SIM-TICK interval. Tick's FFN-width scaling is held-out validated at width 1152 for this shape.**

| quantity | registered (SIM-TICK, EXTRAPOLATED) | measured (MEASURED-PHYS) | difference |
|---|---|---|---|
| FFN-1152 shape, ms per token | 774.476, interval 743.28 to 805.67 | 773.659 (runs 773.778, 773.541) | -0.817 ms (-0.11%), inside the interval |
| 1344 control, ms per token | 836.201, interval 826.92 to 847.26 (HELD-OUT-VALIDATED earlier) | 837.081 (runs 837.145, 837.017) | +0.880 ms, inside the interval |
| paired difference (FFN-1152 minus 1344) | -61.7 ms (-61.725 unrounded) | -63.422 ms (-7.58%) | -1.72 ms: the measured drop is 1.72 ms larger than predicted |

Both pairs agree: ctrl_r1 to ap_r1 -63.368 ms, ap_r2 to ctrl_r2 -63.476 ms. Run-to-run spread within a shape is 0.13 ms (control) and 0.24 ms (FFN-1152). The registered interval is about 62 ms wide; the point error is 0.8 ms, so the test confirms the point prediction far more tightly than "inside the interval" required.

## Build and byte-identity evidence (CPU only, nothing physical)

Builder change: `--ffn N` on `scripts/build_heldout_x5_v6.py` (commit ed4037d9; dense widths that are a multiple of 64; default 1344; the g3l2 control oracle check against v5 runs only at 1344). Build invocation for both ROMs (interpreter `/Volumes/NVM/AI_Agent_Runtime/python/default/bin/python3`, niced): `scripts/build_heldout_x5_v6.py --builds g5l2 --engram real --pi-fast --text-pad 8192 --output-root <dir>` plus `--ffn 1152` for the FFN-1152 ROM. Output roots `a_prime/ffn1344` and `a_prime/ffn1152` under `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/` have equal-length paths, because the output path is compiled into the ROM (source file names in assertions), so a path of another length shifts the data and changes the hash.

| ROM | sha256 | bytes | RDRAM estimate | build id |
|---|---|---|---|---|
| 1344 control | `5c177b57de37fcc89d262bb7aa60feb5ddc22cea68d9f65d6609bece29e983cc` | 16,564,224 | 7,454,880 | `t64rom1:x5v6g5l2realf13446b150eb2ec2bb10dc2` |
| FFN-1152 | `884910ddc78c52abd6b11503e50ec59ed28dcb5a0f816ba2e87b5ac3caa4a756` | 15,073,280 | 7,009,056 | `t64rom1:x5v6g5l2realf1152b62a4dde5249d922e6` |

Host oracle (p5_steady, four timed positions): FFN-1152 token 5899, logits CRC32 2b348ddb / b70e0ea3 / 0398ea0f / b1748abb; 1344 token 4682, CRC32 8c238963 / 121792b6 / f65ceb80 / e37b7bab. Host tests: `experiments/t64_quality/test_heldout_x5_v6.py`, `test_heldout_x5_v6_engram_real.py`, `test_x5v6_moe_layout.py`: **58 passed in 57 s** (11:23 PDT; includes the new width 1152 layer-bytes test and the bad-width rejection test).

Default build is byte-identical with the old builder. Test: the builder script before the change (`git show ed4037d9^`, sha256 `8c20dcec878c675d8113ce925e33ea0bac75120400231dc99936c12a3f7513d2`) and after (`5520e82bcb8982b723d284c9fee37f6a2d9dea0d9cffaf2e5bd77d97dff55403`), same repository files, same output path, flags `--builds g5l2 --engram real --pi-fast --text-pad 8192`: both ROMs sha256 `1ae499580ecfadf7da21d6110e0197a74b05806e3c930b2a985a171f82a7bea5` (the manifests record the two builder hashes; hashes recomputed from the files at 11:22 PDT). The baseline taken before the commit (`cc0d9878679a42c566acf9cae3e6e6cb28b74728e3f3abbee2a7df84651bf765`, build id ending `ad1a147cffe49edb0c`) cannot be compared directly with a later build, for two reasons unrelated to the option: its output path had another length, and ed4037d9 also edited `test_heldout_x5_v6.py`, whose hash is part of the build id fingerprint (the builder script hash itself is pinned to an old commit in the id).

## Console session (11:23 to 11:53 PDT, one lock per run, nothing else on the console)

Gate: `scripts/check_upstream_main_only.sh` ok at 11:23. Driver: an unedited copy of `pifast_batch_v3.py` (sha256 `09c975e2...`, ignores other agents' tracked `.md` edits), run as `V3_ROOT=<a_prime/cap> V3_INDEX=aprime_batch_v1.jsonl .venv/bin/python aprime_batch_v1.py ctrl_r1=<1344> ap_r1=<1152> ap_r2=<1152> ctrl_r2=<1344>` (order control, FFN-1152, FFN-1152, control). Each session: reservation, `scripts/run_heldout_x5_v6_physical.py --build <dir> --output <capture> --wait-lock 1800 --session-limit 900` (inside `sc64_session`: lock, strict verifier, park ROM on exit), release. The console was left parked (no lock holder, no reservation at 11:53). No git work during the batch.

| run | start (PDT) | ROM FFN / sha256 prefix | strict verifier | errors | hold ms per token | steady ms (p5_steady) | RDRAM highwater B |
|---|---|---|---|---|---|---|---|
| ctrl_r1 | 11:24:48 | 1344 / 5c177b57 | passed | 0 | 837.145216 | 822.906 | 8,126,704 |
| ap_r1 | 11:32:28 | 1152 / 884910dd | passed | 0 | 773.777536 | 759.220 | 7,677,408 |
| ap_r2 | 11:39:29 | 1152 / 884910dd | passed | 0 | 773.541056 | 759.329 | 7,677,408 |
| ctrl_r2 | 11:46:31 | 1344 / 5c177b57 | passed | 0 | 837.017493 | 822.854 | 8,126,704 |

Every run: `status completed`, `T64BENCH,SAVE_DMA_COMPLETE,DONE,seq=1`, uploaded ROM sha256 equal to the build, pinned helper modules all matching (`pin.json` commit d79cb78d). Not registered, for information only: the schedule-policy case gives 837.278 / 837.184 (control) and 773.765 / 773.729 (FFN-1152), difference -63.48 ms; the no-Engram steady case gives 822.880 against 759.275, difference -63.61 ms. RDRAM: the estimate is 668,352 B (FFN-1152) and 671,824 B (control) below the measured highwater; the FFN-1152 ROM sits 79,928 B above the strict tier (7,597,480) and 679,820 B below the stretch limit (8,357,228); the control is 529,224 B above strict.

## What this does and does not show

- It is a held-out test: the prediction existed before any ROM for this width, and Tick's FFN scaling (`capacity.scale_dense_calibration`, calibrated at 1344, stage times and PI bytes scaled linearly) predicted the measured token time to 0.11% and the drop to 2.8% of itself.
- Validated: one width (1152), one shape (5 groups x 2 layers x 2 loops), fast PI, real Engram, hold policy, steady state, one console, one day, two runs per shape.
- Not tested: other widths (a larger gap such as 1024 or 960 would show whether linear scaling still holds), other shapes (the other geometry-thread shapes need the named Tick extensions), looped or mixture-of-experts layouts, slow PI, prefill.
- The signed residual of the difference, -1.72 ms (about 7 times the run spread), says the measured saving from 192 fewer FFN columns per layer is slightly larger than the linear scaling; it is far below the interval width and not a refutation. One width cannot say why: a second width would show whether the gap grows with the distance from 1344 (a rate error in the scaling) or stays near 1.7 ms (a fixed offset, for example from tile or DMA block alignment at 18 versus 21 blocks of 64).

## What Tick's FFN scaling must change

Nothing is required by this result: no change to `scale_dense_calibration`, no change to the interval rule. One follow-up is optional and cheap: register a width further from 1344 (for example 960) before any ROM, so the sign of the residual can be tested. Shape extensions for the other geometry-thread shapes stay open.

## Evidence

Private, never staged: `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_aprime/` (captures with `strict.json`, `run_receipt.json`, `telemetry.txt`, traces, runner logs, index `aprime_batch_v1.jsonl`, driver copy; both builds with ROMs, manifests, expected oracle, build logs). Scratch copy: `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/a_prime/` (includes the byte-identity builds `same_oldbuilder` and `same`). Registered numbers: `2026-10-25_tick_aprime_prediction_registered_v1.md`, unedited.
