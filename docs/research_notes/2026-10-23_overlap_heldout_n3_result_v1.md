# Overlap held-out check, n=3 rotated pairs (MEASURED-PHYS vs frozen SIM-TICK; t64-codesign 2026-10-23 11:5x PM PDT)

**Verdict: HIT, with the sign the freeze predicted.** The W7 overlap ROM (X5V6_OVERLAP, ROM `f4803ae9`) is faster than the same-generation control ROM (`ac6fbcdd`, text identical to the earlier fv3) by **74.7-74.9 ms/token** (negative delta, n=3 pairs), against the frozen SIM-TICK delta of -74.465 (hold) and -75.540 (p5). No refit, no edit of the freeze.

Freeze: `codesign/event_sim/frozen/heldout_overlap_g5l2_fast_v1_prediction.json`, sha256 `cb26f2f388597baf...` (commit `ac3e16e5`, 2026-10-22 15:30 PDT), checked unchanged before scoring. The freeze records **no acceptance rule** (only descriptive sensitivity bands, hold [696.1, 828.3]); I applied the standing gates of `codesign/tools/score_paired_batch_v1.py` for this family (paired delta within 10% of the measured delta; overlap hold wall within 1% of the frozen point; control hold wall reported only) and say so here rather than invent a new one.

| case (ms/token) | control MEASURED (n=3) | control frozen baseline | overlap MEASURED (n=3 median) | overlap SIM | paired delta MEASURED (per pair) | delta SIM | delta error (% of measured) | gate |
|---|---:|---:|---:|---:|---|---:|---:|---|
| p5_steady | 821.845 | 821.880 | 746.996 | 746.340 | -74.848, -74.837, -74.849 | -75.540 | -0.692 (0.92%) | PASS |
| p5_sd8_hold_steady | 835.382 | 835.497 | 760.639 | 761.032 | -74.827, -74.718, -74.687 | -74.465 | +0.253 (0.34%) | PASS; overlap hold wall -0.05% (limit 1%) PASS |
| p5_sd8_sched_steady (report only) | 835.576 | 835.549 | 760.715 | 761.053 | -74.897, -74.780, -74.962 | -74.496 | +0.401 | report |

Spread: paired p5 delta range 0.012 ms, hold 0.14 ms. Controls reproduce the earlier fv3 measurement within 0.12 ms, so no drift between 10-22 and 10-23.

**Caveats (all kept).**
- `ovl_r1` (captured 10-22) failed its original strict report because the builder passed the RSP chunk-packed WG/WU blob to the CPU replay; scored from the corrected re-verification of the same capture (`reanalysis_replay_layout_v1`, strict PASS, ROM/SRAM/USB unchanged). `ovl_r2` and `ovl_r3` ran from `builds_ovl_v3_cpulayout`, a copy of the same build with only the replay weights pointer file replaced (ROM bytes identical, `f4803ae9`); both strict PASS without any reanalysis.
- Controls: `octrl_r1..r3` from `builds_ctrl_v2` (rotated octrl_r1, ovl_r2, octrl_r2, ovl_r3, octrl_r3, 5 sessions on 10-23 plus ovl_r1 on 10-22). One more control than the ticket's minimum, to pair every round contemporaneously.
- This is one shape (g5l2, real Engram, F1344, PI fast) and one overlap design; it supports the overlap model's schedule and RSP/CPU split for this ROM, not other shapes. The freeze band is a descriptive envelope, not a coverage-calibrated interval.
- Evidence (Private, not in git): score `working/heldout_x5_v6_overlap/score_overlap_n3_v1.json`, derived index `.../score_inputs_v1/overlap_index_v1.jsonl`, captures `working/heldout_x5_v6_pifast/captures/*octrl_r*|*ovl_r*`. Driver `pifast_batch_v3.py` (README_v3.md), runner `run_ovl_a2_recheck_20261023.sh`. Scorer `--kind overlap` added in `e4370bb7` (reads the freeze's measured fv3 baseline as the control point, so SIM delta equals the freeze's own).
