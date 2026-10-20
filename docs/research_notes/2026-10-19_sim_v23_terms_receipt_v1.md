# SIM v2.3 X5 / MoE term fixes: receipt (2026-10-19, Sonnet worker for t64-codesign)

Host-only (no console, cart, USB, serial or SD). Task: `2026-10-19_sonnet_task_sim_v23_x5_moe_terms_v1.md`.
Code: `codesign/tools/capacity_candidates_v1.py` (schema v2.3; `--sim-version v2.2` / `sim_version="v2.2"` reproduces the frozen
predictions exactly, verified below), `codesign/tools/fit_sim_v23_terms.py` (`fit` / `insample` / `heldout-v3`),
tests `test_capacity_candidates_v1.py` (+5 new) and `test_fit_sim_v23_terms.py`: 16 passed.
Outputs (private tree, not in Git): `codesign/results/sim-v23-fit/terms.json`, `sim-v23-insample/`, `sim-v23-heldout-v3-pred/`.

## Fitted values (SIM-FIT from MEASURED-PHYS, medians of 3 sessions; terms.json has every session)
| term | value | source |
|---|---|---|
| X5 decoded-token wait (sum of boundary wait_ticks) | 320.2 ms | b24 s1-s3 `strict.json` |
| X5 `other_ms` = total - stage_sum - wait - ctrl_unattributed | 78.7 ms (78.66/78.67/78.69) | same |
| `maint_ms_per_byte_x5_hitops` | 1.159e-5 ms/B (78.7 ms / 6,786,048 B) | same |
| `stream_stage_slowdown_ms_per_byte` | 7.65e-7 ms/B (5.19 ms/token) | same |
| prefill cross-check (X5P passes 16->112, 32-bit wrap) | 82.0 ms/step excess CPU = other 78.7 + slowdown 5.2 (+2%) | `guest_usb.log` |
| MoE `other_ms` (x3 / x4 / x3sd) | 4.33 / 3.36 / 4.31 ms -> `maint_ms_per_byte_moe_hitops` 3.44e-6 ms/B (3.4x lower than X5) | MoE v2.3 s1-s3 |

Mechanism of the X5/MoE CPU gap is still not proven: the coefficient lumps pre-DMA writeback-invalidate, post-fence invalidate and
`map_stream_layer`. The v3 ROM sub-timers should split them.

## What changed in the SIM
- Streamed core: `_core_stream_schedule` (discrete event, one DMA in flight, serial compute). `group_depth1` matches b24 `main.c:258-335`
  (issue layer 0 at group start, fence at pass-0 layer start, then issue the next layer); `ring` per the spec. Defaults:
  `core_stream_policy=group_depth1`, `core_spare_slots=0`, `cache_maintenance=hitops_x5path`. Test: reproduces 2 x (76.6 + 2 x 41.7) within 3%.
- Maintenance: `hitops_x5path`, `hitops_moepath` (fitted per byte), `cpu_read_ranges` (ANALYTIC-FROZEN-PREDICTION, lines x 4 cycles
  at 93.75 MHz; the hitops coefficient is carried on the hi80 side in case the fitted time is really `map_stream_layer`).
- MoE compute: `stage_counts(..., ffn_branches)` (shared + top_k experts); `expert_gemv` / `expert_ffn_other` replace the stream-fit
  coefficients and `cpu_row_element_overhead` for slot-resident experts (kept on `streamed_ffn` unchanged). top_k=0 reduces to dense counts (test).
- MoE wait: `_moe_prefetch_schedule` with the v2.3 fence semantics. Result: the measured 9.03 / 7.13 ms wait is the cold
  first-token fence (the last layer's fetch is issued at the end of the untimed prefill step; 28.3 ms / 3 tokens = 9.4 ms). Model 9.43
  vs 9.03 (x3) and 7.13 (x4): within 3 ms, so NO fitted per-fetch residual was added. `prepare_first_token` is not called by `main.c`; first-token fetches are in the last prefill step, outside the timed window.
- Memory (not requested, found while checking): v2.2 doubled expert banks for prev-token prefetch (SIM 7.76 MB vs measured 6.48 MB
  high-water, and it made the v3 plans look infeasible). v2.3 refills the per-layer slot in place: 6.505 MB (+0.4%).
- Every v2.3 row has `layout_guard` ("required: scripts/check_icache_alias.py attention:lrintf must pass") and `layout_risk_ms.hi_side_ms = 67` added to hi80 unless `extensions.layout_guard_pass` is true.

## In-sample reproduction (X5 b24 and MoE rows are TRAINING DATA; ROM A is a regression check)
Residual = SIM/measured - 1. v2.2 re-run equals the frozen numbers to the last digit.
| case | measured | old SIM | old resid | SIM v2.3 | new resid |
|---|---|---|---|---|---|
| b24 ctrl_resident | 439.41 | 439.48 | +0.0% | 439.48 | +0.0% |
| b24 x5_pingpong | 843.48 | 520.85 | -38.3% | 850.27 | +0.8% |
| b24 x5_pingpong_sd8 | 853.22 | 520.42 | -39.0% | 857.38 | +0.5% |
| MoE ctrl | 432.05 | 439.48 | +1.7% | 439.48 | +1.7% |
| MoE x3_moe8 | 461.17 | 521.46 | +13.1% | 463.42 | +0.5% |
| MoE x4_moe32 | 466.80 | 530.04 | +13.5% | 472.00 | +1.1% |
| MoE x3_moe8_sd8 | 470.95 | 528.57 | +12.2% | 470.53 | -0.1% |
| ROM A ctrl | 430.32 | 439.48 | +2.1% | 439.48 | +2.1% (unchanged) |
| ROM A X6 | 495.44 | 506.29 | +2.2% | 506.29 | +2.2% (unchanged) |
| ROM A Engram-SD | 440.05 | 446.59 | +1.5% | 446.59 | +1.5% (unchanged) |
Full table: `sim-v23-insample/insample_table.md`. Remaining in-sample misses: SD read term 7.11 vs 9.8 ms measured (CRC in the timed window, known); the 1.7-2.1% ctrl offsets are the open random-weights `act` residual.

## Held-out v3 predictions (SIM v2.3, not run on hardware; ms/token, [lo80, hi80]; hi80 includes +67 layout risk)
| case | ms | interval | key terms |
|---|---|---|---|
| X5 ctrl_resident | 439.5 | [411, 535] | |
| x5g3 (group_depth1, hitops_x5path) | 884.9 | [781, 1055] | core_pi_wait 355.8, maint 78.7, slowdown 5.2, PI busy 459.7, idle 273 |
| x5g3_cr (cpu_read_ranges) | 806.4 | [707, 1051] | maint 0.13 (hi side carries the hitops 78.7) |
| x5g3_ring_cr (ring, 3 slots) | 542.0 | [499, 731] | exposed wait 91.5; PI busy 459.7, idle 81.8; PI-bound floor ~460+compute overlap |
| MoE ctrl_resident | 439.5 | [411, 535] | |
| t2_moe8 (shared 512 + top-2/8 x 256) | 499.1 | [460, 605] | pi_wait 37.7, maint 4.3, expert gemv 75.4 + other 46.2 |
| t2_moe8_cr | 494.8 | [456, 605] | maint 0 |
| x3w_moe8 (shared 256 + top-1/8 x 768) | 481.0 | [438, 591] | pi_wait 24.8, maint 6.5, expert gemv 117.2 + other 50.5 |
Fetch bytes: t2 208,896 B (2 per layer), x3w 626,688 B (1 per layer). Rows with every stage term and label: `sim-v23-heldout-v3-pred/candidate_rows.md`.

## Could not determine / assumptions to check against the v3 builders
1. X5/MoE per-byte CPU coefficient is not mechanism-proven; `cpu_read_ranges` predictions are a lower bound until the v3 sub-timers report.
2. MoE top-2: I assumed the v2.3 contract extends as "issue each fetch in turn, each issue fences the one in flight". That serialises the two fetches of a layer (about 14 ms exposed each, 42 ms per token). If the v3 ROM uses a different issue order the t2 wait changes; check `heldout_moe_v3` once built (untracked dir, not read).
3. Why x4's measured wait (7.13) is below x3's (9.03): not modelled (model gives 9.43 for both, 2.3 ms off).
4. The v3 b24 layer bytes were assumed 1,131,008 B, 8 KiB CPU-read range per X5 layer, 0 for experts; per-token gap between the end of one token and the next start is 0 in the MoE model (token-0 wait is an upper bound by that gap).
5. ROM A Engram-SD measured value is taken from the results note (the strict files carry only the decode window).
