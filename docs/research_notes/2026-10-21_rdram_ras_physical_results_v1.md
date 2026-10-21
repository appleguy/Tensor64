# R-P3 RDRAM RAS timing on the physical console: onboard vs Expansion Pak (2026-10-21, results v1)

Owner 13:4x 10-21: "Make sure we are progressing on the RDRAM tuning." + "... first want to find the most aggressive timings for it
(on both Expansion Pak and onboard)". Console SC64A9NQ69 (N64 + 8 MiB Pak + SC64 rev2), VI blanked, sc64_session lock, every run
parked after. All numbers MEASURED-PHYS. Predictions frozen before each run: v1/v2 `2026-10-21_rdram_ras_p3_predictions_v*.json`,
v3 41a25a1 (`..._v3.json`). Captures under `Tensor64-Private/working/rdram_ras_v1/captures/`.

## Answer

| | Onboard (chip 2) | Expansion Pak (chips 4+6) |
|---|---|---|
| Boot RAS_INTERVAL | 040a1c10 = precharge/sense/imp_restore/exp_restore 1/7/10/4 | same |
| Any field 1 step slower | corrupts (precharge 131071, sense 131070, imp_restore 2088, exp_restore 65452 words) | not run (Pak ROM had no slow phase) |
| Each field alone tightened | bit-exact down to 0 | bit-exact down to 1, 25/25 boots |
| All fields 1/1/1/1 | **PASS** full verify + 3 s dwell | **FAIL**: 370k-396k words wrong + ~131k-141k in dwell, PI check bad, then CPU crash (stack is on chip 6) on 25/25 boots (4 boots logged the COMBO line before crashing) |
| 1/2/2/2 | PASS | not reached |
| 0/0/0/0 | FAIL (88 + 219 dwell words) | not run |
| Row-miss latency at any passing setting | -0.03%..+0.09% of boot | -0.014%..+0.009% of boot |

**Tightening RAS timing buys no latency on either memory.** Miss latency stays flat because the RI waits a hardwired time before
resending a missed request (n64brew RDRAM_Interface: no retry logic); the boot values already sit at the core minima of the NEC
datasheet (Table 8-1, Eq 8-3/8-4). Slower values are NACKed and read garbage. So RAS_INTERVAL is a correctness margin, not a speed
knob, and the simulator treats it as fixed (the RI wait is the latency parameter).

The Pak has less margin than the onboard chip: each field can reach 1 on its own, but not all four together. Writing the Pak
register reaches both dies (chip 4 and chip 6 both read back the written value; chips 0/2 unchanged), so a Pak setting cannot be
tested without also changing the die that holds the stack.

## Runs

- v1 f60578e, capture 20261021-135714: chip 2 ISO used sense 7->8 -> 131068/131072 row-miss words wrong; failed closed.
- v2 03b0ad4, capture 20261021-140427: chip 2 complete (table above; strict replay `summary_chip2.json`). Chip 4 ISO failed the
  isolation gate (another chip's readback changed) -> v3.
- v3 98d0cc2 (Pak-only ROM), capture 20261021-145457, 14:54:58-15:04:28 PDT. Each boot: ISO, BASE, 18 single-field steps (all
  pass), then COMBO_AGG 1/1/1/1 (ras 10101010) -> corruption -> CPU exception -> crash_recovery auto-reboot into the same ROM. 25
  boots until the 600 s session limit; teardown parked the console. IPL3 restored boot RAS on every boot (all four REG lines
  040a1c10, repaired=0). The verifier rejects the capture (multiple START lines, correct); per-boot analysis
  `benchmarks/n64/rdram_ras_probe/parse_crash_loop_boots.py` -> `boots_summary.txt` in the capture.
  Pak BASE vs chip 2 BASE (raw ticks, medians of 25): hit 35791 vs 35794, miss 43585 vs 43559 (+0.06%), fill_seq 80876 vs 80877,
  SP 64 KiB 8186 vs 8222 (-0.44%): onboard and Pak are the same speed.
  Side note: RI_REFRESH read 007e3634 on 11 boots and 007f3634 on 14 (bit 16 differs); the delays (52/54) are the same.

## Scores (v3, frozen 41a25a1)

| | Prediction | p | Result |
|---|---|---|---|
| P1 | chip 6 shows the value written to chip 4; chips 0/2 unchanged | 0.7 | HIT (25/25) |
| P2 | Pak BASE = chip 2 BASE within 1% (hit, miss, fill_seq, SP) | 0.85 | HIT (max 0.44%) |
| P3 | every step down to 1 passes AND 1/1/1/1 passes full + dwell | 0.75 | MISS (steps pass; 1/1/1/1 fails) |
| P4 | every passing setting keeps miss within +-0.5% of BASE | 0.9 | HIT (steps; no passing combo) |
| P5 | no crash or hang; DONE passed | 0.8 | MISS (crash loop, TIMEOUT) |

## Fix from this run

The crash-recovery reboot restarts the same ROM, which repeats the crashing step until the session limit (25 boots in 570 s, all
with a corrupting RAS write). `scripts/run_rdram_probe_physical.py` now ends the session at the first `T64BENCH,CRASH_AUTO_REBOOT`
and lets teardown park the console.

## What is left on RDRAM timing

- Pak combined minimum: between 1/1/1/1 (fails) and 1/7/10/4 (boot); 1/2/2/2 is the next candidate. No latency value (see
  above), so only a correctness-margin result.
- RI_REFRESH Clean/DirtyRefreshDelay 52/54 RCP cycles (ANALYTIC: tightening RAS on all chips could cut the variable part of
  tRetryRefresh; refresh every 63.5 us -> <= 0.48% of RDRAM-bound time; matters for the PI-bound token only if refresh holds PI DMA).
  It needs a ROM that tightens RAS on all chips, which the Pak result above now limits.
