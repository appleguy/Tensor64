# A2 CDB3-MoE at fast PI DOM1: held-out n=3 result (2026-10-24, 00:2x AM PDT)

Owner: t64-codesign. Labels: SIM-TICK = Tick prediction; MEAS-PHYS = physical console capture. No freeze edited, no refit, Sum untouched.

## Verdict (official freeze v1, `a2_pifast_v1`, n=3 rounds a2c r1-r3 vs a2f r1-r3, scorer `codesign/tools/score_paired_batch_v1.py --kind pifast`)

| case | A ctrl MEAS-PHYS (SIM) | B fast MEAS-PHYS (SIM) | paired delta MEAS-PHYS | SIM-TICK delta | SIM minus MEAS | gate (10% of measured) |
|---|---|---|---|---|---|---|
| p5_steady (no SD) | 936.766 (936.145) | 885.294 (895.099) | **-51.469** (rounds -51.543 / -51.469 / -51.453) | -41.046 | **+10.423 ms (20.3%)** | **FAIL** |
| p5_sd8_hold_steady | 956.457 (956.385) | 913.856 (911.128) | **-42.601** (rounds -42.601 / -42.614 / -42.547) | -45.258 | -2.656 ms (-6.2%) | **PASS**; B hold wall error 0.30% PASS |

**The p5 miss reproduces.** n=2 gave +10.46 ms, n=3 gives +10.42 ms; the three measured rounds spread 0.09 ms, about 100x smaller than the miss. The v1 freeze is not repaired by more data; its p5 verdict stays FAIL.

## Structure check (freeze v2 `a2_pifast_v2_passend`, sha 62fe7f9c, NOT the official verdict)

v2 = v1 with the ROM-order router fix (`forced_at="pass_end"`, commit e4370bb7), derived post-hoc from a2f_r1/r2 + a2c_r1/r2 and committed before a2f_r3/r3b and a2c_r3 were read. Same n=3 captures: p5 SIM delta -54.226 vs MEAS-PHYS -51.469, error **-2.757 ms (-5.4%) PASS**; hold unchanged (-2.656, PASS). Reading: the +10.4 ms miss was the router-block placement; the fix holds on three more rounds of the same ROM pair. It is a repeat of the same builds, so it supports the mechanism but is not an independent held-out ROM.

## Remaining common bias (new, small, same sign in both cases)

Fast ROM wall, MEAS-PHYS minus SIM-TICK: hold **+2.73 ms**, p5 under v2 **+3.37 ms**; control ROM: +0.07 / +0.62 ms. So Tick (v2) runs the fast ROM about 3 ms/token too fast in both cases while the control is right. HYPOTHESIS, untested: a per-load cost that exists only in the fast-PI ROM (DOM1 reconfigure and status poll with interrupts off, ~37 loads/token, would be ~80 us per load) that Tick's calibrated ISR/issue costs scale away with the PI ratio. Next check is on traces, not a refit: compare PI issue-to-first-byte and ISR spans in a2f vs a2c captures.

## Capture and verifier record (honest)

- a2f_r3 (2026-10-22 15:57 PDT) and a2f_r3b (2026-10-23 23:47-23:54 PDT, a re-run after r3 was thought lost) both finished on the console and both crashed the strict verifier with `TypeError: 'function' object is not subscriptable` at `verify_heldout_x5_v6.py` (the SD LBA check returned the stand-in `lookup` function instead of calling it; a2f_r1/r2 ran on an older verifier that did it right). Fix + test: commit 6e2313ba. Both captures re-verify **strict PASS offline**, so r3 and r3b are valid captures; originals untouched. The extractor line "invalid META schema at line 2" is benign (also in passing captures).
- The all-zero SD sector at j=7 in the r3b log is in the stand-in table; the host oracle CRC matched the device.
- a2c_r3: captured 2026-10-24 00:01-00:07 PDT (07:00:54-07:07:12Z), strict PASS, console parked, no reset needed.
- Primary score uses original a2f_r3; sensitivity swaps in a2f_r3b (relabelled a2f_r3, scorer pairs by `label.split("_r")[1]`): p5 -51.469 / -2.757 (v2) and hold -42.601, identical medians, third round -51.385 instead of -51.453.
- Scorer inputs (derived, no raw copy): Private `working/heldout_x5_v6_a2moe/score_inputs_v1/` (README inside). Score JSONs sha256 prefix: primary v1 3c9ad097, primary v2 612d1d97, sens-r3b v1 a6b0f54c, sens-r3b v2 ee06d77b. Freeze file sha256: v1 f14850cc, v2 62fe7f9c.

## What this changes

1. The A2 fast-PI result stays "v1 FAIL on p5 (reproduced), hold PASS"; the structure fix is credited only as a v2 check. Tick's default stays `forced_at="token_end"`; v2 callers opt in.
2. Open Tick item: the shared ~3 ms fast-ROM bias above, and the ChatGPT hook-order audit (20261023-232037-07ad) checks for other order mismatches of the same kind.
