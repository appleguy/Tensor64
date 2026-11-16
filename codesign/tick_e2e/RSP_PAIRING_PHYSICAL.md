# RSP SU/VU pairing: first physical capture (b-7bk.12.2, t64-hw-sonnet, 2026-11-16)

[MEASURED-PHYS] ROM t64_rsp_pairing_ident_probe.z64 (sha ba904c0b...) ran once on the SC64 console: 2,156 rows, 1,078 pairs, status passed, strict `verify_capture.py` integrity PASS (order, output hashes, completion flags). Capture and verify.json: Tensor64-Private/working/rsp_pairing_ident_probe/run_20261116_1. Single capture, no independent review, no repeat yet. The probe's own verifier certifies integrity only.

[MEASURED-PHYS] Frozen preregistration screen (`rsp_pairing_physical_screen.py`, thresholds untouched): a projection is contradicted when all seven paired residuals share a sign and the median exceeds max(16 ticks, 10% of projection).
- ares_registers_v1: 17 of 152 priced cases contradicted (median |residual| 14 ticks). 135 pass.
- conservative_v1: 24 of 154 contradicted (median 16). Its misses are over-penalties (RAW forwarding: lqv/mtc2/mfc2 raw -81..-103 ticks, dependent second -72..+72), so forwarding and pairing are real and cheaper than the conservative profile.
- ares_registers_v1 misses cluster in control-register moves: ctc2_1_0 and ctc2_1_1 are +122/+124 ticks slower than projected (other ctc2/cfc2 cases +22..24), plus MTC2/LQV WAW (+23..28), same-unit VU-VU (+22), acc_chain_g2, flags_carry_g2, vector_raw_g3 (+17..21).

Use: the Tick RSP pairing parameters should follow ares_registers_v1 except add the CTC2/CFC2 control-move costs above; do not adopt conservative_v1. Open: repeat the capture (only one run), then land the corrected control-move costs into Tick with provenance.

## Control-move detail (same single capture; case = 128 units per loop, ticks are case-minus-null Count)
- ctc2 reg0 variants: measured 99 vs projected 94.5 (fine). ctc2 reg1 variants: measured +121/+123 vs projected -1.5, i.e. ~1 Count tick (about 1.3 RSP clocks) extra per instruction that the pipe model omits; ctc2 reg2 and cfc2 reg0/reg2: +21..22 (about 0.17 tick each); cfc2 reg1 and reg2 variants 1: 0.
- So the omitted cost is concentrated in CTC2 to control register 1 (the compare flags). Tick change when landing: add ~1.0 Count tick (0.95 to 0.97 per instruction at 128 units) to CTC2 reg1 issue, ~0.17 to the other CTC2/CFC2 cases flagged, after a second physical capture confirms. Not landed yet: the repeat capture failed because the console stopped booting ROMs (see CURSOR/INBOX, needs a power-cycle).

## Repeat capture (run_20261116_2, same ROM, after owner power-cycle)
Strict verify PASS. Paired medians vs run 1: median difference 0 ticks, 7 of 154 differ by more than 2, max 20. Frozen screen on run 2: ares_registers_v1 14/152 contradicted (run 1: 17), conservative_v1 20/154 (run 1: 24). Conclusion unchanged and now reproduced: follow ares_registers_v1 plus control-move costs (CTC2 reg1 about +1 Count tick); do not adopt conservative_v1. Per-case differences up to 20 ticks mean single-case residuals under about 20 ticks are within run noise; prefer cases whose residual repeats in both runs when landing costs.
