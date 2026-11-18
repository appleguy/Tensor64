# RDP TLUT dequant probe (b-5fbif.4) — failed functional gate; pairing partially fitted

Status: ROM built (benchmarks/n64/rdp_tlut_dequant_probe). The Ares functional run is inconclusive: every mode read back all-zero output (out0=00000000), with cache writeback/invalidate already in place.
- Silicon also produced zero output with this probe, so the zero-fill failure is not evidence of an Ares-only limitation. Root cause remains open.
- Raw logs: /Volumes/NVM/Tensor64-Private/results/rdp_tlut_dequant_probe/ares_20261118T011915Z.log
- Ares RDP timings (copy ci4 191 Mtexel/s, ci8 112; 1-cycle ci4 125, ci8 103; combiner 74) are not physical; do not use them.

## What the ROM measures
- 256x64 CI8 and CI4 codes go through an arbitrary 256-entry RGBA16 TLUT into an RGBA16 surface in RDRAM.
- Modes: copy and 1-cycle (combiner TEX, no dither). Plus a speculative combiner TEX0*PRIM(0x80) row as an 8-bit multiply.
- Timing is a slope over 1 vs 5 blits. Exactness is out == pal[code], or the combiner oracle for the multiply row.

## RDRAM cost against RSP unpack (analytic, independent of the run)
- RDP path, per weight: read the code (CI4 0.5 B, CI8 1 B), write 2 B, then the RSP DMAs the 2 B back in. Total 4.5 B (CI4) or 5 B (CI8).
- RSP LPV/luv unpack reads 0.5 B (W4) or 1 B (W8) once. The RDP path therefore costs 5-9x more RDRAM traffic.
- RSP side (slice 1, Ares): the w16 kernel (1.43 cyc/8 MACs) is only 9% cheaper than w4_xd (1.57). Offloading the unpack to the RDP saves under 10% of RSP time while multiplying RDRAM traffic.
- Falcon is PI-bound (2629 ms PI vs 834 ms RSP per token), so neither saving shows at token level.
- Non-uniform codebooks through the palette are the remaining argument. Slice 1 shows companded 4-bit is already free under PI on the RSP.
- No throughput credit for streamed Falcon. Any RDRAM-resident candidate needs a functionally exact, contention-measured tradeoff; the idealized 120.7 MMAC/s RSP anchor is not a measured TLUT break-even.

## Silicon TLUT capture — rejected

`Tensor64-Private/results/rdp_tlut_dequant_probe/sc64_20261118T0513Z/capture.log`:
all four copy/1-cycle CI4/CI8 rows read zero at the start and mismatched all
16,384 pixels per row. The combiner row crashed the RSP queue and the capture
has no END marker. None of the recorded rates qualify as dequant throughput.
No console retry until offline Ares produces nonzero fill and exact per-row
CRC, and the owner separately releases hardware use. PI contention and TMEM
staging are unmeasured.

## SCO-191 pairing reconciliation — opt-in profile only

The matching probe is [rsp_pairing_ident_probe](../../benchmarks/n64/rsp_pairing_ident_probe/REPORT.md).
The two retained captures and ROM SHA are documented in
[RSP_PAIRING_PHYSICAL.md](../../codesign/tick_e2e/RSP_PAIRING_PHYSICAL.md)
and [the pipeline profile](../../codesign/pipeline/README.md).
Commit `bbf06f678` already fitted the CTC2 WAR rule in the **opt-in**
`ares_registers_v2` profile. The unchanged frozen screen scores 17 → 16 and
14 → 13 contradicted cases out of 152 priced on runs 1 and 2. These are
calibration captures, not holdouts or a change to the default production Tick
configuration.

For `control_ctc2_1_0` and `control_ctc2_1_1`, residual is median paired
Count delta minus projection. Both project -1.5 ticks in v1 and +94.5 in v2:

| Capture | Measured medians (0 / 1) | v1 residuals | v2 residuals |
|---|---:|---:|---:|
| run 1 | 121 / 123 | +122.5 / +124.5 | +26.5 / +28.5 |
| run 2 | 122 / 119 | +123.5 / +120.5 | +27.5 / +24.5 |

Residuals remain on raw paired deltas; substituting the upper polling-mode null
does not erase them. The HUD/console wedge remains unresolved. Do not fit away
polling uncertainty, promote v2 to default Tick, or claim the wedge fixed.
