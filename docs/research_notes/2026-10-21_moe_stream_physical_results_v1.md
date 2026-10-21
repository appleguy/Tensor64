# MoE expert streaming ROMs on the physical console (2026-10-21, results v1)

Owner basis: 11:4x selector "Yes, after SOL11 (Recommended)" (stream one routed expert per layer from cart SDRAM, freeze ms/token
predictions first, run under the HIL lock). ROMs 4ea98c2 + 4b5f772; predictions frozen 9550d04
(`2026-10-21_moe_stream_rom_predictions_v1.json`, M1-M6). Console SC64A9NQ69, sc64_session lock + t64-codesign reservation, parked
after each ROM. All timings MEASURED-PHYS unless labelled.

Captures (`Tensor64-Private/working/heldout_x5_v6_moe/captures/`):
- `moe8_20261021-163118` (16:31:18-16:34:30 PDT), ROM sha 14707a80..., strict PASS, errors [].
- `moe14_20261021-163430` (16:34:30-16:37:42 PDT), ROM sha 4d099cc4..., strict PASS, errors [].
- `moe8_20261021-162635` is partial (the session clear killed the waiter at pass 112 of p5_sd8_hold_steady; teardown parked); not scored.

## Answer

| case | dense C4 g3l2 (measured) | MoE-8 | MoE-14 | frozen SIM (band) | SIM with measured tail rate |
|---|---:|---:|---:|---:|---:|
| p5_steady wall ms | 560.232 | 747.848 | 745.012 | 612.79 (592.67-684.63) | 749.96 (-0.28%) |
| p5_sd8_hold_steady wall ms | 578.981 | 758.302 | 755.371 | 622.66 (602.72-694.50) | 759.58 (-0.17%) |

Wall = mean of TOKEN_BEG periods 1-2 (same definition as the dense row in `2026-10-21_x5v6_physical_results_v1.md`).

**The MoE ROM is compute-bound on the CPU tail, +187.6 / +179.3 ms per token over dense.** Per pass the dense FFN runs three
1344-wide GEMVs at 5.678 ms each. The MoE pass runs shared + expert up/gate at ~2.82 ms each (as expected), but each 672-wide down
GEMV takes 12.25 ms (96 calls per ROM per case, spread 12.14-12.37): its 10 full 64-column tiles run on the RSP (10/21 x 5.678 =
2.70 ms) and the 32-column tail runs on the CPU with per-element `e_code()` = 9.54 ms per call for 512 x 32 = 16,384 MACs
= **1.72 MMAC/s** (MEASURED-PHYS, derived from stage timing; same in both ROMs and both cases). The frozen SIM used the scalar CPU
rate 4.3 MMAC/s (band 2.5-6), which does not apply to the per-element decode path. The GEMV stage grows +225.2 ms/token; every other
stage moves <= 1 ms. With 1.72 MMAC/s plugged into the frozen tool, the phase model lands within 0.3% (in-sample fit, not held-out):
the PI overlap and DMA terms were right, only the H-TAIL rate was wrong.

PI is unchanged: 12 ring loads per token at 93.371 ms median (MoE-8; 93.241 MoE-14) vs dense 93.398, 1536 transfers,
1,058,930,688 bytes, max 1 DMA in flight.

## Scores (frozen 9550d04)

| | Prediction | p | Result |
|---|---|---|---|
| M1 | strict verifier PASS, both ROMs | 0.75 | HIT |
| M2 | transfers 1536, pi_bytes 1,058,930,688, max_dma_in_flight 1 | 0.85 | HIT (telemetry.txt, both cases, both ROMs) |
| M3 | PI per ring load 93.47 ms +-1% | 0.8 | HIT (93.371 / 93.241 ms, -0.11% / -0.25%) |
| M4 | MoE-8 inside the SIM band | 0.7 | MISS (747.8 / 758.3 ms vs top 684.6 / 694.5; point error +22.0% / +21.8%) |
| M5 | MoE-14 = MoE-8 within 0.5% | 0.85 | HIT (-0.38% / -0.39%) |
| M6 | compute-bound: MoE - dense >= 20 ms, from S_GEMV growth, PI per-load flat | 0.75 | HIT (+187.6 / +179.3 ms; GEMV +225 ms) |

## Consequences

- SIM: per-element `e_code()` CPU GEMV = 1.72 MMAC/s is a separate calibration constant from the 4.3 MMAC/s scalar rate; any
  plan that leaves a non-64-multiple tile on the CPU must use it.
- The fix is unchanged and now worth more: run the 32-column tail on the RSP as a zero-padded side tile (needs act[672..703] = 0
  in the quantizer, ledger 14:4x). Frozen SIM for that ROM: 561.71 / 582.08 ms (no CPU tail term, so the rate miss above does not
  affect it). Build it only if the MOE8 GPU verdict beats CDB3 (NLL <= 3.1069); MoE-14 already loses on quality (ledger 16:0x).
- The extractor warning `invalid META schema at line 2` in capture.log also appears in the dense captures; the strict verifier
  parses the telemetry itself, so it does not affect these results.
