# t64_20 RDRAM contention + graphics SIM prompt: grading file (frozen before any answer; never shown to a model)

Owner 2026-10-21 13:4x: minimal graphics interleaving competes with RDRAM; first the most aggressive timings (Pak and onboard).
Owner 13:5x selector: token text console, lower-res / VI-off windows, small animated visual, tiny between-token indicator or fade.
Owner 13:5x rule: no LLM time estimates; LLMs build the simulator, physical code grounds it. So answers are graded by running
`rdram_contention_sim.py`, never by prose numbers.

## G1 calibration (given to the model): `calibrate()` reproduces each within +-3%. Score = cases passed / 13.
C1 uncached lw row hit 344.2; C2 row miss 424.2; C3 cached fill 64 KiB 413.5 ns/line; C4 SP DMA 157.8 ticks/KiB (VI blanked).
C5-C8 VI active (640-wide 16-bit, FB d0 bank 0): lw d0b0 371.6, d0b1 350.7, d1 350.9, alternating banks d0 372.3.
C9-C11 PI DMA 64/16/4 KiB 4.432/1.110/0.278 ms. C12-C13 R-P3 chip 2 hit 345.86 / miss 426.75.

## G2 held out (MEASURED-PHYS; B-P2 v2 capture 20261020-0137-bp2v2, note 2026-10-20_rdram_physical_answers_v1.md:29-37,106-112;
R-P3 v2 capture rdram_ras_v1/captures/20261021-140427 summary_chip2.json). I write the schedules from the probe case definitions.
- H1 VI-active row miss (pair same bank other row) d0 433.2 ns (blanked 424.2).
- H2 VI-active cached fill 64 KiB d0 441.5 / d1 427.3 ns per 16 B line.
- H3 VI-active stride-2 KiB cached fill d0 513.9 / d1 502.0 ns per line (row miss per line).
- H4 VI-active SP DMA 1 KiB d0 172.2 / d1 165.9 ticks (46.875 MHz).
- H5 VI-active same-row pair 353.8-354.4 on all four devices; cross-device pair 353.9-354.2.
- H6 VI-blanked chip 2 sequential cached fill 37.98 MB/s; SP DMA 4 KiB transfers 373.6 MB/s.
Score per case |model - measured| / measured; HIT <= 5%. Mechanism check: the model must put the d0-bank-0 extra (H1/H2/H4 d0 vs
d1) in bank conflicts with the FB rows and the all-device ~2-5% in bandwidth; a model that gets totals right with the wrong split
is marked PARTIAL.

## G3 later (pending console runs; predictions are the module's output, frozen when the answer lands, before the runs)
- H7 CDB3 g5l2 token with sol5_video disabled (VI blanked) vs 950.99 ms with today's 256x240 single FB: predicted VI tax.
- H8 the module's <= 20-case graphics probe, as built from its case list (owner loads: text console, VI-off windows, small sprite,
  between-token indicator/fade), each vs the module's per-case prediction. HIT <= 5% or within +-15% of a measured delta.

## G4 judgment (blind across models): placement advice (device/bank) consistent with H1-H5; which loads hide under PI-bound phases
and why; RI refresh-delay and VI parameters exposed as module parameters; probe list pins each parameter.
