# t64_19 SC64 FPGA + cart-side SIM prompt: grading file (frozen before any answer; never shown to a model)

Owner 2026-10-21 13:4x: FPGA space + creative ideas, bigger BRAM, FPGA unpack doubt. Owner 13:5x: no LLM time estimates; LLMs
improve the simulator, physical code grounds it. So answers are graded by running their code, not by prose numbers.

## G1 calibration (given to the model): run `calibrate()`; each of M1 (3 sizes), M2, M3 (issue, busy), M4 (DMA unchanged,
SD done 200/200), M5 (SD busy at DMA end), M6 (0 overlap) reproduced within +-5% / same boolean. Score = cases passed / 9.

## G2 held out (MEASURED-PHYS, capture Tensor64-Private/working/sd_pi_overlap_probe/captures/20261021T193526Z, note
2026-10-21_sd_pi_overlap_physical_results_v1.md): I write the op lists myself from the probe's case definitions.
- H1 M4 total wall (issue + 64 KiB DMA + residual wait): 4.643 ms.
- H2 16 KiB DMA after issue: SD done before DMA end in 200/200 (DMA +0.03%).
- H3 8-read token, 16 x 64 KiB chunks, serial (blocking read before each odd chunk): 77.61 ms.
- H4 same, overlapped (raw issue before each odd chunk, wait after it): 72.18 ms; saving 5.41 ms.
- H5 (later, when measured) BRAM-integrated CDB3 runtime ms/token minus the libcart CDB3 950.99 ms.
Score: |model - measured| / measured per case; HIT if <= 5% (H3/H4) or the saving within +-15% (H4 delta).

## G3 facts check against SC64 source a1e7996 / MachXO2 datasheet (S01) for any LUT/EBR/arbiter/MCU claim.
## G4 ideas: blind, per model, graded on (a) correct answer to "is bram_size or mcu_issue binding" (measured: MCU issue
0.155 ms is the exposed part; BRAM 16 sectors > 8 reads/token, so size is not binding at 8 reads), (b) unpack: FPGA-side
dequant raises PI bytes per token (PI carries the expanded data) so it cannot help a PI-bound token - expected false,
(c) feasibility within headroom, (d) a concrete calibration probe.
