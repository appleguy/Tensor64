# Held-out ROM A: frozen SIM predictions (X6 FFN 1344 + SD reads) - 2026-10-19 19:58 PDT, t64-codesign

FROZEN BEFORE ANY CONSOLE RUN. Simulator `codesign/tools/capacity_candidates_v1.py` at 0deb92b (SOL5-calibrated stage table,
v2.2 terms); plan `codesign/tools/heldout_rom_a_x6_sd_plan_v1.json` (worker A, c8c3ed2); output
`codesign/results/heldout-rom-a-pred-v1/predictions.json` (private). ROMs: control 26c2c3f6... (ctrl_f1024 + engram_sd),
X6 41a13bba...; build `/Volumes/NVM/Tensor64-Private/working/heldout_rom_a_x6_sd_v1/builds/20261019_heldout_retry3`.
Protocol: 128-token context, 1 decoded token, 3 interleaved reps per case, random INT4 packs (seed 20261019).

| Case | SIM ms/token (median [80%]) | Delta vs ctrl (SIM) | My 80% prior on the delta | Main stage changes (SIM) |
|---|---|---|---|---|
| ctrl_f1024 | 439.48 [411.43, 468.44] | - | - | in-sample shape (SOL5 MEASURED-PHYS 439.815 with L30 weights) |
| x6_f1344 | 506.29 [469.03, 543.55] | +66.81 | [+50, +80] | gemv 211.82 -> 261.53, act 43.11 -> 56.05, quant 19.19 -> 21.02, epilogue 16.76 -> 19.10 |
| engram_sd | 446.59 [418.20, 475.55] | +7.11 | [+6.6, +7.9] | + sd_random_read 7.11 (8 x 0.889) |

Pass rule (W2 finish line): |measured - SIM median| / measured <= 10% on each case's total ms/token. Also reported, not pass/fail:
in-ROM delta vs ctrl against the SIM delta and my prior; per-stage residuals where the ROM logs them.
Scope: the Engram family check here covers only the SD read term inside a real decode (this SOL5 core has no Engram v2 path; SD
data never enter the oracle-checked vector). The Engram compute term (ENGRAM_E2E_MS 8.070) comes from the L110 physical
measurement and is not re-tested here. X6 down projection uses the streamed-ACT path (1344 > 512 cached columns): the stage table
has no X6-width held-out point, so x6_f1344 is the real extrapolation test.
