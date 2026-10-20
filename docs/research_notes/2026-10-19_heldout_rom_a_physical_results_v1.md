# Held-out ROM A physical results: X6 FFN 1344 + Engram-on-SD read term (2026-10-19 20:2x PDT, t64-codesign)

MEASURED-PHYS on SC64A9NQ69 under `sc64_session`. Predictions FROZEN in b7a7b53 (19:58 PDT) before the first console upload
(19:59 PDT). Plan `codesign/tools/heldout_rom_a_x6_sd_plan_v1.json`; SIM `codesign/tools/capacity_candidates_v1.py` @ 0deb92b;
predictions `codesign/results/heldout-rom-a-pred-v1/predictions.json`; build
`/Volumes/NVM/Tensor64-Private/working/heldout_rom_a_x6_sd_v1/builds/20261019_heldout_retry3` (control ROM 26c2c3f6..., X6 ROM
41a13bba...). Protocol: 128-token context, 1 decoded token, 3 interleaved reps of each ROM (control, x6) x 3.

## Runs
- Run 1 (19:59, `captures/20261019_heldout`): rep1_control reached `SAVE_DMA_COMPLETE,DONE` on the console, then the host verifier
  raised `simulator expected fixture is missing sim_source_sha256` (the 10-17 sim_e2e freshness gate f99d23b also fired on the
  SOL5 C-CPU-oracle fixture). Host-side failure, not a console failure; capture kept. Fixed 610ab26; offline strict verify of that
  capture then returned `accepted_bit_exact`.
- Run 2 (20:02-20:11 PDT, `captures/20261019_heldout_run2`, 541 s): status `accepted`; 6/6 ROM runs strict-verified bit-exact
  against the host oracle (token id + full-logit CRC); RDRAM high-water 6,508,800 B (control) / 7,245,104 B (X6) <= 7,597,480 B.
  Console AUX-verified after (`sc64_console_reset.py`: identify SCv2). Logs `captures/hil_run_{1,2}.log`.

## Totals (ms/token, median of 3 reps; reps spread <= 0.06 ms)
| Case | SIM median [80%] | MEASURED-PHYS | Residual (meas - SIM) / meas | Inside 80%? | W2 rule <= 10% |
|---|---|---|---|---|---|
| ctrl_f1024 | 439.48 [411.43, 468.44] | 430.32 (430.31-430.35) | -2.13% | yes | PASS |
| x6_f1344 | 506.29 [469.03, 543.55] | 495.44 (495.43-495.47) | -2.19% | yes | PASS |
| engram_sd | 446.59 [418.20, 475.55] | 440.05 (440.00-440.06) | -1.49% | yes | PASS |

In-ROM deltas (held-out quantities):
| Delta vs ctrl | SIM | My 80% prior | MEASURED-PHYS | Verdict |
|---|---|---|---|---|
| X6 (FFN 1024 -> 1344) | +66.81 | [+50, +80] | +65.12 | inside; SIM -2.6% |
| 8 SD reads in decode | +7.11 (8 x 0.889) | [+6.6, +7.9] | +9.73 (SD window 9.83-9.89; compute -0.15) | OUTSIDE (+37%) |

## Stage residuals (rep 2 decode, ms; full table `captures/20261019_heldout_run2/stage_residuals.txt`)
- gemv: ctrl 212.22 vs SIM 211.82; X6 increment +48.06 vs SIM +49.71 (-3%). The streamed-ACT down projection at 1344 columns
  (the one real extrapolation) is priced correctly.
- act: ctrl 33.61 vs SIM 43.11 (-9.5 ms, -22%); X6 increment +11.18 vs +12.93. This is the whole control residual: the SOL5
  calibration build (L30 weights) spends 9.5 ms more in `act` than this random-weight build. Open: data dependence of the CPU
  SwiGLU path (L30 activations vs uniform random INT4) or a profile difference; check before using `act` for trained weights.
- quant: X6 increment +4.82 vs SIM +1.82 (+3.0 ms under-predicted). Others (norm, attention, head, rope, epilogue) within 0.7 ms.

## SD residual: attributed to the timed window, not to the read
ROM A's `sd_read_eight` times LBA generation + `cart_card_rd_dram` + `e_crc32` of each 512 B sector. `t64_crc32`
(`benchmarks/n64/kernels/utils.c`) is bitwise (8 shift/xor steps per byte, ~25k VR4300 instructions per sector, ~0.3 ms):
ANALYTIC, not separately timed. 9.85 ms / 8 = 1.23 ms per read = 0.889 ms bare read (SD tail probe MEASURED-PHYS, 100k reads)
+ ~0.34 ms checksum. So the SIM's SD read term is not contradicted; a real Engram lookup will add its own per-row CPU work
(dequantize/accumulate) in the same place, which the SIM carries separately as ENGRAM_E2E_MS (not re-tested here). For the
X5 ROM and later SD ROMs: time the read alone and the per-sector CPU work separately.

## Verdict
X6 family: held-out PASS (total -2.2%, delta -2.6%). Engram-on-SD read term in a real decode: total PASS (-1.5%); the read
increment is +37% over the SIM because the window includes a bitwise CRC (attribution ANALYTIC). Simulator follow-ups (not
applied; no refit on one workload): `act` stage weight dependence; `quant` scaling with FFN width.
