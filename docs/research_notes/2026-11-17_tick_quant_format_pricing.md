# Tick quant format pricing (b-nw4x0), 2026-11-17

Scope: Monad 57M and Falcon-H1-Tiny-90M, context 64, CPU-only Tick. Table: `codesign/event_sim/results/tick_quant_format_per_token_v1.{json,md}`. Model: `quant_decode_cost.kernel_breakdown` / `format_table`.

## Result (ms/token, weight resources overlapped, plus attention and Falcon Mamba)
| model | W8 LPV | W16 Q15 | W4 g32 RSP | W4 CPU-dequant |
|---|---:|---:|---:|---:|
| Monad | 4778 | 7667 | **3486** | 13743 |
| Falcon-H1-Tiny | 5787 | 10445 | **3725** | 20209 |

Fastest for both models: **W4 g32 with RSP unpack**.

## Why
- All three RSP-native formats are PI-bound (FLOOR, 2.4078 ticks/B). Bytes decide: W4 g32 4.5 b/w, W8 8.05, W16 16.
- RSP compute is 330-830 ms, below PI in every RSP-native case, so W4 unpack cost (anchor 0.518 + 0.0547 cyc/MAC) is hidden.
- W4 CPU-dequant: PI is the same as W4, but the VR4300 must read packed bytes and write Q15 to RDRAM (12.2 MB/s best measured CPU rate; 7 MB/s low). CPU time is 12-33 s/token, and Q15 SP DMA doubles to W16 volume. It loses by 3-5x.
- Falcon Mamba events stay MEASURED-PHYS full precision (332 ms), priced separately; attention is SIM-TICK.

## Labels and uncertainty
- PI term: FLOOR, MEASURED-PHYS rate, bytes exact from shapes.
- SP DMA: MEASURED-PHYS 65.6 MB/s x 1.0427 (PI+SP slowdown), extrapolated to token bytes. **Superseded 2026-11-17 (b-5fbif.12):** now 365.53 MB/s x 1.0785; see `2026-11-17_cpu_data_path_probe.md`.
- RSP: W4 g32 anchored on MEASURED-PHYS 0.518 cyc/MAC; W8/W16 from the 2026-10-19 cycle ledger, EXTRAPOLATED, +/-30%. The frozen ANALYTIC W8 figure (0.962) would not change the ranking (RSP 872 ms < PI 2928 ms).
- CPU dequant: EXTRAPOLATED from CPU read/modify/write rates, +/-70%; no dequant probe exists. Ranking holds across its whole range.
- Triple PI + SP + CPU contention is unmeasured; the overlap column is a lower bound, serial an upper bound.
- No dual-issue credit was given to W4 unpack; it would not change the bound (PI).

## Caveat
Absolute ms/token are seconds-scale: PI streaming of all weights dominates. Ranking is robust; absolute values need a PI-contention probe for the CPU-dequant case.
