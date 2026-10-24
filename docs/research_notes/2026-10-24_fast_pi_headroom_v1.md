# Fast PI headroom beyond (5,4,15,0) 19.46 MB/s (2026-10-24 ~3:0x AM PDT)

**Evidence class:** MEASURED-PHYS for the table (physical N64 + Pak + SC64A9NQ69, `sc64_session`, probe `benchmarks/n64/pi_dom1_soak_probe` set H, capture `/Volumes/NVM/Tensor64-Private/working/pi_timing_sweep_probe/captures/20261024T095358Z_S`, verifier PASS, 64 KiB DMAs, 32 MiB per config, controls bracket every group, 0 bad words at all 6 controls). SOURCE-DERIVED (not a measurement) for the SC64 gateware reading. Owner priority A44.

## Table
| hypothesis | result | evidence |
|---|---|---|
| PGS (page size) is a bandwidth lever | **REFUTED** | (5,4,pgs,0) pgs 15/14/13/12/11 all 19.458-19.462 MB/s; smaller pages only lose: pgs 10 19.437, 9 19.390, 8 19.325, 7 19.166, 6 18.954, 5 18.487, 4 17.646; 0 bad words at all |
| LAT is a lever | **REFUTED** | (5,4,15,0), (4,4,15,0), (3,4,15,0): 19.462 each; earlier LAT 2 gave <= 4 ticks per 64 KiB DMA and 1-2 bad words per 32 MiB |
| A 5-cycle word via (5,3,15,0) is usable | **REFUTED** | 23.003 MB/s but 1387 bad words per 32 MiB (1.7e-4 per 32-bit word); PWD 3 (64 ns /RD low) also failed at RLS 1 (500 bad words, 10-22) |
| The ~7% overhead beyond the strobe time can be removed by PI settings | **REFUTED for PGS, LAT, DMA size >= 16 KiB**; origin UNDECIDED | 6 cycles x 16 ns/word is 20.83 MB/s; measured 19.46 (93.4%). Overhead is 13.8 us per 4 KiB at both timings (256 KiB DMA: 631,196 vs 589,824 strobe ticks; control 828,951 vs 786,432), not tied to PGS (11-15 identical), LAT, or DMA size. It looks N64-side (PI to RDRAM block writeback), unmeasured |
| SC64 gateware limits the /RD pulse width | **SUPPORTED (source reading), UNDECIDED physically** | `fw/rtl/n64/n64_pi.sv` (SC64 branch pinned in n64-research, `n64-reference/flashcarts/sc64/branches/verilator-b37d687e.../`): /RD passes a 2-FF sync (lines 23-49), `read_op` is registered from the falling edge (lines 84-106), `n64_pi_dq_out` is registered on `read_op` (lines 309-337); at the 100 MHz `clk` (`fw/project/lcmxo2/sc64.lpf:217`) that is about 3-4 cycles (30-40 ns) plus pad delay from /RD fall to valid data, consistent with errors at 64 ns low and none at 80 ns. A faster read needs a gateware change (fewer sync stages or a combinational output), i.e. a custom FPGA bitstream on the owner's cart: not attempted, needs an owner decision |

## Reading
(5,4,15,0) at 19.46 MB/s is the practical optimum for stock SC64 gateware: every PI-register neighbour is either identical or slower, and the next cycle count fails. Remaining upside: +7% if the unexplained 13.8 us per 4 KiB can be removed (unknown lever), and up to 5 cycles/word (+20%, 23.0 MB/s) only with faster cart gateware. Production keeps an integrity check on streamed weights. Together with the soak (note 2026-10-24_fast_pi_soak_v1.md: 1.9 GiB, 0 errors at the candidate).

## Addendum 2026-10-24 ~9:4x AM PDT: RLS and SC64 FIFO / SDRAM side (owner then moved priorities away from FPGA work)
**RLS (MEASURED-PHYS).** Probe set R (`benchmarks/n64/pi_dom1_soak_probe`, `make SWEEP_SET=R`), capture `/Volumes/NVM/Tensor64-Private/working/pi_timing_sweep_probe/captures/20261024T162450Z_S` (the runner names every soak capture `_S`; `verify_summary.json` says FAIL only because the verifier expects set S: 11 configs vs 29; the raw `T64BENCH,PI_SWEEP_DONE,pass=1,dom1_bad=0` is the physical result). 64 KiB DMAs, 32 MiB per config, LAT 5, PGS 15, 0 bad words and 0 timeouts in all 11 configs:

| PWD | RLS 0 | RLS 1 | RLS 2 | RLS 3 |
|---|---|---|---|---|
| 4 | 19.466 MB/s (80,800,920 ticks) | 16.74 (93,965,131) | 14.83 (106,080,148) | 13.22 (118,951,310) |
| 5 | 16.74 (93,964,779) | 14.83 (106,080,141) | 13.22 (118,955,466) | 11.99 (131,199,256) |

Each RLS step costs exactly one PI cycle per word, and PWD and RLS are interchangeable (equal PWD+RLS gives equal ticks to within 0.001%). RLS 0 is the register floor, so **RLS as a headroom lever is REFUTED** (already at the minimum; it is not a correctness lever either: RLS 1-3 all read clean).

**SC64 FIFO / SDRAM side (SOURCE-DERIVED, SIM-class arithmetic, no physical test).** Pinned source `n64-reference/flashcarts/sc64/branches/verilator-b37d687ed3456b5a692d32c39b0be1b4caf1cc97/fw/rtl/`: `n64/n64_pi_fifo.sv:16` (`fifo_mem [0:3]`, four 16-bit words); `n64/n64_pi.sv:284-336` (`read_fifo_wait` raised when the FIFO is empty at a read, data out registered from `read_fifo_rdata`); `memory/memory_sdram.sv:27-30` (T_RC 60 ns, T_RCD 15 ns, T_REF 7,812.5 ns, T_RP 15 ns, 100 MHz); `memory/memory_arbiter.sv` (N64 first, other requesters gated while PI SDRAM is active). Cost bound at 96 ns per word: refresh <= 60 ns per 7,812.5 ns = 0.77%; a row change every 2 KiB costs <= 60 ns per 98 us = 0.06%. Together <= 0.83% against a measured 6.6% gap to the 6-cycle ideal (19.466 vs 20.83 MB/s), so **the SDRAM/FIFO side does not explain the 13.8 us per 4 KiB: REFUTED as the main cause, residual ~5.8% still UNDECIDED** (N64-side PI/RDRAM remains the candidate). Firmware (the MCU) is not in the RTL PI read path per the files above; not independently tested: UNDECIDED. Custom gateware stays a note only (owner moved priorities away from FPGA work 10-24).
