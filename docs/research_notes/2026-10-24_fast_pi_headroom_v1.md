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
