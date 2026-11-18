# CPU data path in and out of the VR4300: merged console, Ares and Tick results (b-5fbif.5 + b-5fbif.9, synthesis b-ypwr3)

**Q15 follow-up 2026-11-18:** new `q15_mac` row performs 16,384 signed 16×16 MACs into a 64-bit accumulator, with correctness checks and solo/+PI+SP contention modes. Ares functional run: 595 samples, `ok=1,fail=0`; all seven Q15 checks passed in both modes, with PI busy at end and SP DMA progressing in +PI+SP. ROM SHA-256 `4560af8b1b99fbc6bd8e4bb88e1a7e173b5dc5006d60fd1c855afb9eba1ffe55`. This is emulator functional evidence only; silicon MMAC/s waits for console recovery.

**Status (2026-11-18):** every probe row is measured on the physical console, alone and under +PI, +SP DMA, +SP compute and +PI+SP (3 repeats, fail=0). CPU roles are ranked with a Tick price each, recomputed from the console rates. This note merges two studies of the same owner question:
- **Promo run** (b-5fbif.9, Claude API promo, `web-anthropic-credit`): probe ROM, Ares verification, pre-run predictions and the first CPU-role Tick prices. Commits `2ed156ce8`, `1bc958b54`, `84504c0ac`, `a8d4a7352`, `23d25daa1`. The original text is this file at `23d25daa1`.
- **Lead run** (b-5fbif.5, tensor64-lead): two physical console captures by t64-console (`aaa465c42`, then corrected ROM `5e6448e0d`), the lead disposition of the data-check failures, and the numerics design study §0–§1 (`18f6ab679`, `2026-11-17_n64_numerics_design_study.md:19-43`).

The console-only supplement `2026-11-17_cpu_data_path_probe_console.md` is folded in below (Table P1 and the run-0 facts) and now carries a pointer back to this note.

Owner question (transcript `f3ae33ac-…jsonl:36127`): can the CPU help with cache-only operations or bulk DMA instead of byte-level writes? First measure the fastest ways data gets into and out of the VR4300, on the console, then reconsider CPU roles.

## Labels and source keys

Labels: **PHYS** = physical N64 + SC64 console. **EMU** = Ares 0.148.0, functional only, never timing evidence. **HOST** = PC/host computation (the study's [PC]). **TICK** = Tick event simulator or SIM-TICK term. **ANALYTIC**/**PROJ** = hand estimate or projection. Columns of different labels are never mixed in one cell.

| key | what | where |
|---|---|---|
| [PROMO] | promo note, Ares run, role prices | this file @ `23d25daa1`; `/Volumes/NVM/Tensor64-Private/results/20261117-cpu-data-path-probe-ares-1bc958b5/`; run summary `/Volumes/NVM/AI_Agent_Runtime/web-runs/anthropic-credit-20261116/runs/b-5fbif.9-promo1.json` (77 turns, $4.48 accounted) |
| [C1] | console run 0, ROM sha256 `21d44979…a1cf`, build ID `abda8f52`, 1 repeat | b-5fbif.5 comment t64-console 2026-11-17 22:01; `aaa465c42` (`_probe_console.md`); `/Volumes/NVM/Tensor64-Private/results/20261117T215503Z-cpu-data-path-probe/` |
| [LEAD] | lead disposition of the run-0 failures | b-5fbif.5 comment 2026-11-17 22:08 |
| [C3] | corrected console run, ROM sha256 `7aca0815…c6e6d`, 3 repeats pooled (3×7 reps), n=1680, 126 expected-invalid, fail=0 | b-5fbif.5 comments t64-console 22:24 and 22:27; ROM change `5e6448e0d` (rebased from `f6d4ed3c7`); `/Volumes/NVM/Tensor64-Private/results/20261117T222206Z-cpu-data-path-probe-corrected/aggregate.{json,md}` |
| [NUM] | numerics design study §0 budget table, §1 CPU paths and roles, bottom line 6 and 8 | `2026-11-17_n64_numerics_design_study.md` @ `18f6ab679`, lines 14, 16, 21-30, 34-43; b-5fbif.5 comments t64-numerics-design 22:43 and 2026-11-18 01:12 |
| [RP] | CPU-role prices re-run on [C3] console rates (this synthesis) | `price_cpu_roles.py --emu …ares_analysis.json --phys …corrected/aggregate.json`; output `/Volumes/NVM/Tensor64-Private/results/20261118-cpu-role-prices-phys/cpu_role_prices.{md,json}` |

## Bottom line

1. **The CPU's bulk paths are cache-line paths, and Create Dirty Exclusive is the fastest way out.** Solo PHYS [C3]: cache line fill (ld_line) 36.22 MB/s in; CDE+SD 67.90 MB/s into cache, 40.19 MB/s when written back to RDRAM (cde_sd_wb); HWBI forced writeback 64.58 MB/s; uncached LD 19.07, LW 9.76. CDE is 3.25× a normal write-allocate store (20.91) and 1.87× the line-fill rate. So yes: the CPU can avoid byte-level read-modify-write. A full copy (copy_cde) runs at 20.23 MB/s, above the 12.2 MB/s best RMW rate Tick uses (`codesign/event_sim/quant_decode_cost.py:109`).
2. **SP DMA, not PI, is what slows the CPU.** +PI costs RDRAM streams 4.5–8.1%; +SP DMA costs 1.52–3.06×; +PI+SP 1.61–3.15× [C3]. An RSP running code with no DMA costs the CPU nothing (+SP compute equals solo to ±0.4%). Cache-resident work (ld_warm 269.66 MB/s) is untouched by any load.
3. **PI is insensitive to CPU load; SP DMA is not.** PI in the window holds 18.88–19.22 MB/s under +PI and 18.39–19.04 under +PI+SP (−4.2% from SP DMA). SP DMA 2 KiB back to back runs 365.53 MB/s with the CPU idle, but 164–225 MB/s while the CPU streams RDRAM [C3]. Tick's 65.6 MB/s SP DMA is 2.3–5.5× below these rows [NUM:29].
4. **Two physical correctness rules.** The CPU LW and SW test rows both fail data checks while an SP DMA runs, even in a non-overlapping DMEM range; with the SP running and no DMA, both stay correct. CPU reads of cart space during a PI DMA return wrong data, but the DMA payload itself stays correct. Rules: the CPU touches DMEM only between SP DMAs and never reads cart during a PI DMA [C1, C3, LEAD].
5. **The CPU should not touch the weight stream.** CPU W4→int16 dequant costs 55.4 CPU cycles per 8 weights [NUM:38, PHYS], against 21.8 available at the PI rate. Entropy coding gains at most 0.26 bpw (W4 GPTQ 3.739 bits/code, HOST) → ≤152 ms/token, ~50 reachable [NUM:39, PROJ]. Both studies reject CPU entropy decoding and CPU dequant, for different reasons (see "Where the two runs disagree").
6. **CPU roles worth having scale with activations and KV, not weights, and overlap the PI stream.** Ranked prices are below. The largest priced lever, CPU attention over INT8 KV (−574 to −248 ms/token, Monad, [RP]), conflicts with the numerics study's choice of 16-bit Q15 KV on the RSP for Falcon. It stays open as follow-up 2 (b-5fbif.13).

## Probe ROM

Source `benchmarks/n64/cpu_data_path_probe/`: `main.c` (rows and driver), `rsp_dma_loop.S` (SP DMA load generator), `rsp_compute_loop.S` (SP compute, no DMA; added in `5e6448e0d`), `Makefile`, `append_payload.py` (2 MiB deterministic cart payload at cart `0x10200000`), `run_ares.py`, `run_physical.py` (console lane only), `analyze_log.py`, `price_cpu_roles.py`, `test_analyze_log.py` (3 tests at `1bc958b54`, 4 at `5e6448e0d`). ROM builds are 4 MiB including the payload, and build outputs are not in git. ROM hashes per run: Ares `1bc958b5` build sha256 `d3e2d4c709c522b822c75368246e7de935f7dabb147e8af4b8e41b33f5cc4719` [PROMO]; console run 0 `21d44979597ca87b2356300273384ed6a1b2443dfe50929cca9210561a37a1cf` [C1]; corrected `7aca0815247f8aa3727a9da408a8194646d75ad5971d24a188db1a16bc4c6e6d` [C3].

Each row runs 7 reps under each condition:
- **solo**
- **+PI**: a 512 KiB cart→RDRAM DMA at DOM1 (5,4,15,0), issued before each rep. The ROM checks that the DMA is still busy at the end of the window and checks the payload (`main.c:323-324`, required for a good sample at `main.c:364`).
- **+SP DMA**: `rsp_dma_loop` queues 2 KiB RDRAM→DMEM[0x800] DMAs back to back over a 64 KiB ring. It issues the next DMA as soon as DMA_FULL clears, and it never touches DMEM 0x000–0x7EF (`rsp_dma_loop.S:3-7`).
- **+SP compute** ([C3] only): `rsp_compute_loop` keeps the RSP busy with no DMA. This separates RSP activity from SP DMA traffic.
- **+PI+SP**: PI DMA plus SP DMA. This is the previously unmeasured triple contention.

Timing uses CP0 Count with interrupts masked. Cache maintenance, DMA issue and validation all happen outside the timed window. Read rows check a checksum. Write rows read RDRAM back uncached. HWBI rows read RDRAM **without** flushing first, so a writeback that did nothing would fail. Debug output uses (5,5,15,1) timing and runs only while PI is idle. The DMA-side rate per window comes from the SP DMA count × 2 KiB and the PI_DRAM_ADDR delta. Ares does not advance PI_DRAM_ADDR mid-DMA. The corrected ROM labels dmem_lw/dmem_sw under +SP and +PI+SP (`sp_dmem`) and cart_lw under +PI and +PI+SP (`cart_pi`) as EXPECTED INVALID instead of aborting (`main.c:359-365`).

| row | what (bytes counted) |
|---|---|
| idle | CPU spins on Count 2 ms, no data access; gives the DMA-side baseline |
| ld_warm | cached LD, 4 KiB resident, 16 passes (64 KiB) |
| ld_cold | cached LD of every doubleword, 64 KiB cold: line fill with all bytes consumed |
| ld_line | cached LD of one doubleword per 16 B line, 64 KiB: pure D-cache line-fill rate |
| sd_alloc | cached SD of every doubleword, 64 KiB cold: write-allocate fill plus victim writeback |
| cde_sd | CACHE Create Dirty Exclusive (op 0x0D) plus 2 SD per line, 64 KiB: no fill on write |
| hwbi_8k | CACHE Hit Writeback Invalidate (op 0x15) over 8 KiB of dirty lines: forced writeback |
| cde_sd_wb | CDE plus SD, then HWBI per 4 KiB chunk, 64 KiB: explicit bulk write-out |
| copy_cde | cold cached LD source into CDE plus SD destination, 64 KiB copied (in and out) |
| unc_ld / unc_lw | uncached (KSEG1) 64-bit / 32-bit RDRAM reads, 16 KiB |
| unc_sd / unc_sw | uncached 64-bit / 32-bit RDRAM writes, 16 KiB |
| dmem_lw / dmem_sw | CPU 32-bit reads / writes of SP DMEM 0x000–0x3FF, 16 passes (16 KiB) |
| cart_lw | CPU 32-bit reads straight from cart space (`0xB0300000`, DOM1 5,4,15,0), 16 KiB |

## Results: CPU-side rates (decimal MB/s, median)

### Table P3: physical console, corrected ROM, 3 repeats pooled [C3]

INV = EXPECTED INVALID (data wrong; the timing is not a data-path rate). The "× vs solo" columns are solo ÷ condition, computed here from the same cells.

| row (PHYS) | bytes | solo | +PI | +SP DMA | +SP compute | +PI+SP | +PI × | +SP DMA × | +PI+SP × |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| idle | 0 | n/a | n/a | n/a | n/a | n/a | – | – | – |
| ld_warm | 65536 | 269.66 | 269.66 | 269.66 | 269.66 | 269.66 | 1.000 | 1.000 | 1.000 |
| ld_cold | 65536 | 33.07 | 31.22 | 18.98 | 33.08 | 18.37 | 1.059 | 1.742 | 1.800 |
| ld_line | 65536 | 36.22 | 34.62 | 23.80 | 36.21 | 22.47 | 1.046 | 1.522 | 1.612 |
| sd_alloc | 65536 | 20.91 | 19.80 | 13.01 | 20.92 | 12.67 | 1.056 | 1.607 | 1.650 |
| cde_sd | 65536 | 67.90 | 63.45 | 29.35 | 67.83 | 28.53 | 1.070 | 2.313 | 2.380 |
| hwbi_8k | 8192 | 64.58 | 60.18 | 26.83 | 64.35 | 26.17 | 1.073 | 2.407 | 2.468 |
| cde_sd_wb | 65536 | 40.19 | 38.46 | 21.48 | 40.21 | 20.88 | 1.045 | 1.871 | 1.925 |
| copy_cde | 65536 | 20.23 | 19.16 | 12.42 | 20.23 | 12.06 | 1.056 | 1.629 | 1.677 |
| unc_ld | 16384 | 19.07 | 18.08 | 11.93 | 19.08 | 11.26 | 1.055 | 1.598 | 1.694 |
| unc_lw | 16384 | 9.76 | 9.22 | 5.96 | 9.77 | 5.64 | 1.059 | 1.638 | 1.730 |
| unc_sd | 16384 | 37.46 | 34.88 | 13.32 | 37.49 | 12.95 | 1.074 | 2.812 | 2.893 |
| unc_sw | 16384 | 20.36 | 18.84 | 6.66 | 20.36 | 6.47 | 1.081 | 3.057 | 3.147 |
| dmem_lw | 16384 | 11.87 | 11.85 | 0.69 INV | 11.87 | 0.64 INV | – | – | 18.510 (ROM) |
| dmem_sw | 16384 | 35.70 | 35.56 | 33.38 INV | 35.70 | 33.66 INV | – | – | 1.061 (ROM) |
| cart_lw | 16384 | 4.85 | 13.11 INV | 4.82 | 4.85 | 12.84 INV | – | – | 0.378 (ROM) |

### Table P1: physical console run 0 (1 repeat, superseded by P3; folded from `_probe_console.md`) [C1]

Facts from run 0: 448/448 sample records, 7 reps per row and condition. The runner validation failed at repeat 0 (`done ok=0, fail=28, conflict_bad=14`) and aborted before repeat 1. The 28 failures are dmem_lw and dmem_sw × (+SP, +PI+SP) × 7 reps. cart_lw +PI and +PI+SP gave 14 PI-bus conflict mismatches. The first upload timed out at `sc64deployer list`; a reset verified SCv2 and parked it, and the measured run then captured and parked cleanly. `make test && make`: 3 analyzer tests passed.

| row (PHYS) | bytes | solo | +PI | +SP | +PI+SP | PI+SP CPU time vs solo |
|---|---:|---:|---:|---:|---:|---:|
| idle | 0 | n/a | n/a | n/a | n/a | - |
| ld_warm | 65536 | 267.32 | 266.74 | 265.12 | 263.85 | 1.013x |
| ld_cold | 65536 | 33.07 | 31.21 | 18.60 | 18.26 | 1.811x |
| ld_line | 65536 | 36.22 | 34.54 | 23.66 | 22.41 | 1.617x |
| sd_alloc | 65536 | 20.92 | 19.79 | 13.01 | 12.42 | 1.685x |
| cde_sd | 65536 | 67.94 | 63.46 | 29.46 | 28.42 | 2.391x |
| hwbi_8k | 8192 | 63.72 | 59.31 | 26.63 | 25.69 | 2.481x |
| cde_sd_wb | 65536 | 40.19 | 38.42 | 21.45 | 21.04 | 1.910x |
| copy_cde | 65536 | 20.23 | 19.16 | 12.41 | 11.89 | 1.701x |
| unc_ld | 16384 | 19.07 | 18.07 | 11.85 | 11.19 | 1.704x |
| unc_lw | 16384 | 9.77 | 9.21 | 5.93 | 5.60 | 1.744x |
| unc_sd | 16384 | 37.45 | 34.80 | 13.37 | 12.88 | 2.908x |
| unc_sw | 16384 | 20.35 | 18.82 | 6.67 | 6.44 | 3.160x |
| dmem_lw | 16384 | 11.87 | 11.85 | 0.68 (DATA BAD) | 0.63 (DATA BAD) | 18.813x |
| dmem_sw | 16384 | 35.70 | 35.56 | 33.28 (DATA BAD) | 33.55 (DATA BAD) | 1.064x |
| cart_lw | 16384 | 4.85 | 13.10 (conflict: data bad) | 4.83 | 12.93 (conflict: data bad) | 0.375x |

P1 and P3 agree to within 0.5% on every valid cell except ld_warm. Run 0 shows 267.32→263.85 (1.013×), while the pooled run shows 269.66 flat (1.000×). P3 is better supported: it has 3× the samples and fail=0, and its +SP compute control isolates the effect. The study's §1 path figures ("warm LD 267→264", [NUM:37]) quote P1.

### Table E: the same rows in other sources (Ares EMU, prior PHYS anchors, frozen predictions)

| row | Ares EMU solo [PROMO] | Ares EMU +PI+SP [PROMO] | EMU ÷ PHYS solo | pre-run prediction (ANALYTIC) [PROMO] | outcome vs P3 | prior PHYS anchor [PROMO] |
|---|---:|---:|---:|---|---|---|
| ld_warm | 196.27 | 196.02 | 0.73 | – | – | ROM2 warm 4 KiB pass 41.62 (different C loop, not comparable) |
| ld_cold | 30.85 | 30.74 | 0.93 | 28–35 | hit (33.07) | none |
| ld_line | 33.61 | 33.48 | 0.93 | 34.7 ± 3% | miss (36.22, +4.4%) | 34.6–34.9 solo; 34.0–34.6 under PI PWD5 (ROM2 cold 8–64 KiB); 38.70 nominal `cached_fill_64k_0` (`2026-10-29_rdram_geometry_expansion_v1.md:31`) |
| sd_alloc | 18.49 | 18.45 | 0.88 | – | – | none |
| cde_sd | 34.77 | 34.63 | 0.51 | ≥ 1.4 × sd_alloc | hit (3.25×) | none |
| hwbi_8k | 34.84 | 34.90 | 0.54 | 30–60 | miss (64.58) | none (writeback-wrapper tick probes, no MB/s row) |
| cde_sd_wb | 28.19 | 28.10 | 0.70 | – | – | none |
| copy_cde | 16.55 | 16.52 | 0.82 | – | – | RMW 12.2 (affine epilogue), 7 (activation convert): `2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md:22-23` |
| unc_ld | 142.57 | 141.93 | 7.48 | – | – | ANALYTIC 15–30 ticks/access (`2026-10-19_rdram_9th_bit_and_tuning_research_v1.md:45`); 19.15 (`archive/2026-11-17_n64_numerics_design_study.pass44-working-draft.md:77`) |
| unc_lw | 53.53 | 53.44 | 5.48 | 5–15, far below Ares | hit (9.76) | ANALYTIC ~6–12 from the same estimate; 9.96 (same draft:77) |
| unc_sd | 176.11 | 174.19 | 4.70 | – | – | none |
| unc_sw | 88.14 | 87.91 | 4.33 | – | – | none |
| dmem_lw | 13.86 | 13.85 | 1.17 | < 20 | hit (11.87) | none |
| dmem_sw | 67.89 | 67.89 | 1.90 | – | – | none |
| cart_lw | 1.35 | 1.35 | 0.28 | 1–5 | hit (4.85) | none (PI DMA 19.468 MB/s + 1.237 µs intercept, `2026-11-10_pi_timing_v2_physical_results.md`) |
| triple contention, cached streams | within 1.1% of solo | – | – | 1–6% CPU slowdown | **miss**: 1.61–2.47× (ld_line…hwbi_8k) | never measured before this ROM |
| SP window rate under triple contention | ~495 MB/s | – | – | ≤ 10% drop vs idle+SP | hit with CPU idle (−7.3%); **miss** with CPU streaming (−58% at ld_line, 152.10 vs 365.53) | U08 PI+SP ×1.0427 |

The Ares run [PROMO] ran CPU-only with Vulkan ICDs disabled and no GPU. It took 10 s wall with 448/448 samples and all checks passing (`T64CPU,DONE,ok=1,fail=0,conflict_bad=0`). The largest rep spread was 1.6%. PI stayed busy through every +PI window, the SP loop advanced in every +SP window, and the PI payload checked correct. It is functional proof only: Ares models almost no contention, puts uncached RDRAM 4.3–7.5× too fast, under-reports CDE/HWBI by ~2×, and returns correct data for cart reads during PI DMA, which is wrong. Ares orders the paths CDE ≈ HWBI ≈ line fill (~35) > CDE+HWBI (28) > write-allocate (18.5) > copy (16.6). The console order is ld_warm ≫ CDE (67.9) ≈ HWBI (64.6) > CDE+HWBI (40.2) ≈ unc_sd (37.5) > line fill (36.2) > dmem_sw (35.7) > ld_cold (33.1) > sd_alloc (20.9) ≈ unc_sw (20.4) ≈ copy (20.2) > unc_ld (19.1) > dmem_lw (11.9) > unc_lw (9.8) > cart_lw (4.85).

## Results: DMA-side rates (decimal MB/s, median, PHYS)

| row | PI in window +PI [C3] | PI +PI+SP [C3] | SP DMA +SP [C3] | SP DMA +PI+SP [C3] | SP compute iterations, +SP compute [C3] | PI +PI [C1] | PI +PI+SP [C1] | SP +SP [C1] | SP +PI+SP [C1] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| idle | 19.17 | 18.40 | 365.53 | 338.91 | 8933 | 19.14 | 18.44 | 359.39 | 332.77 |
| ld_warm | 19.22 | 18.70 | 404.49 | 345.51 | 1089 | 18.83 | 18.64 | 397.69 | 335.78 |
| ld_cold | 19.00 | 18.61 | 203.93 | 186.31 | 8851 | 19.02 | 18.60 | 203.44 | 184.94 |
| ld_line | 19.04 | 18.51 | 164.15 | 152.10 | 8084 | 19.04 | 18.57 | 162.67 | 150.53 |
| sd_alloc | 18.88 | 18.60 | 179.09 | 167.42 | 13992 | 18.89 | 18.57 | 177.11 | 162.92 |
| cde_sd | 19.01 | 18.67 | 197.12 | 180.57 | 4321 | 18.97 | 18.70 | 194.22 | 178.51 |
| hwbi_8k | 19.15 | 19.04 | 199.82 | 182.89 | 580 | 18.65 | 18.92 | 193.09 | 177.84 |
| cde_sd_wb | 19.10 | 18.62 | 224.71 | 205.86 | 7282 | 19.07 | 18.65 | 221.93 | 207.81 |
| copy_cde | 18.90 | 18.61 | 182.05 | 168.71 | 14467 | 18.85 | 18.57 | 180.04 | 165.49 |
| unc_ld | 18.86 | 18.52 | 164.23 | 152.74 | 3838 | 18.79 | 18.55 | 162.82 | 151.19 |
| unc_lw | 18.93 | 18.52 | 163.69 | 152.16 | 7492 | 18.94 | 18.53 | 162.12 | 150.97 |
| unc_sd | 18.93 | 18.73 | 192.80 | 176.99 | 1958 | 18.83 | 18.71 | 189.57 | 175.04 |
| unc_sw | 18.92 | 18.70 | 192.20 | 176.15 | 3601 | 18.99 | 18.75 | 189.21 | 174.15 |
| dmem_lw | 19.12 | 18.47 | 351.79 | 328.30 | 6147 | 19.08 | 18.47 | 346.27 | 323.04 |
| dmem_sw | 19.03 | 18.54 | 350.68 | 328.02 | 2053 | 19.20 | 18.40 | 357.37 | 322.79 |
| cart_lw | 19.10 | 18.39 | 364.38 | 338.49 | 15090 | 19.15 | 18.40 | 359.17 | 332.63 |

Ares reports SP DMA at ~495 MB/s in the window and never advances PI_DRAM_ADDR mid-DMA, so it has no DMA-side numbers [PROMO]. Other SP DMA anchors: 287.8 MB/s at 2 KiB [NUM:29, PHYS]; 304.5 MB/s nominal at 1 KiB (`2026-10-29_rdram_geometry_expansion_v1.md:32`); 302.72–305.89 MB/s at 1 KiB (`2026-10-29_rdram_transfer_curve_expansion_v1.md:58-59`). Tick uses 65.6 MB/s ("rev4", `quant_decode_cost.py:107`) and 19.6 MB/s for 512 B ([PROMO] `price_cpu_roles.py:42-43`).

### b-5fbif.12 result: Tick SP DMA re-anchored to the physical probe rows

What rev4 measured (SIM-derived reading from its own size sweep, `2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md:20`): 1.3 MB/s at 32 B, ~37 at 1 KiB, 65.4–65.8 at 2 KiB. These give 24.6 µs per 32 B DMA and 31.2 µs per 2 KiB DMA, i.e. a fixed ~24–25 µs per DMA plus 2 KiB at the engine rate (24.6 + 5.6 µs at 365.53 MB/s = 30.2 µs vs 31.2 µs; 1 KiB: 24.6 + 2.8 = 27.4 µs = 37.4 MB/s vs 36.3–38.5). So rev4 timed one blocking issue+wait-idle per DMA (call/poll overhead), not engine throughput; the probe here queues the next DMA back-to-back [C3]. The 65.6 figure is correct for a blocking-per-DMA schedule and retired as Tick's streaming rate. Fixed-cost split is ANALYTIC from two rev4 points; the cause of the 24.6 µs (code path vs hardware) was not measured.

Tick constants (`quant_decode_cost.py`):

| constant | old | new | source |
|---|---:|---:|---|
| `SP_DMA_BYTES_PER_S` | 65.6e6 | **365.53e6** | PHYS idle row, SP DMA alone (DMA-side table above, 3 repeats) |
| `SP_DMA_PI_SLOWDOWN` | 1.0427 (U08) | **1.0785** = 365.53/338.91 | PHYS idle row alone vs under PI+SP |
| `SP_DMA_CPU_STREAM_FACTOR` (new) | – | **2.228** = 338.91/152.10 | PHYS +PI+SP idle row vs ld_line row; applied only to `w4_cpu_dequant` (CPU streams RDRAM) |
| `SP_DMA_REV4_BYTES_PER_S` (new) | – | 65.6e6 | retired, comparisons only |

Per-token SP DMA term and totals, ctx 64, ms (TICK, SIM-TICK; Physical = the constants' source rows; Ares and host not used):

| model | format | SP DMA old | SP DMA new | overlap old → new | serial old → new |
|---|---|---:|---:|---:|---:|
| Monad | w4_g32_rsp | 506.3 | 94.0 | 3486.3 → 3486.3 | 4511.4 → 4099.1 |
| Monad | w8_row_lpv | 906.0 | 168.2 | 4778.1 → 4778.1 | 6018.5 → 5280.7 |
| Monad | w16_q15 | 1800.0 | 334.1 | 7667.3 → 7667.3 | 9801.7 → 8335.8 |
| Monad | w4_cpu_dequant | 1800.0 | 744.6 | 13743.4 → 13743.4 | 17513.9 → 16458.4 |
| Falcon-H1-Tiny | w4_g32_rsp | 813.6 | 151.0 | 3725.4 → 3725.4 | 5372.8 → 4710.2 |
| Falcon-H1-Tiny | w8_row_lpv | 1451.6 | 269.5 | 5787.3 → 5787.3 | 7768.6 → 6586.4 |
| Falcon-H1-Tiny | w16_q15 | 2892.8 | 537.0 | 10444.5 → 10444.5 | 13866.9 → 11511.1 |
| Falcon-H1-Tiny | w4_cpu_dequant | 2892.8 | 1196.5 | 20209.2 → 20209.2 | 26260.8 → 24564.6 |

Overlap prices do not move: PI (weights) or CPU bounds every row. SP DMA falls from the second-largest term to ≤ 6% of the W4 g32 token (94 of 3486 ms Monad), so "SP DMA 506 ms" and any attention/KV/Mamba-state row priced at 65.6 MB/s was 2–5× high, e.g. Mamba2 state traffic (72 ms at 65.6) is ~13 ms at 365.53. Repriced files: `codesign/event_sim/results/tick_quant_format_per_token_v1.{json,md}`. Other documents quoting 65.6 (numerics study, `2026-11-17_tick_quant_format_pricing.md`) are not rewritten here.

### b-5fbif.13 result: Falcon ctx 64 attention, CPU vs RSP, Q15 KV

Model: Falcon-H1-Tiny-90M, 24 layers, 8 query heads, 2 KV heads (GQA), head_dim 64, Q15 KV 768 KiB/token, 1.573 M MAC/token (Q·K plus P·V). `benchmarks/n64/cpu_data_path_probe/price_falcon_attention.py --phys aggregate.json --cond pisp`. Columns are labelled by source and not mixed: RSP = SIM-TICK (physical Falcon fine-attention slope, `checkpoint_tick`); CPU data path = PHYS probe cells; CPU MAC rate = 4.36 MMAC/s from [NUM:38] (INT8 scalar GEMV, 172 cyc/8 MAC), assumed equal for Q15 (ANALYTIC, no Q15 CPU probe); Ares and host not used.

| path | ms/token | label |
|---|---:|---|
| RSP-only attention | **764.0** = dots+reduce 387.8 + softmax 34.8 + rope/other 341.4 | SIM-TICK |
| CPU KV read, 768 KiB at 22.47 MB/s (+PI+SP ld_line) | 35.0 (solo 36.22 MB/s: 21.7) | PHYS |
| CPU Q·K + P·V, 1.573 M MAC at 4.36 MMAC/s | 360.7 | ANALYTIC for Q15 |
| CPU dots+reduce, all heads | **395.7** (solo 382.5) vs RSP 387.8 | PHYS + ANALYTIC |
| attention with all heads on CPU (RSP keeps rope/other) | **774.7** (+10.7 vs RSP-only); solo 761.4 (−2.6) | mixed |
| attention with 4 of 8 q heads (one KV group) on CPU | **558.0** (−205.9); solo 552.7 (−211.3) | mixed |

Split rule: CPU takes whole KV groups, runs dots, softmax (Tick softmax ms scaled by share, ANALYTIC) and reduce for its heads, and the RSP runs the other heads concurrently; rope/other (341.4) stays serial on the RSP because the layer depends on it. Handoff priced: q in by CPU LW from DMEM and context out by CPU SW, 1.35 ms/token for the 4/8 split (PHYS 11.87/35.70 MB/s).

Answer: CPU-only attention does not beat RSP-only (+10.7 ms at +PI+SP, −2.6 at solo, within noise): the KV read is cheap (35 ms) but the VR4300 does ~4.4 MMAC/s, the same effective rate as the RSP's Tick attention term (1.573 M MAC in 387.8 ms = 4.05 MMAC/s). A **50% share (4 of 8 heads) does beat RSP-only, −206 ms/token at +PI+SP (−211 solo; 764 → 558 ms, 5.5% of the 3725 ms Falcon token)**, because it halves the RSP's dots+reduce while the CPU works in parallel. Break-even CPU rate for that split is 2.04 MMAC/s; measured INT8 is 4.36. The promo's −574..−248 (Monad, INT8 KV) is not this number: it replaced the whole INT8 term with SIM-TICK's 794 ms, not a Q15 split.

Conditions that decide whether the −206 is real, none measured here: (1) a Q15 CPU attention kernel at ≥ 2.04 MMAC/s; (2) the CPU reads KV from RDRAM while the RSP is running SP DMA (+SP row used; the RSP's own SP DMA slows ≤ 2.2× during CPU streaming, but KV is only ~2 ms of SP DMA at 365.53 MB/s, so ≤ 3 ms); (3) the DMEM rule (CPU may touch DMEM only between SP DMAs) and RSP/CPU sync per layer, priced only as LW/SW time; (4) Tick's additive attention term is the real critical path. [NUM:16] estimated ≤ ~20 ms to gain from CPU attention; that figure came from KV byte savings, not a head-parallel split, and is not reconciled here. Next step if the owner wants it: a CPU Q15 attention probe under SP DMA (new bead).

## Contention and correctness findings

- **Contention source.** RDRAM traffic from SP DMA is what slows the CPU, not RSP execution. +SP compute matches solo on every row to ±0.4%, with the RSP verified active (iteration counts above) [C3]. Write-heavy and uncached rows suffer most (unc_sw 3.06×, unc_sd 2.81×, HWBI 2.41×, CDE 2.31× under +SP DMA). Line fills suffer least among the RDRAM rows (1.52×).
- **Pairwise anchors vs this probe.** Under PI the CPU is 4.5–8.1% slower on RDRAM streams here [C3]. ROM2 measured ~1% (1.0105, 34.6–34.9 → 34.0–34.6 MB/s, PI at PWD5) [PROMO]. PI is 4.2% slower under SP DMA (idle row 19.17 → 18.40 MB/s) [C3], close to the earlier 3.69% [PROMO]. PI is 1.48% slower under CPU uncached RMW [PROMO]. SP DMA is 7.3% slower under PI with the CPU idle (365.53 → 338.91) [C3], against U08's 1.0427 (`quant_decode_cost.py:108`, which also records PI slowdown under SP as 1.0001).
- **DMEM under SP DMA [C1, C3, LEAD].** CPU dmem_lw (0.69 MB/s, 17× slower) and dmem_sw both fail data checks whenever SP DMA runs, in every rep of every run: 28/28 in run 0 and 42 expected-invalid per run in the 3× run. The SP DMAs target DMEM 0x800+ and the CPU uses 0x000–0x3FF (`rsp_dma_loop.S:3-7`), so the address ranges do not overlap: physical overlap tests failed even with disjoint address ranges. The tests do not isolate the faulty operation (see follow-up 4). The corpus documents single-ported IMEM/DMEM only as a performance effect, not corruption (n64-research `RSP_PROGRAMMERS_GUIDE_SOURCE_NOTES.md:23`) [LEAD]. With the RSP running but no DMA, both rows are correct at full speed (11.87 / 35.70) [C3]. So the rule narrows from "while the SP runs" to "during SP DMA". Rule: **the CPU touches DMEM only between SP DMAs.** Characterising the failure is follow-up 4 (b-5fbif.15).
- **Cart reads during PI DMA [C1, C3].** CPU cart_lw during a PI DMA "completes" 2.7× faster than solo (13.11 vs 4.85 MB/s) and returns wrong data: 14 conflict mismatches per run. Meanwhile the PI DMA payload check passes (fail=0, which requires `pi_data_ok`, `main.c:357-364`). Inference: the CPU read is answered without a real cart access, and the in-flight DMA is not corrupted. This answers the promo's stall/latch/corrupt question well enough for design. Rule: **never read cart directly during a PI DMA.** The exact value returned is not decoded and no work depends on it.
- **Uncached RDRAM.** PHYS unc_lw 9.76 MB/s sits inside the ANALYTIC 6–12 MB/s (15–30 ticks/access). The Ares uncached figures are confirmed wrong [C3, PROMO].

## Where the two runs disagree

| topic | promo run (b-5fbif.9) | lead run (b-5fbif.5) | better supported, and why |
|---|---|---|---|
| CDE vs write-allocate | 1.9× (EMU), "about 35 MB/s each way" [PROMO] | 3.25×; CDE 67.90 into cache, 40.19 to RDRAM [C3] | **Lead**: PHYS, 3 repeats. The EMU under-reports CDE/HWBI by ~2× |
| CPU slowdown under PI | 1.0105 (ROM2, used in role prices) | 1.045–1.081 on RDRAM streams [C3] | **Lead** for 512 KiB DOM1 fast-timing PI (this probe checks DMA-busy every window). ROM2 ran PI at PWD5, which is slower and may load RDRAM less |
| triple contention | predicted 1–6% CPU slowdown | 1.61–3.15× [C3] | **Lead** (measured). The prediction missed because SP DMA, not PI, dominates |
| PI vs SP mutual slowdown | PI 3.69% slower under SP; U08 ×1.0427 | PI 4.2% slower, SP 7.3% slower (idle row) [C3]; study: "PI 18.4–19.2 regardless of load" [NUM] | **Lead** for SP under PI (same window, direct counters). The two agree that PI loses ~4% under SP DMA. Tick's U08 pair (SP 1.0427, PI 1.0001) is not supported by this probe |
| SP DMA rate | 65.6 MB/s 2 KiB, 19.6 MB/s 512 B, labelled MEASURED-PHYS rev4; used for "CPU line rate is ~half of SP DMA" | 288–365 MB/s idle, 150–225 under CPU streams [C3, NUM:29] | **Lead** for engine throughput: three independent PHYS sources agree on ~290–365. Rev4 likely includes per-DMA issue/wait overhead (unverified). Reconcile in follow-up 1 (b-5fbif.12). So the promo's "half of SP DMA" is wrong: the CPU line fill is ~10% of SP DMA |
| CPU dequant / LUT cost | 4 cyc/weight LUT (ANALYTIC) → +4955 ms (Monad, EMU write) | 55.4 CPU cyc / 8 weights = 6.93 cyc/weight (PHYS) → Tick `w4_cpu_dequant` 20,209 ms/token (Falcon) [NUM:38] | **Lead**: measured cycles. Both reject; the lead's figure is 1.7× worse per weight |
| entropy coding gain | assumed 20% fewer cart bytes (UNMEASURED), 10 cyc/symbol (ANALYTIC); "data movement alone exceeds the PI time for any gain" | measured entropy W4 3.739, NF4 3.963 bits/code (HOST) → 0.26 bpw (6.5%), ≤152 ms ceiling, ~50 reachable [NUM:39] | **Lead**: measured entropy. The promo's sign argument fails at PHYS solo rates: data movement 1173 ms < 1309 ms PI [RP]. It holds only under +PI+SP rates (below). The rejection now rests on decode cycles (2.4 available per W4 weight) and the small gain |
| top CPU role | CPU attention over INT8 KV, −574 to −248 ms/token (Monad ctx 64) | not a role. Keep KV 16-bit Q15 per head on the RSP (Falcon INT8 KV free-run agreement 57.8% vs 87.1%, HOST; ctx64 KV only 0.75 MiB, ≤~20 ms to gain [NUM:16]) | **Unresolved; lean lead** for Falcon (primary model): the INT8-KV quality loss is measured. The promo price uses a SIM-TICK 794 ms INT8-KV term extrapolated from a slow Falcon implementation and uncontended rates. Follow-up 2 (b-5fbif.13) |
| cart direct-read break-even | ~2 B (EMU 1.35 MB/s) | ~6 B at PHYS 4.85 MB/s [RP] | **Lead** (PHYS). Either way it is not a role |

## CPU roles ranked, with a Tick price each

Baselines (TICK): Monad (PleIAs), ctx 64, W4 g32 RSP unpack, **3486 ms/token** = 1636 ms PI weights (FLOOR, 31.85 MB) + 1850 ms attention (SIM-TICK) (`codesign/event_sim/results/tick_quant_format_per_token_v1.json`) [PROMO]. Monad geometry: 64 layers, 4 heads × 64 dims; per token 2.10 M attention MAC, 16,384 softmax scores and 2 MiB INT8 KV. Falcon-H1-Tiny-90M: B0 all-W4 3,742.4, B1 W4 g32 + W8 head 4,172.7 ms/token; ms/token ≈ 584.3 × mean bpw + 1,096.2 [NUM, TICK]. Tick has no CPU-role knob, so each CPU-role price is an ANALYTIC adjustment to the Monad baseline built from labelled path rates. Negative is faster. Ranks follow the conservative (high) end of the [RP] price.

| rank | CPU role | promo: CPU ms / Tick price, EMU-anchored [PROMO] | recomputed on PHYS solo rates: CPU ms / Tick price [RP] | contention and numerics evidence | verdict |
|---:|---|---|---|---|---|
| 1 | Attention Q·K and P·V over INT8 KV on the CPU | 222–549 / **−572 to −246** | 220–546 / **−574 to −248** | KV read 59 ms at 36.22 × 1.0105. At the +PI+SP line fill (22.47) it is 93 ms, giving −539 to −212 (this note, ANALYTIC). Compute 2.10 M MAC at 13 (ANALYTIC) to 4.3 MMAC/s (PHYS scalar C GEMV; [NUM:38] 4.36 MMAC/s, 172 cyc/8 MAC). Vs Tick INT8-KV dots+reduce 794 ms (SIM-TICK). For Falcon, [NUM] keeps Q15 KV on the RSP | open, b-5fbif.13 |
| 2 | Activation vectors written into DMEM by CPU SW instead of 512 B SP DMAs (192 KiB/token) | 2.9 / −7.1 (CPU SW 67.9 EMU) | 6 / **−4.5** (CPU SW 5.5 ms at 35.70 vs SP DMA 512 B 10.0 ms at 19.6) | Valid only between SP DMAs (DMEM rule). The 19.6 MB/s SP figure is the disputed rev4 anchor; at the physical SP rates (288–365 MB/s) the sign would reverse | marginal at solo; reverses at +PI+SP (b-5fbif.14 result below) |
| 3 | Softmax on the CPU (16,384 scores) | 49–52 / −46 to 0 | 50–54 / **−46 to +0** | Compute = Tick softmax 46.3 ms (SIM-TICK). Scores in by CPU LW from DMEM 5.5 ms (PHYS 11.87) vs SP DMA + cached read 1.8 ms; out by CPU SW 1.8 ms. −46 only if hidden under the PI stream. [NUM:41]: softmax/RMSNorm scalar tails only if the RSP is busier | keep as overlap option |
| 4 | KV append: quantize new K,V to INT8, CDE store (32 KiB/token) | 10 / +10.3 | 10 / **+9.8** (convert 9.4 ms at 7 MB/s PHYS + CDE store 0.48 ms at 67.90) | Required work. If KV is Q15 [NUM:16] the INT8 convert drops out | required |
| 5 | Apply W4 g32 group scales on the CPU (RSP emits per-group sums) | 495 / +0 to +599 | 482 / **+0 to +586** | 1.77 M groups. Saves only the 50 ms RSP epilogue, already hidden under PI (RSP 519 < PI 1636 ms); adds 105 ms SP DMA out | no gain |
| 6 | LUT/codebook dequant W4 → Q15 in RDRAM | 6591 / +4955 | 4963 / **+3327** (read W4 879 ms + CDE write Q15 1668 ms + LUT 4 cyc/weight 2416 ms ANALYTIC) | PHYS 6.93 cyc/weight dequant [NUM:38] makes the compute term ~1.7× larger. Tick `w4_cpu_dequant` (Falcon) 20,209 ms/token (TICK). Tick's 12.2 MB/s RMW figure gave 11,893 ms CPU | reject |
| 7 | Entropy-decode a compressed weight stream to cut PI bytes | 1650–7690 / −67 to +6054 | 1173–7212 / **−71 to +5576** (assumes 20% fewer bytes, 10 cyc/symbol; best split decodes 22% of the stream) | Measured gain is 6.5% (0.26 bpw), not 20% [NUM:39]. Decoding every W4 weight at 10 cyc/symbol is 6.8 s CPU/token. See next section | reject |
| 8 | CPU LW straight from cart instead of PI DMA | n/a (wins below ~2 B) | n/a (wins below ~6.0 B at 4.85 MB/s vs PI 19.47 MB/s + 1.237 µs) | Corrupt during PI DMA (rule above) | not a role |
| – | Numerics-study roles: DMA double-buffer scheduling, embedding row fetch (one 512-value row/token), sampling/top-k, RMSNorm/softmax scalar tails, RDP display lists if the RDP probe passes | not priced | not priced | [NUM:41]. "ms/token: 0 saved [PROJ]; the value is avoiding regressions" [NUM:43]. All are off the PI-bound critical path | adopt |

The [RP] prices above use solo console rates, a 1.0105 PI factor and rev4 SP DMA rates. They are kept as the promo-vs-solo record. b-5fbif.14 replaced them in the script with `--cond solo|pi|pisp`.

b-5fbif.14 result: `price_cpu_roles.py --phys aggregate.json --cond solo|pi|pisp` reads the matching P3 cells (CPU rates), the DMA-side SP window rate as the SP DMA rate (solo: idle row under SP DMA 365.53; +PI: idle row under PI+SP 338.91; +PI+SP: ld_line row under PI+SP 152.10; 2 KiB RDRAM→DMEM only, 512 B and DMEM→RDRAM unmeasured so the 2 KiB rate stands in, labelled in the rate table), and no extra PI factor. DMEM and cart rows stay solo (expected-invalid under DMA). Every basis comparison is now computed: the entropy row prints "exceeds" or "does not exceed" from the numbers, as does the SP-DMA-vs-CPU-SW row and the RSP-hidden-under-PI row. Table is PHYS-anchored; compute terms keep their ANALYTIC/SIM-TICK labels. Command: `python3 price_cpu_roles.py --phys <OUT>/aggregate.json --cond pisp`.

+PI+SP (production case) CPU roles, ranked by high end of the Tick price (PHYS CPU cells at +PI+SP; SP DMA 152.10 MB/s):

| rank | CPU role | CPU ms/token | Tick price, ms/token (vs solo [RP] column above) | basis |
|---:|---|---:|---:|---|
| 1 | Attention over INT8 KV on CPU | 255–581 | −540 to −213 (solo −574 to −248) | KV read 93 ms at 22.47 MB/s; compute 13 (ANALYTIC)–4.3 (PHYS) MMAC/s; vs SIM-TICK 794 ms |
| 2 | Softmax on CPU | 52–54 | −46 to +0 | scores via SP DMA 0.4 ms + cached read 2.9 ms; −46 only if hidden under PI |
| 3 | Activation vectors by CPU SW into DMEM | 6 | **+4.2** (solo-table claim −4.5 reverses) | CPU SW 5.5 ms vs SP DMA 1.3 ms at 152.10 MB/s: SP DMA is faster |
| 4 | KV append | 11 | +10.5 | CDE store 1.15 ms at 28.53 |
| 5 | W4 group scales on CPU | 661 | +0 to +708 | read 472 ms + 47 ms SP DMA out; RSP 519 ms already under PI 1636 ms |
| 6 | LUT dequant W4→Q15 | 7803 | +6167 | read 1417 + CDE write 3970 + LUT 2416 ms |
| 7 | Entropy decode (20% assumed) | 2250–8290 | −62 to +6654 | data movement 2250 ms **exceeds** new PI 1309 ms at +PI+SP; best split decodes 19% |
| 8 | CPU LW from cart | n/a | n/a | wins below ~6.0 B; not a role |

Role 3 now reverses sign: the "marginal CPU SW win" depended on the rev4 19.6 MB/s SP anchor. At physical SP rates SP DMA beats CPU SW for activation vectors. Role 7's "movement exceeds PI time" is false at solo (1173 < 1309 ms), false at +PI (1238 < 1309), true at +PI+SP (2250 > 1309), as the entropy table below shows.

### Entropy decoding (owner question), both analyses combined

Data movement on the CPU to decode a weight stream: read the compressed stream with cached LD and write W4 out with CDE (this note, from P3 cells; PI time = 1636 ms × (1 − gain)):

| CPU rates | gain | read ms | CDE write ms | movement ms | PI ms |
|---|---:|---:|---:|---:|---:|
| solo (36.22 / 67.90) | 20% (promo assumption) | 703 | 469 | 1173 | 1309 |
| solo | 6.5% (measured entropy) | 822 | 469 | 1291 | 1530 |
| +PI (34.62 / 63.45) | 20% | 736 | 502 | 1238 | 1309 |
| +PI (34.62 / 63.45) | 6.5% | 860 | 502 | 1362 | 1530 |
| +PI+SP (22.47 / 28.53) | 20% | 1134 | 1116 | 2250 | 1309 |
| +PI+SP (22.47 / 28.53) | 6.5% | 1325 | 1116 | 2442 | 1530 |

Data movement alone exceeds the PI time only when the RSP is also streaming SP DMA, which is the production case. Decode cost settles the question independently: at 10 cyc/symbol (ANALYTIC) over 63.7 M W4 weights the CPU needs 6.8 s/token, and only 2.4 cyc/weight are available at the PI rate [NUM:14, 27]. A table-driven decoder can cover about a third of the stream, worth ~50 ms [NUM:39]. NF4-style grids are near max-entropy by construction, so entropy coding and companding are mutually exclusive, and companding wins on quality [NUM:39]. Precedent: Nintendo's JPEG library splits CPU Huffman from RSP transforms ([N64 JPEG library](https://ultra64.ca/files/documentation/online-manuals/man/pro-man/pro25/25-07.html)), which shows the split works at image rate, not stream rate. Lossless codes are exact; the risk is integration (PI backpressure, cache coherency) [NUM:40]. **Verdict: reject.** The only open probe is follow-up 5 (b-5fbif.16), and only if 0.26 bpw of capacity relief becomes worth having.

### Answer to the owner's question

- **Writes:** yes. CDE writes a whole 16 B line without reading it, at 67.90 MB/s into cache (3.25× a normal store), and HWBI pushes dirty lines to RDRAM at 64.58 MB/s. A CDE write stream including writeback runs 40.19 MB/s [C3].
- **Speed limit:** the CPU has no DMA engine. Its bulk path is 16 B cache-line traffic: ~36 MB/s in, ~40 MB/s out to RDRAM solo, falling to 22–21 MB/s when the RSP streams SP DMA. That is 1.9× the PI rate solo, but ~10% of SP DMA. Any role touching every W4 weight byte costs ≥ 0.88 s/token just to read them (31.85 MB at 36.22 MB/s) [RP].
- **Worth it:** work whose bytes scale with KV and activations, overlapped with the PI-bound weight stream, plus scheduling, embedding fetch, sampling and display lists. Keep the CPU off DMEM during SP DMA and off cart during PI DMA.

## Reproduce

```
cd benchmarks/n64/cpu_data_path_probe
make test && make                                  # 4 analyzer tests; 4 MiB ROM incl. payload
OUT=/Volumes/NVM/Tensor64-Private/results/$(date -u +%Y%m%dT%H%M%SZ)-cpu-data-path-probe-phys
python3 run_physical.py --rom cpu_data_path_probe.z64 --output "$OUT"   # console lane only: takes the SC64 lock
python3 price_cpu_roles.py --emu <ares>/ares_analysis.json --phys "$OUT/aggregate.json" --json "$OUT/cpu_role_prices.json" > "$OUT/cpu_role_prices.md"
```

- `run_physical.py` takes the lock via `sc64_session(wait_timeout=3600, hold_timeout=1200, teardown_reboot=True)`. It keeps the raw `guest-N.log` per repeat and writes `analysis-N.{json,md}` plus `aggregate.{json,md}`. At `1bc958b54` it required 448 `T64CPU,S` samples and `DONE,ok=1` per repeat; the corrected ROM has 560 samples/repeat with expected-invalid cells counted, not failed [C3].
- `conflict_bad` > 0 in the cart-under-PI block is a finding, not a failure.
- Promo estimate (ANALYTIC): ~30 s per repeat, ~6 s of it on 16 × 7 × 2 = 224 PI DMAs of ~27 ms, plus 2 s status init and USB log output.
- A rebuild at a newer commit changes the ROM hash; record it.

## Limits

- The SP load is RDRAM→DMEM reads at 2 KiB only; DMEM→RDRAM and other sizes are unmeasured. The PI load is cart→RDRAM at fast timing only.
- The 320×64 status band scans out during every run (~2.5 MB/s of VI reads, as in production probes).
- Loops are `volatile` C, not hand-scheduled assembly, so ld_warm is loop-bound and not the D-cache peak.
- Role prices rest on SIM-TICK attention terms and ANALYTIC compute rates (cycles/symbol, cycles/group, LUT cycles, MAC rate). The data-path terms are PHYS solo rates. The +PI+SP figures in this note are hand calculations from P3 cells.
- The 20% entropy gain in the promo rows is an assumption. The measured gain is 6.5%.

## Follow-up work (ranked)

1. **Re-anchor Tick SP DMA to the physical rows** — Tick's `SP_DMA_BYTES_PER_S = 65.6e6` and U08 pair (`quant_decode_cost.py:107-108`) disagree 2.3–5.5× with three PHYS sources. That inflates every attention/KV/Mamba-state and CPU/RDP→Q15 expansion price, and the CPU-role prices that use rev4 SP rates (roles 2, 3, 5). This is [NUM] consolidated probe 5. **b-5fbif.12.**
2. **Price CPU vs RSP attention for Falcon with Q15 KV under PI+SP** — resolves the only disagreement between the two runs that changes design: the promo's top role (−574 to −248 ms, Monad INT8 KV, uncontended) vs the numerics choice of Q15 KV on the RSP. **b-5fbif.13.**
3. **`price_cpu_roles.py`: contended rates (`--cond pi|pisp`), physical SP DMA rates, computed basis text** — the current prices use solo cells and ROM2's 1.0105, though production runs under PI+SP (1.61–3.15×). One basis string is false at PHYS rates. **b-5fbif.14.**
4. **Characterise CPU DMEM corruption during SP DMA** — new physical finding, not in the corpus. Needed only if a design wants CPU DMEM access overlapped with SP DMA; the rule "CPU touches DMEM only between SP DMAs" stands until then. **b-5fbif.15.**
5. **Table-driven Huffman/rANS CPU cycles per code under PI+SP (conditional)** — the only open CPU-path probe in [NUM]; worth ≤ 0.26 bpw of capacity, not speed. **b-5fbif.16.**

### b-5fbif.15 interim: the existing rows cannot isolate reads from stores

The probe starts continuous SP traffic before running the rows.
`run_block` calls `prep_dmem_lw` with that traffic active, so even a failed
LW sum cannot distinguish bad read data from corrupted initialization.
`chk_dmem_sw` reads back via the CPU during the same SP traffic; it does
not halt the RSP and drain SP DMA before verification. A failed SW row
therefore does not prove a lost store. The iterations read from DMEM in
`run_block` are likewise not an independent per-trial activity witness
under this fault. This is a source audit of the retained physical trials,
not new physical evidence.

For an authorized follow-up, seed unique sentinels while DMA is idle.
In a load-only trial, save the CPU LW results to RDRAM during the window
and check those values and an idle DMEM re-read after halting/draining.
In a store-only trial, perform SW during the window without reading
DMEM, then verify each word only after halting/draining. Prove overlap
independently with SP control-register busy samples bracketing the
operation and an idle-read completion witness; record uncertain windows
separately rather than counting them as passes. Compare solo and
compute-only controls, both DMA directions, and distinct non-overlapping
near/far bands. Preserve expected and observed words and matched ROM/run
identity in the physical receipt.

No current held Falcon W8 source path requires overlapping CPU DMEM access
with SP DMA. Retain the between-DMA-only rule and current hold; a concrete
overlap requirement and explicit console admission are both necessary.

Status of the promo's six follow-ups (from this file @ `23d25daa1`, copied to b-5fbif.5 by plat-res-sonnet 2026-11-17 21:30):
- Console fills all 60 cells: **done** [C1, C3]; 75 cells including +SP compute.
- DMA-side rates alone and under CPU load: **done** (DMA-side table) [C1, C3].
- What a cart read during PI DMA returns: **answered for design** (wrong data, DMA intact). The exact value was not decoded, and no bead was filed because no work depends on it.
- Confirm uncached RDRAM vs the 15–30 tick estimate: **done** (unc_lw 9.76 within 6–12).
- Recompute and re-rank CPU-role Tick prices from console cells: **done for solo rates** [RP]; contended rates → b-5fbif.14.
- Re-ask whether CPU entropy decoding pays: **done, no** (section above); residual conditional probe → b-5fbif.16.

Related follow-ups owned elsewhere ([NUM] consolidated console probes 1–4): W4 slab errors=1 fix and `w4c3_g32` cycles, head W8 g32 GEMV cycles, `fwht_q15` cycles (b-5fbif.6); `rdp_ci8_tlut_copy_probe` (b-5fbif.4).

## Lead disposition of the conditional entropy probe (2026-11-18)

**b-5fbif.16 result:** No physical decoder probe needed for the selected Falcon
W8 g32 GPTQ ROM. This is a scope decision, not a measured cycles/code result.
The measured HOST entropy (3.739 bits/code) is for W4 codes, not W8. Its
ideal 0.261 bit/weight saving on the 63.7M W4 weights priced above is only
about 2.08 MB before code tables, framing and decoder state. The active W8
placement already requires SD streaming (about 96 MB versus 67.1 MB cart
SDRAM); no accepted design or capacity gate depends on this W4 saving.
Revisit only if a measured, quality-admitted lower-bit format has a named
capacity tier within the net saving and a credible CPU budget under PI+SP.
