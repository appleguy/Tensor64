# SC64 FPGA spare capacity and Tensor64 data-mover survey v1

**Date:** 2026-10-21. **Scope:** research only; no console access, firmware flashing, or FPGA build. Evidence labels distinguish DATASHEET, SOURCE, MEASURED-PHYS, ANALYTIC, and ESTIMATE.

## Decision summary

A captured official v2.0.0-alpha.1 package contains a real Diamond map and timing report. That **historical 2022 build** used 3,679/6,864 LUT4s, 2,263/6,864 PFU registers, 19/26 EBRs, 48 LUT4s configured as distributed RAM, and 1/2 PLLs. Its 100 MHz timing report gives only 0.215 ns slack on the worst path and 102.197 MHz maximum frequency. This is useful baseline evidence, not a current map: no source-to-release mapping is established, and the currently pinned source is from 2025.

The best demonstrated per-token opportunity is software-side sector clustering. In the physical H=8 access-pattern test, its added step cost was 0.98 ms versus 6.53 ms for eight random reads: **5.55 ms/token difference** (ANALYTIC subtraction of MEASURED-PHYS cases). An asynchronous SD-to-BRAM queue could hide SD service only if accepted before a long PI DMA starts; the measured launch-after-PI sequence achieved 0% overlap. Treat any queue benefit as unproven. Keep all ML compute off the FPGA.

## A. Device capacity, stock use, and timing

**Device identity — SOURCE:** pinned upstream commit [a1e7996d2cbece686820a5c785029c68514f17b0](https://github.com/Polprzewodnikowy/SummerCart64/tree/a1e7996d2cbece686820a5c785029c68514f17b0), fw/project/lcmxo2/sc64.ldf, target LCMXO2-7000HC-6TG144C.

| Resource | Device total | Stock use evidence |
|---|---:|---|
| LUT4 | **6,864** — DATASHEET, Lattice MachXO2 Family Data Sheet FPGA-DS-02056 Rev. 4.7, Table 1.1 | Historical MRP: **3,679 used**, 3,185 nominally unused (46%). Current-source mapping unknown. |
| Fabric registers | **6,864 PFU registers** — DATASHEET-derived from §2.2 (four slices/PFU, two registers/slice) and Table 1.1 | Historical MRP: **2,263 PFU registers used**, 4,601 nominally unused. It separately reports 145/345 PIO registers. |
| EBR | **26 × 9 Kbit; 240 Kbit aggregate** — DATASHEET, Table 1.1 | Historical MRP: **19 used, 7 unused**. Current RTL inventory estimate: **17–19 used**, mapping not proven. |
| Distributed RAM | **34 Kbit** — DATASHEET Rev. 4.7, Table 1.1 | Historical MRP reports **48 LUT4s used as distributed RAM**; it does not give a directly comparable bit total. Product page and Rev. 3.4 datasheet report 54 Kbit. Treat the vendor discrepancy as unresolved; budget 34 Kbit. |
| PLL | **2** — DATASHEET, Table 1.1 | Historical MRP: **1 used, 1 unused**. Current source has one PLL instance. |

**Historical mapped result — primary release artifact:** official v2.0.0-alpha.1 SC64.zip, member sc64_impl1.mrp, report lines 8–16 and 21–60. Diamond 3.12.1.454 mapped MachXO2 LCMXO2-7000HC, TQFP144, speed grade 6 on 2022-11-10. Archive SHA-256 in the local corpus manifest: 5a7b24177b9199d9c7fe5669fa77abe0269007243b18d9e70d9809b4b7f89035. The package is kept private because redistribution rights for the captured bundle are unresolved; this note contains only aggregate report values and locators. The current exact gateware map remains unknown.

**Upstream-first check:** the local issue/PR and branch histories show issue #54's qualitative timing concern, PR #75's Verilator benches, PR #19's LCMXO2 build generation, and a divergent 2021 SDIO DMA branch. No current-source utilization report or physical result for the SDIO branch was found. The earlier Tensor64 512-MiB study's 327.7-µs RX-FIFO overrun bound is an ANALYTIC warning for SD DMA contending for SDRAM while PI uses that SDRAM; do not apply it unchanged to SD-to-BRAM, which has a separate port in current RTL.

**Source inventory estimate:** memory_bram buffer is 4,096×16 bits (8 KiB), EEPROM arrays total 2×1,024×8, DD buffer is 512×16, FlashRAM buffer 64×16, CIC RAM 512×32, and MCU buffer 512×16. USB and SD each instantiate RX/TX FIFO IP at 1,024×8 bits (1 KiB each). Counting larger arrays at roughly one 9-Kbit EBR per KiB yields about 18 EBRs; shape, inference, and duplication give an ESTIMATE range of 17–19. Small FlashRAM may map to distributed RAM or add an EBR. This is not a substitute for the historical report or a current synthesis.

**Clock and timing evidence:** pll_lattice_generated.v is configured for 50 MHz input, 100 MHz CLKOP and 100 MHz CLKOS with 270-degree phase; pll.sv uses CLKOP as internal clk and drives the SDRAM clock through ODDRXE from CLKOS. Main logic, including SD control, is clocked from clk. The MCU interface has an external mcu_clk; the SD card clock is generated within the clk domain. sc64.lpf constrains clk at 100 MHz and gives SDRAM I/O delays. The historical TWR member reports 4,096 paths scored and zero timing errors; lines 83–90 show a 0.215 ns path margin from the N64 PI DQ input register to pi_flash_active, 9.469 ns delay, five logic levels, 77.8% routing. Lines 621–622 report 102.197 MHz maximum frequency. That tiny historical margin makes added logic on PI decode/arbitration paths risky even if its LUT/EBR count fits. Current slack is unknown. A maintainer’s 2023 issue #54 comment also says the then-current design barely meets timing at speed grade -6; it is qualitative, not a current slack report.

## B. Data movers without FPGA ML compute

All added logic estimates are architectural estimates, not synthesis. Method: 100–250 LUT budgets a small queue FSM, eight-entry producer/consumer state, address/length checks, and status; 250–600 LUT adds source/destination address generators, a copy mux, and transfer fencing. Both assume reuse of the existing 16-bit path and BRAM. A single candidate in the 100–600 LUT / four-EBR range fits the *arithmetic* of the historical 3,185-LUT / 7-EBR headroom; current fit and timing are **unproven**. Separate 4-KiB rings for both queue and gather would exceed that historical EBR remainder, so share the existing BRAM buffer or one ring.

| Candidate | N64 work removed per token | Added cost and stock impact | Saved time / confidence |
|---|---|---|---|
| **1. Cluster SD sectors in the model/data layout** | Fewer random 512-byte SD transactions for co-accessed Engram rows; no new N64 data-mover command needed when the cluster is contiguous. | **0 LUT / 0 EBR.** Software/model data-layout change; no stock capability displaced. | **5.55 ms/token** difference for the measured H=8, 1.51-MiB profile: +6.53 ms unbatched versus +0.98 ms clustered. MEASURED-PHYS profiles; subtraction is ANALYTIC. It does not establish that a trained model can preserve quality under this layout. |
| **2. Autonomous SD-to-BRAM prefetch queue** | N64 submits a list once; MCU/FPGA services sectors into a 4-KiB ring without eight synchronous command/wait round-trips. | Firmware-only queue using existing BRAM: **0 LUT / 0 EBR**, reserves 4 KiB of the existing 8-KiB buffer. New FPGA descriptor/control logic ESTIMATE: 100–250 LUT, 50–150 FF. A separate 4-KiB ring costs about 4 EBR. No feature need be dropped; current BRAM users must not collide. | Up to **6.53 ms/token of SD-added step time** is theoretically hideable for the measured H=8 unbatched profile; actual queue saving is **0 ms demonstrated**. The Oct. 17 physical launch-after-PI case had 0% overlap. Pre-accepted SD work before PI starts is untested. |
| **3. Gather scattered sectors/slices into one contiguous BRAM/SDRAM window** | Replaces several small PI transfers with one DMA; a firmware list can stage selected SD sectors contiguously in BRAM. | MCU firmware using existing SD-to-BRAM path: **0 added LUT / EBR**, but multiple calls remain until a batch protocol exists. A custom FPGA copy/descriptor engine ESTIMATE: 250–600 LUT, 50–150 FF, 0 EBR with existing BRAM; separate 4-KiB ring adds about 4 EBR. SDRAM staging is blocked while N64 PI SDRAM is active. | Eight PI pieces save seven fixed starts: about **0.013 ms/token** if the older 1.9 µs/start measurement applies (ANALYTIC, not PWD=5-specific); CPU command savings are unmeasured. No byte-transfer time is removed. |
| **4. Deeper PI read FIFO** | Could avoid occasional FIFO-empty bubbles; removes no bytes or N64 PI cycles. | 64-byte read FIFO: ESTIMATE 1 EBR or 448 extra FFs, plus 30–100 LUT for control. One EBR is below the historical 7-block headroom, but current timing fit is unknown. No stock feature displaced. | **0 ms/token demonstrated.** Physical PWD=5 best measured rate is 14.763 MB/s. Buffer depth alone does not show that a faster PWD<5 DOM1 setting is safe or achievable; only pursue if traces show underruns. |
| **5. Cart-SDRAM row/bank placement** | May improve locality for future random expert/Engram access. | **0 LUT / 0 EBR** for layout-only changes. No stock feature displaced. | **0 ms demonstrated** on current sequential weight streams. Source maps 2,048-byte active-row extent via address[25:11]; random-access row-hit benefit is unmeasured. |
| **6. Existing direct SD-to-BRAM and adjacent-sector batching** | Avoids host/CPU copies; combines adjacent sectors into longer CMD18 runs when supplied in adjacent order. | Existing firmware/RTL: **0 added LUT / EBR**. No feature displaced. | No demonstrated gain for unrelated random LBAs. sd_optimize_sectors groups consecutive entries but does not sort the table. Measure actual LBA locality before crediting savings. |

**Concurrency boundary — SOURCE plus MEASURED-PHYS:** memory_arbiter gates non-N64 SDRAM/flash requests while PI is active but does not gate BRAM requests. n64_pi marks the SDRAM ROM window active; the 0x1FFE0000 BRAM buffer does not set that flag. A pre-accepted SD DMA to BRAM is therefore eligible while PI reads cart SDRAM. BRAM still has its own N64 > config > USB > SD priority if those clients contend. sd_dat can stop the SD clock at multi-block boundaries when RX FIFO occupancy is high and sets an error on RX FIFO full; these are source behaviors, not proof of safe overlap on a physical card. Physical Oct. 17 test launched a 64-KiB PI DMA and then called the synchronous SD-read API: sequential and concurrent totals were both 5,290 µs, and time inside the SD call was 5,288 µs. That issue order realizes 0% overlap; it does not test an SD request accepted before PI starts. The 327.7-µs study bound applies to SDRAM-targeted contention and should not be treated as a BRAM result.

The measured 14.763 MB/s PI rate is a physical PWD=5 streaming result, not proof that a deeper FIFO can raise it. A separate X5 physical profile measured a 560.232-ms steady wall period and 578.981 ms with the SD8 hold, an 18.749-ms/token difference. Those full-token profiles are not the same metric as the isolated H=8 access-pattern test above; treat the delta as measured incremental wall cost for that test, not raw SD service time or guaranteed queue savings.

## C. Tensor64-only gateware and MCU firmware side-thread

A private side-build could remove unused 64DD paths, selected save emulation, unused CIC options, and ISViewer/debug features, then use any measured reclaimed logic for descriptors and buffer ownership. No per-feature LUT/FF/EBR saving is available without synthesis. CIC boot support, save compatibility, USB update control, and the stock memory map are functional requirements until explicitly tested; do not count their removal as free headroom.

The useful design is a model-aware MCU prefetch scheduler that loads SD sectors into BRAM or stages large resident banks in the existing 64-MiB cart SDRAM while PI is idle, then lets N64 PI stream contiguous windows. About 45 MiB is allocated as idle capacity for candidate experts in the current codesign plan (ANALYTIC, not physical memory inventory). Custom gateware cannot exceed measured PWD=5 PI throughput just by adding a FIFO. Stock SDRAM/flash arbitration prevents background writes during PI reads; BRAM is the only source-level candidate destination for overlap, and physical overlap remains unproven.

**Update/recovery risk:** update.c backs up MCU, FPGA, and bootloader chunks and updates them in sequence. lcmxo2.c erases UFM/configuration, programs pages, then verifies them. Source does not prove dual-image rollback or recovery after a corrupt FPGA update or failed USB path. The upstream build guide describes dedicated Tag-Connect interfaces and warns initial programming interruption can break the normal UART path. A custom side-build should keep the stock image and hashes, version the MCU/FPGA protocol together, and prove recovery on a sacrificial cart before use. This task performed no flash or console operation.

## D. Ranked recommendation and first experiment

| Rank | Action | Per-token opportunity | Effort / risk |
|---:|---|---:|---|
| 1 | Repack H=8 co-accessed records into measured sector clusters. | **5.55 ms** on the measured 1.51-MiB access-pattern comparison; actual model-quality/layout compatibility remains open. | Low; no FPGA risk. |
| 2 | Prototype pre-accepted async SD-to-BRAM request, then an eight-LBA queue. | Up to **6.53 ms** hideable for the measured unbatched profile; **0 ms proven**. Do not add this to rank 1 savings; they address the same SD work. | Medium firmware/protocol effort; moderate buffer ownership risk; unknown timing if FPGA control is added. |
| 3 | Batch gather into one contiguous BRAM region and issue one PI DMA. | About **0.013 ms** fixed-start time for eight pieces using an older per-start estimate; more CPU time may be saved but is unmeasured. | Low firmware first; medium/high for an FPGA engine. |
| 4 | Row/bank layout changes. | **0 ms demonstrated** for sequential streaming; random workload benefit unknown. | Low; software data-layout validation needed. |
| 5 | Deeper PI FIFO. | **0 ms demonstrated.** | Medium effort and highest timing sensitivity relative to likely gain. |
| 6 | Full custom Tensor64 gateware/MCU build. | Enables ranks 2–3 and feature pruning; no independent speedup established. | Highest maintenance and recovery risk; keep as a side-thread. |

**Smallest next experiment:** add only enough MCU command handling to accept one 512-byte SD read into the existing BRAM buffer and return before card service completes. Confirm the request is accepted, then launch a 64-KiB PWD=5 PI read from cart SDRAM while the SD read runs; wait for both, check CRC/data, and compare total time to serial controls. This pre-submit order tests the unmeasured case. The existing launch-PI-then-call-SD test already showed no overlap. Do not spend FPGA LUTs or flash a production cart before this succeeds.

## What changed in 2025–2026

- Upstream SC64 main is pinned at a1e7996, dated 2025-05-09; the current tree checked for this survey has no newer gateware snapshot. Latest official release remains v2.20.2 (2024-11-18). These dates are upstream-history facts, not evidence of current hardware mapping.
- Lattice Rev. 4.7 datasheet is dated July 2026 and gives 34 Kbit distributed RAM; older Lattice material and product page give 54 Kbit. Budget conservatively pending clarification.
- Tensor64 physical PWD=5 stream measured 14.763 MB/s, above the prior PWD=7 result. Oct. 17 physical SD/PI test showed 0% overlap for launch-after-PI issue ordering; older optimistic overlap interpretations are superseded for that order.
- Physical SD layout tests found large H=8 latency differences between random and clustered access patterns; this is software/data-layout evidence, not a trained-model quality result.

## What not to do

- Do not call the 2022 map current or claim 3,185 LUT / 7 EBR as guaranteed current spare capacity.
- Do not treat all 6,864 LUTs or 6,864 PFU registers as free, or budget 54 Kbit distributed RAM without vendor clarification.
- Do not predict async overlap from the launch-after-PI test; it measured none. Do not assume a pre-accepted queue works until physically tested.
- Do not claim deeper FIFO raises the measured 14.763 MB/s rate without a faster PWD timing sweep.
- Do not count software layout gains and queue hiding as additive savings on the same SD reads.
- Do not confuse cartridge SDRAM row behavior with N64 RDRAM, or host-side USB throughput with N64 PI bandwidth.
- Do not revive the historical sdio branch wholesale: it is divergent and has no physical performance proof. Reuse only after reviewing its source and arbiter assumptions.
- Do not delete CIC/save/update functions or flash experimental firmware on a production cart before compatibility and recovery checks.

## Open questions

1. What are current-source Diamond LUT/FF/EBR counts and current worst-path slack? The available report is 2022; local Diamond/free license was not available for this research pass.
2. Can an SD-to-BRAM request accepted before PI activity actually overlap on a physical N64, with correct CRC and no buffer race?
3. Does the trained Tensor64 retrieval workload permit the measured sector clustering without lowering model quality?
4. How much of the X5 SD8 hold's 18.749-ms/token delta is SD service, command/setup, and host/runtime overhead?
5. Which stock features can be removed safely, and how many resources would each deletion release?
6. What cart hardware/firmware revisions and recovery path correspond to the historical release build and current source?

## Opened-source log and primary-source table

The following 38 primary source artifacts were inspected for this audit; paths and symbols are given so the findings can be reproduced. Private corpus and physical assets remain outside Git.

| ID | Primary source opened | Locator / use |
|---|---|---|
| S01 | Lattice MachXO2 Family Data Sheet, FPGA-DS-02056 Rev. 4.7 | Table 1.1 p.12, §2.2 p.15; 6,864 LUT4, EBR/RAM/PLL totals. https://www.latticesemi.com/view_document?document_id=38834 |
| S02 | Lattice MachXO2 Family Data Sheet, Rev. 3.4 | Table 1-1 p.2; older 54-Kbit distributed-RAM entry. |
| S03 | Lattice MachXO2 product page | Current product summary; 54-Kbit distributed-RAM discrepancy. https://www.latticesemi.com/Products/FPGAandCPLD/MachXO2 |
| S04 | Lattice Memory Usage Guide FPGA-TN-02159 | Memory mapping modes and EBR/distributed RAM distinctions. |
| S05 | Lattice sysCLOCK PLL Design and Usage Guide FPGA-TN-02157 | PLL terminology and phase behavior. |
| S06 | Lattice FPGA Programming and Configuration Usage Guide FPGA-TN-02155 Rev. 5.0 | Configuration/programming and recovery limits. |
| S07 | Official SummerCart64 v2.0.0-alpha.1 SC64.zip release asset | Members sc64_impl1.mrp lines 8–60 and sc64_impl1.twr lines 78–90, 621–622; private capture manifest records provenance/hash. https://github.com/Polprzewodnikowy/SummerCart64/releases/download/v2.0.0-alpha.1/SC64.zip |
| S08 | Official SummerCart64 v2.0.0-alpha.1 release record | Published 2022-11-10; source-to-image correspondence unestablished. https://github.com/Polprzewodnikowy/SummerCart64/releases/tag/v2.0.0-alpha.1 |
| S09 | Official SummerCart64 issue #54 and maintainer comment | Qualitative -6 timing-margin warning, dated 2023. https://github.com/Polprzewodnikowy/SummerCart64/issues/54#issuecomment-1826889540 |
| S10 | Official SummerCart64 current releases | Latest listing v2.20.2. https://github.com/Polprzewodnikowy/SummerCart64/releases |
| S11 | Official SummerCart64 v2.19.0 release page | Release notes and claims reviewed against available evidence. https://github.com/Polprzewodnikowy/SummerCart64/releases/tag/v2.19.0 |
| S12 | SC64 source fw/project/lcmxo2/sc64.ldf | Device identity and source files at pinned a1e7996. |
| S13 | SC64 source fw/project/lcmxo2/sc64.lpf | 100-MHz clk constraint; SDRAM input/output delays. |
| S14 | SC64 source fw/rtl/top.sv | PLL, SD DMA, memory buses and controller wiring. |
| S15 | SC64 source fw/rtl/vendor/lcmxo2/pll.sv | CLKOP internal clock and CLKOS SDRAM output. |
| S16 | Generated SC64 PLL fw/rtl/vendor/lcmxo2/generated/pll_lattice_generated.v | 50-to-100-MHz generated configuration, 270-degree CLKOS phase. |
| S17 | SC64 source fw/rtl/memory/memory_arbiter.sv | SDRAM/flash gating and BRAM requests. |
| S18 | SC64 source fw/rtl/n64/n64_pi.sv | PI active-window flags and BRAM map. |
| S19 | SC64 source fw/rtl/n64/n64_pi_fifo.sv | Four 16-bit words per FIFO. |
| S20 | SC64 source fw/rtl/memory/memory_sdram.sv | Address split, row-hit and SDRAM timings. |
| S21 | SC64 source fw/rtl/memory/memory_bram.sv | BRAM buffers and memory shapes. |
| S22 | SC64 source fw/rtl/mcu/mcu_top.sv | MCU memory buffer. |
| S23 | SC64 source fw/rtl/n64/n64_cic.sv | CIC RAM and boot-related logic. |
| S24 | Generated FIFO IP fw/rtl/vendor/lcmxo2/generated/fifo_8kb_lattice_generated.v | FIFO depth 1,024 × 8 bits. |
| S25 | SC64 source fw/rtl/vendor/lcmxo2/fifo_8kb.sv | FIFO wrapper/instantiation. |
| S26 | SC64 source fw/rtl/usb/usb_ft1248.sv | USB RX/TX FIFO consumers. |
| S27 | SC64 source fw/rtl/sd/sd_dat.sv | SD RX/TX FIFO consumers. |
| S28 | SC64 source sw/controller/src/cfg.c | CMD_ID_SD_READ target validation and synchronous call. |
| S29 | SC64 source sw/controller/src/sd.c | sd_read_sectors, CMD18/sd_sync/CMD12, adjacent-run coalescing. |
| S30 | SC64 source sw/controller/src/update.c | Update backup/prepare/MCU-FPGA-bootloader sequencing. |
| S31 | SC64 source sw/controller/src/lcmxo2.c | UFM/config erase, page programming, read-back verification. |
| S32 | SC64 source fw/project/lcmxo2/build.sh and .github/workflows/build.yml | TWR frequency parsing; CI license secret and published artifacts. |
| S33 | SC64 docs/01_memory_map.md | N64-visible regions and buffers. |
| S34 | SC64 docs/06_build_guide.md | Diamond build/programming guidance and initial programming caveat. |
| S35 | Historical official SC64 sdio branch, pinned in SC64_SDIO_HISTORY.md | Prior cart-side SD DMA concept and source-level priority; no physical result. |
| S36 | Tensor64 physical notes: 2026-10-17 SD measured v1.1; 2026-10-14 PWD=5; 2026-10-14 concurrent-bus note; X5 v6 results at d847cc6 | Physical SD/PI/stream measurements and their stated limits. |
| S37 | SC64 source fw/rtl/memory/memory_dma.sv | SD RX FIFO to memory-DMA flow control. |
| S38 | SC64 source fw/rtl/sd/sd_clk.sv | SD clock-stop behavior. |

**Key physical evidence files:** docs/research_notes/2026-10-17_sd_measured_v1.md (3-console-repeat SD and PI/SD profiles); docs/research_notes/2026-10-14_trained_G3_PI_PWD5_physical_v1.md (PWD=5 rate); docs/research_notes/2026-10-14_n64_concurrent_bus_capabilities_v1.md (older ~1.9-µs PI fixed-start estimate); docs/research_notes/2026-10-21_x5v6_physical_results_v1.md at commit d847cc6 (token wall periods). The October 17 physical test supersedes the older note's optimistic SD-overlap interpretation for issue-after-PI ordering.
