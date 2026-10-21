# SC64 FPGA spare capacity and Tensor64 data-mover survey v1

**Date:** 2026-10-21. **Scope:** research only; no console access, firmware flashing, or FPGA build. Evidence labels distinguish REPORTED values (with DATASHEET, SOURCE, or MEASURED-PHYS provenance), ANALYTIC derivations, HYPOTHESES, and ESTIMATES. Every key numerical claim is indexed below to an opened source locator. REPORTED does not mean remeasured in this audit.

## Decision summary

A captured official v2.0.0-alpha.1 package contains a real Diamond map and timing report. REPORTED/SOURCE: that **historical 2022 build** used 3,679/6,864 LUT4s, 2,263/6,864 PFU registers, 19/26 EBRs, 48 LUT4s configured as distributed RAM, and 1/2 PLLs; its 100-MHz timing report gives 0.215 ns slack on the worst path and 102.197 MHz maximum frequency [S07]. This is baseline evidence, not a current map: source-to-release mapping is unestablished, and the currently pinned source is from 2025 [S08, S12].

Two measured options address the eight-read SD cost. REPORTED/MEASURED-PHYS: H=8 sector clustering changed added step cost from 6.53 to 0.98 ms [S37], an ANALYTIC **5.55 ms/token difference**. A later physical test found that issuing the stock raw SD_READ-to-BRAM command before a 64-KiB PI DMA saved **5.41 ms/token** across eight reads, with no measurable weight-DMA slowdown [S48]. This needs no FPGA change. The older 0%-overlap result used a blocking libcart call order; it did not show a hardware limit [S37, S48]. A multi-LBA autonomous queue remains untested. Keep all ML compute off the FPGA.

## A. Device capacity, stock use, and timing

**Device identity — REPORTED/SOURCE:** pinned upstream commit [a1e7996d2cbece686820a5c785029c68514f17b0](https://github.com/Polprzewodnikowy/SummerCart64/tree/a1e7996d2cbece686820a5c785029c68514f17b0), fw/project/lcmxo2/sc64.ldf, target LCMXO2-7000HC-6TG144C [S12].

| Resource | Device total | Stock use evidence |
|---|---:|---|
| LUT4 | **6,864** — REPORTED/DATASHEET, Lattice MachXO2 Family Data Sheet FPGA-DS-02056 Rev. 4.7, Table 1.1 [S01] | REPORTED/SOURCE: historical MRP shows **3,679 used**; ANALYTIC difference is **3,185 nominally unused (46%)**. Current-source mapping unknown [S07]. |
| Fabric registers | **6,864 PFU registers** — REPORTED/DATASHEET-derived from Table 1.1 and §2.2.1: 858 PFUs × 4 slices × 2 registers/slice [S01] | REPORTED/SOURCE: historical MRP shows **2,263 PFU registers used**; ANALYTIC difference is **4,601 nominally unused**. It separately reports 145/345 PIO registers [S07]. |
| EBR | **26 × 9 Kbit; 240 Kbit aggregate** — REPORTED/DATASHEET, Table 1.1 [S01] | REPORTED/SOURCE: historical MRP shows **19 used**; ANALYTIC difference is **7 unused**. Current RTL inventory estimate: **17–19 used**, mapping not proven [S07, S21–S27]. |
| Distributed RAM | **34 Kbit** — REPORTED/DATASHEET Rev. 4.7, Table 1.1 [S01] | REPORTED/SOURCE: historical MRP reports **48 LUT4s** configured as distributed RAM; it gives no directly comparable bit total [S07]. Lattice product page and Rev. 3.4 datasheet state 54 Kbit [S02–S03]. Treat vendor discrepancy as unresolved; budget the lower 34-Kbit table value. |
| PLL | **2** — REPORTED/DATASHEET, Table 1.1 [S01] | REPORTED/SOURCE: historical MRP shows **1 used**; ANALYTIC difference is **1 unused**. Current source has one PLL instance [S07, S14–S16]. |

**Historical mapped result — REPORTED/SOURCE, official release artifact:** v2.0.0-alpha.1 `SC64.zip`, member `sc64_impl1.mrp`, lines 8–16 and 21–60 [S07]. Diamond 3.12.1.454 mapped MachXO2 LCMXO2-7000HC, TQFP144, speed grade 6 on 2022-11-10 [S08]. Archive SHA-256 in the local corpus manifest: 5a7b24177b9199d9c7fe5669fa77abe0269007243b18d9e70d9809b4b7f89035. The package is kept private because redistribution rights for the captured bundle are unresolved; this note contains only aggregate report values and locators. The current exact gateware map remains unknown.

**Upstream-first check:** REPORTED/SOURCE: local history includes issue #54's qualitative timing concern, PR #75's Verilator benches and FPGA fixes, PR #19's LCMXO2 migration, and a divergent 2021 SDIO DMA branch [S09, S36, S44–S45]. PR #75 changes the DMA/SD/memory RTL and adds fixed-stimulus benches; the local history notes no assertions or golden outputs [S36, S44]. PR #19 moved the project to LCMXO2; it is not a current utilization report [S45]. No current-source utilization report or physical result for the SDIO branch was found. The older SDIO branch had a smaller RX FIFO and a fixed-priority SDRAM arbiter; that source history is not proof of current SD-to-BRAM behavior [S36, S17].

**Evidence key:** REPORTED = value or behavior stated by an opened primary artifact; its subtype identifies DATASHEET, SOURCE, or MEASURED-PHYS provenance. ANALYTIC = arithmetic from cited reported inputs. ESTIMATE = engineering budget without a synthesis result. HYPOTHESIS = proposed behavior without physical proof. Source IDs below give exact paths and selectors.

**Source inventory estimate — REPORTED/SOURCE dimensions; ESTIMATE mapping:** `memory_bram` buffer is 4,096×16 bits (8 KiB), EEPROM arrays total 2×1,024×8, DD buffer is 512×16, FlashRAM buffer is 64×16, CIC RAM is 512×32, and MCU buffer is 512×16 [S21–S23]. USB and SD each instantiate RX/TX FIFO IP at 1,024×8 bits (1 KiB each) [S24–S27]. ANALYTIC sum is about 18 KiB; counting larger arrays at roughly one 9-Kbit EBR per KiB gives an ESTIMATE of about 18 EBR, with shape, inference, and duplication yielding a **17–19 EBR** range. Small FlashRAM may map to distributed RAM or add an EBR. This is not a substitute for the historical report or a current synthesis.

**Clock and timing evidence:** REPORTED/SOURCE: the single internal fabric clock is `clk` at 100 MHz from the 50-MHz input PLL CLKOP. PLL CLKOS is also 100 MHz at 270-degree phase and is forwarded to SDRAM through ODDRXE. `n64_si_clk`, `n64_cic_clk`, and external `mcu_clk` are synchronized/edge-detected while logic runs on `clk`; they are input signals, not separate RTL state-machine domains. The SD card `sd_clk` is divided and stoppable, generated from `clk`. `sc64.lpf` constrains `clk` at 100 MHz and gives SDRAM I/O delays [S13–S16, S23, S42, S46–S47]. REPORTED/SOURCE: the historical TWR member reports 4,096 paths scored, zero timing errors, 0.215 ns margin on the N64 PI DQ input to `pi_flash_active` path, 9.469 ns delay, five logic levels, and 77.8% routing [S07]. Its summary reports 102.197 MHz maximum frequency [S07]. ANALYTIC: that historical margin makes new logic on PI decode/arbitration paths timing-sensitive even if resource counts fit. Current slack is unknown. A maintainer’s 2023 issue #54 comment says the then-current design barely meets timing at speed grade -6; it is qualitative, not a current slack report [S09].

## B. Data movers without FPGA ML compute

All added logic estimates are architectural estimates, not synthesis. Method: 100–250 LUT budgets a small queue FSM, eight-entry producer/consumer state, address/length checks, and status; 250–600 LUT adds source/destination address generators, a copy mux, and transfer fencing. Both assume reuse of the existing 16-bit path and BRAM. A single candidate in the 100–600 LUT / four-EBR range fits the *arithmetic* of the historical 3,185-LUT / 7-EBR headroom; current fit and timing are **unproven**. Separate 4-KiB rings for both queue and gather would exceed that historical EBR remainder, so share the existing BRAM buffer or one ring.

| Candidate | N64 work removed per token | Added cost, historical headroom fit, and stock impact | Saved time / confidence |
|---|---|---|---|
| **1. Cluster SD sectors in the model/data layout** | Fewer random 512-byte SD transactions for co-accessed Engram rows; no new N64 data-mover command when the cluster is contiguous [S37]. | **0 LUT / 0 EBR; fits without consuming FPGA headroom.** Software/model data-layout change; no stock capability displaced. | **REPORTED/MEASURED-PHYS:** H=8, 1.51-MiB profile adds 6.53 ms unbatched and 0.98 ms clustered [S37]. **ANALYTIC:** difference is 5.55 ms/token. This does not establish that a trained model preserves quality under this layout. |
| **2. Raw async SD-to-BRAM read, then PI overlap; multi-LBA queue is future work** | Removes most SD wait from the N64 token by issuing stock SD_READ into BRAM before the next cart-SDRAM PI DMA; a list queue could also remove repeated N64 command/wait handling [S28–S29, S48]. | Measured one-read path uses **0 added LUT / 0 EBR**, existing 8-KiB BRAM and stock command path [S21, S34, S48]. Optional firmware queue can reserve existing BRAM; optional FPGA descriptors/control are **ESTIMATE:** 100–250 LUT, 50–150 FF, with current timing unknown. A separate 4-KiB ring is about 4 EBR. No stock feature must be removed. | **REPORTED/MEASURED-PHYS:** eight-read token saved 5.41 ms contiguous and 5.44 ms with 48-MiB scattered weight placement; one SD read added only 0.211 ms exposed under a 64-KiB DMA, and that DMA slowed 0.0005% [S48]. A multi-LBA queue and hiding the 155-µs sector-setup command remain unmeasured; the latter is an ANALYTIC ~1.2 ms/token opportunity for eight reads [S48]. |
| **3. Gather scattered sectors/slices into one contiguous BRAM/SDRAM window** | Replaces several small PI transfers with one DMA; firmware can stage selected SD sectors contiguously in BRAM [S28–S29]. | Existing SD-to-BRAM path: **0 added LUT / 0 EBR**, but multiple calls remain without a batch protocol. FPGA copy/descriptor engine **ESTIMATE:** 250–600 LUT, 50–150 FF, 0 EBR using existing BRAM; separate 4-KiB ring adds about 4 EBR. Fits historical arithmetic; current timing unknown. No stock feature need be dropped. SDRAM staging is gated while N64 PI SDRAM is active [S17–S18]. | **ANALYTIC/ESTIMATE:** eight PI pieces could save about 0.013 ms/token if the older 1.9-µs fixed-start estimate applies [S39]; this is not PWD=5-specific and is not a fresh physical measurement. CPU command savings are unmeasured. No byte-transfer time is removed. |
| **4. Deeper PI read FIFO** | Could avoid occasional FIFO-empty bubbles; removes no bytes or N64 PI cycles [S19]. | **ESTIMATE:** 64-byte FIFO uses 1 EBR or 448 extra FFs, plus 30–100 LUT control. Both fit the historical 7-EBR / 3,185-LUT headroom arithmetically; current timing fit unknown. No stock feature need be displaced. | **REPORTED/MEASURED-PHYS:** 0 ms/token improvement demonstrated; PWD=5 stream rate is 14.763 MB/s [S38]. FIFO depth alone does not show that faster PWD<5 DOM1 timing is safe or achievable. Pursue only if traces show underruns. |
| **5. Cart-SDRAM row/bank placement** | May improve locality for future random expert/Engram access; no N64 work is removed for the current sequential stream. | Layout-only: **0 LUT / 0 EBR; fits without FPGA changes.** No stock feature displaced. | **HYPOTHESIS:** 0 ms/token demonstrated on current sequential streams. Source uses address[25:11] as the active bank/row selector, a 2,048-byte extent; random-access row-hit benefit is unmeasured [S20]. |
| **6. Existing direct SD-to-BRAM and adjacent-sector batching** | Avoids a CPU/host copy and combines adjacent sectors into longer CMD18 runs when supplied in adjacent order [S29]. | Existing firmware/RTL: **0 added LUT / 0 EBR; fits without FPGA changes.** No feature displaced. | **REPORTED/SOURCE:** `sd_optimize_sectors` groups consecutive entries but does not sort the table [S29]. The separate raw asynchronous BRAM path has measured overlap (candidate 2); batching unrelated random LBAs still needs an LBA-locality result. |

**Concurrency boundary — REPORTED/SOURCE + REPORTED/MEASURED-PHYS:** `memory_arbiter` gates non-N64 SDRAM/flash requests while PI is active but does not gate BRAM requests [S17]; `n64_pi` marks the cart-SDRAM ROM window active, while the 0x1FFE0000 BRAM buffer does not set that flag [S18, S34]. BRAM still has its own N64 > config > USB > SD priority [S17]. `sd_dat` can stop the SD clock at multi-block boundaries when RX FIFO occupancy is high and flags RX FIFO full [S27, S41–S42]. On Oct. 17, the 64-KiB PI DMA was launched before the blocking libcart SD-read call; the 5,290-µs totals and 5,288-µs SD call show 0% overlap for that software ordering [S37]. On Oct. 21, a physical test issued raw SD_READ to BRAM before a 64-KiB cart-SDRAM PI DMA: PI time changed by +0.0005%, the SD read finished before PI in 200/200 trials, and the eight-read token saved 5.41–5.44 ms [S48]. The same SD_READ targeting cart SDRAM was hidden in 0/20 trials [S48]. Thus overlap is demonstrated for the BRAM path and this tested order; source eligibility alone was not the proof.

REPORTED/MEASURED-PHYS: 14.763 MB/s PI is a physical PWD=5 streaming result, not proof that a deeper FIFO can raise it [S38]. A separate X5 physical profile measured 560.232-ms steady wall time and 578.981 ms with the SD8 hold [S40]. ANALYTIC: their 18.749-ms/token difference is an incremental full-profile wall delta, not raw SD service time or guaranteed queue savings; it is distinct from the isolated H=8 access-pattern test.

## C. Tensor64-only gateware and MCU firmware side-thread

A private side-build could remove unused 64DD paths, selected save emulation, unused CIC options, and ISViewer/debug features, then use any measured reclaimed logic for descriptors and buffer ownership. HYPOTHESIS: this creates design space, but no per-feature LUT/FF/EBR savings are known without synthesis. The measured SD/PI overlap already works through the stock BRAM path, so custom gateware is not needed for that gain [S48]. CIC boot support, save compatibility, USB update control, and the stock memory map are functional requirements until explicitly tested; do not count their removal as free headroom [S21–S23, S34].

HYPOTHESIS: a model-aware MCU prefetch scheduler could load SD sectors into BRAM or stage resident banks in the existing 64-MiB cart SDRAM while PI is idle, then let N64 PI stream contiguous windows. ANALYTIC: about 45 MiB is allocated as idle capacity for candidate experts in the current codesign plan, not a physical memory inventory [S43]. Adding a FIFO alone does not establish throughput above the measured PWD=5 PI result [S38]. REPORTED/SOURCE: SDRAM/flash arbitration gates background requests during PI reads; BRAM is the only source-level destination candidate for overlap [S17–S18]. REPORTED/MEASURED-PHYS: raw SD_READ-to-BRAM overlap with PI is proven in the tested pre-submit order; SD-to-cart-SDRAM overlap is not [S48].

**Update/recovery risk — REPORTED/SOURCE:** `update.c` backs up MCU, FPGA, and bootloader chunks and updates them in sequence [S30]. `lcmxo2.c` erases UFM/configuration, programs pages, then verifies them [S31]. Source does not prove dual-image rollback or recovery after a corrupt FPGA update or failed USB path. The upstream build guide describes dedicated Tag-Connect interfaces and warns that interrupting initial programming can break the normal UART path [S35]. HYPOTHESIS/recommendation: keep the stock image and hashes, version MCU/FPGA protocol together, and prove recovery on a sacrificial cart before use. This audit performed no flash or console operation.

## D. Ranked recommendation and first experiment

| Rank | Action | Per-token opportunity | Effort / risk |
|---:|---|---:|---|
| 1 | Integrate the raw async SD_READ-to-BRAM path into the current token runtime, issuing it before a weight PI DMA. | REPORTED/MEASURED-PHYS: **5.41–5.44 ms saved per eight reads**; no measurable PI slowdown in the probe [S48]. | Low/medium firmware effort; buffer ownership and full-token correctness must be checked. No FPGA change. |
| 2 | Repack H=8 co-accessed records into measured sector clusters. | ANALYTIC: **5.55 ms** difference in the measured 1.51-MiB comparison [S37]; model-quality/layout compatibility remains untested. This acts on the same SD work as rank 1, so gains are not additive. | Low; no FPGA risk. |
| 3 | Add a multi-LBA queue or pre-issue SECTOR_SET while another chunk streams. | ANALYTIC opportunity: about **1.2 ms/token** for eight 155-µs setup commands; queue/overlap not measured [S48]. | Medium firmware/protocol effort; moderate buffer ownership risk; FPGA control remains optional and timing-unknown. |
| 4 | Batch gather into one contiguous BRAM region and issue one PI DMA. | ANALYTIC/ESTIMATE: about **0.013 ms** fixed-start time for eight pieces only if the older estimate applies [S39]; further CPU saving is unmeasured. | Low firmware first; medium/high for an FPGA engine. |
| 5 | Row/bank layout changes. | HYPOTHESIS: **0 ms demonstrated** for sequential streaming; random workload benefit unknown [S20]. | Low; software data-layout validation needed. |
| 6 | Deeper PI FIFO. | REPORTED/MEASURED-PHYS: **0 ms demonstrated** [S38]. | Medium effort and highest timing sensitivity relative to likely gain. |
| 7 | Full custom Tensor64 gateware/MCU build. | HYPOTHESIS: may enable ranks 3–4 or feature pruning; no independent speedup established. | Highest maintenance and recovery risk; keep as a side-thread. |

**Smallest next experiment — HYPOTHESIS test plan:** the isolated pre-submit overlap experiment is now complete and passed [S48]. The next smallest step is firmware-only integration: issue the tested raw SD_READ into the existing BRAM buffer before the next cart-SDRAM PI DMA, poll and copy at the tested 5/5/15/1 timing, then compare full-token latency and output/weight checksums against the current libcart path. The probe's 2,000+ byte checks and 50 paired eight-read runs passed, but production runtime correctness and model-quality compatibility remain open [S48]. Do not spend FPGA LUTs or flash a production cart before that integration is reviewed.

## What changed in 2025–2026

- REPORTED/SOURCE: upstream source is pinned at a1e7996 (2025-05-09); current upstream listing checked for this survey has no newer gateware snapshot. The latest official release listing is v2.20.2 (2024-11-18) [S10, S12]. These are upstream-history facts, not evidence of current hardware mapping.
- REPORTED/DATASHEET: Rev. 4.7's revision history dates it July 2025; its Table 1.1 gives 34 Kbit distributed RAM, while the current Lattice product page (catalog entry dated Aug. 19, 2026) and Rev. 3.4 Table 1-1 state 54 Kbit [S01–S03]. Budget the lower value pending clarification; the mismatch remains unresolved.
- REPORTED/MEASURED-PHYS: Tensor64 PWD=5 stream measured 14.763 MB/s, above the prior PWD=7 result. Oct. 17's launch-PI-then-blocking-libcart order measured 0% overlap; Oct. 21 proved raw SD_READ-to-BRAM can overlap a 64-KiB PI stream, saving 5.41–5.44 ms over eight reads without measurable PI slowdown. SD_READ-to-cart-SDRAM remains gated [S37–S39, S48].
- REPORTED/MEASURED-PHYS: physical SD layout tests found a large H=8 latency difference between random and clustered access patterns; this is software/data-layout evidence, not a trained-model quality result [S37].

## What not to do

- Do not call the 2022 map current or claim 3,185 LUT / 7 EBR as guaranteed current spare capacity [S07, S12].
- Do not treat all 6,864 LUTs or PFU registers as free, or budget 54 Kbit distributed RAM without vendor clarification [S01–S03, S07].
- Do not treat the Oct. 17 blocking-libcart 0%-overlap result as a hardware limit; the Oct. 21 BRAM-targeted raw SD_READ path overlaps physically [S37, S48]. A multi-LBA queue remains untested.
- Do not expect SD_READ targeting cart SDRAM to overlap weight PI DMA; the physical test observed completion after DMA in 0/20 cases [S48].
- Do not claim deeper FIFO raises the measured 14.763 MB/s rate without a faster PWD timing sweep [S38].
- Do not count software layout gains and queue hiding as additive savings on the same SD reads [S37].
- Do not confuse cartridge SDRAM row behavior with N64 RDRAM, or host-side USB throughput with N64 PI bandwidth [S20, S38].
- Do not revive the historical SDIO branch wholesale: it is divergent and has no physical performance proof [S36]. Reuse only after reviewing its source and arbiter assumptions.
- Do not delete CIC/save/update functions or flash experimental firmware on a production cart before compatibility and recovery checks [S21–S23, S30–S35].

## Open questions

1. What are current-source Diamond LUT/FF/EBR counts and current worst-path slack? The available report is 2022 [S07]; local Diamond/free license was not available for this research pass [S32–S33].
2. Can the measured raw SD_READ-to-BRAM sequence be integrated into the production runtime with safe buffer ownership and unchanged full-token outputs?
3. Can a multi-LBA queue or overlapped SECTOR_SET remove the remaining command/setup time without adding races?
4. Does the trained Tensor64 retrieval workload permit the measured sector clustering without lowering model quality?
5. How much of the X5 SD8 hold's 18.749-ms/token delta is SD service, command/setup, and host/runtime overhead [S40]?
6. Which stock features can be removed safely, and how many resources would each deletion release? What cart hardware/firmware revisions and recovery path correspond to the historical release build and current source?

## Key-claim ledger

| Claim | Evidence label and locator |
|---|---|
| MachXO2-7000HC totals: 6,864 LUT4, 6,864 PFU FF (derived), 26 EBR / 240 Kbit, 34 Kbit distributed RAM, 2 PLL | REPORTED/DATASHEET: S01 Table 1.1 p.12; §2.2 p.15 and §2.2.1 p.16 support PFU register derivation. |
| Historical stock mapping: 3,679 LUT4, 2,263 PFU FF, 19 EBR, 48 LUT4 distributed-RAM, 1 PLL | REPORTED/SOURCE: S07 `sc64_impl1.mrp` lines 8–16, 21–60. ANALYTIC headroom: 3,185 LUT4, 4,601 PFU FF, 7 EBR by subtraction. |
| Historical timing: 0.215 ns path margin; 102.197 MHz max; current slack unknown | REPORTED/SOURCE: S07 `sc64_impl1.twr` lines 78–90, 621–622. |
| Current design clocks and arbitration | REPORTED/SOURCE: S13–S18, exact constraints/instances/clock generation and request gates in table below. |
| H=8 1.51-MiB random/clustered step additions: 6.53/0.98 ms; difference 5.55 ms | REPORTED/MEASURED-PHYS: S37 Table A rows 96–97. ANALYTIC subtraction: 6.53 − 0.98 = 5.55 ms. |
| Launch-after-PI test: 5,290 µs both sequential and concurrent; 5,288 µs inside SD call; 0% overlap | REPORTED/MEASURED-PHYS: S37 §2/Table rows 68–70, §Hardware Concurrency Analysis lines 76–80. Does not test pre-accepted SD work. |
| PI PWD=5 14.763 MB/s vs PWD=7 11.982 MB/s | REPORTED/MEASURED-PHYS: S38 rows 7–11, 27–34. |
| X5 full-profile wall period 560.232 vs 578.981 ms | REPORTED/MEASURED-PHYS: S40 rows 28–32, 61–66. ANALYTIC difference 18.749 ms; not raw SD service. |
| Eight PI pieces could save 0.013 ms fixed-start time | ANALYTIC/ESTIMATE only: 7 × 1.9 µs from legacy 90-tick estimate S39 lines 34–48. Not current PWD=5 physical evidence. |
| Raw async SD_READ-to-BRAM overlaps 64-KiB cart-SDRAM PI; eight-read token savings 5.41–5.44 ms; SD-to-cart-SDRAM does not overlap | REPORTED/MEASURED-PHYS: S48 C3/C4/C6; strict verifier PASS and 22/24 frozen prediction checks hit. Multi-LBA queue and extra setup hiding remain unmeasured. |
| 45 MiB cart SDRAM is idle for candidate experts | ANALYTIC planning figure, not physical inventory: S43 lines 218–220, 298–301. |

## Opened-source log and primary-source table

The following 48 distinct artifacts were opened for this audit: 45 primary vendor, upstream, or physical-evidence records plus three local context/analysis notes (S36, S39, S43). All key claims are tied to an artifact and locator below; the private SC64 source snapshot is pinned at a1e7996. Local-only corpus files and private physical captures remain outside Git.

| ID | Opened artifact | Locator / use |
|---|---|---|
| S01 | Lattice MachXO2 Family Data Sheet FPGA-DS-02056 Rev. 4.7 | Table 1.1 p.12; §2.2 p.15 and §2.2.1 p.16: device totals, PFU/slice layout; revision history p.115 dates Rev. 4.7 July 2025. Lattice catalog entry for this PDF is dated Aug. 19, 2026. https://www.latticesemi.com/view_document?document_id=38834 |
| S02 | Lattice MachXO2 Family Data Sheet Rev. 3.4 | Table 1-1 p.2: 54-Kbit distributed-RAM value. https://www.latticesemi.com/-/media/LatticeSemi/Documents/DataSheets/MachXO23/FPGA-DS-02056-3-4-MachXO2-Family-Data-Sheet.ashx |
| S03 | Lattice MachXO2 product page | Current resource table lines 463–468 reports 54-Kbit distributed RAM; listed Rev. 4.7 PDF catalog date 8/19/2026. https://www.latticesemi.com/Products/FPGAandCPLD/MachXO2 |
| S04 | Lattice Memory Usage Guide FPGA-TN-02159 Rev. 1.4 | Memory mapping modes, EBR vs distributed RAM. https://www.latticesemi.com/view_document?document_id=39082 |
| S05 | Lattice sysCLOCK PLL Design and Usage Guide FPGA-TN-02157 Rev. 3.0 | PLL/phase terminology; compare against S15–S16. https://www.latticesemi.com/view_document?document_id=39080 |
| S06 | Lattice Programming and Configuration User Guide FPGA-TN-02155 Rev. 5.0 | Configuration/programming/recovery background. https://www.latticesemi.com/view_document?document_id=39085 |
| S07 | Official SC64 v2.0.0-alpha.1 `SC64.zip` | `sc64_impl1.mrp` lines 8–16, 21–60; `sc64_impl1.twr` lines 78–90, 621–622. Captured asset SHA-256 5a7b24177b9199d9c7fe5669fa77abe0269007243b18d9e70d9809b4b7f89035; rights unresolved, private copy not redistributed. https://github.com/Polprzewodnikowy/SummerCart64/releases/download/v2.0.0-alpha.1/SC64.zip |
| S08 | Official SC64 v2.0.0-alpha.1 release record | Release date and artifact association, 2022-11-10; source-to-image mapping unestablished. https://github.com/Polprzewodnikowy/SummerCart64/releases/tag/v2.0.0-alpha.1 |
| S09 | Official SC64 issue #54 maintainer comment | Qualitative speed-grade -6 timing margin concern, 2023. https://github.com/Polprzewodnikowy/SummerCart64/issues/54#issuecomment-1826889540 |
| S10 | Official SC64 releases page | Latest listed release v2.20.2 at audit date. https://github.com/Polprzewodnikowy/SummerCart64/releases |
| S11 | Official SC64 v2.19.0 release page | Release notes checked during upstream-first review. https://github.com/Polprzewodnikowy/SummerCart64/releases/tag/v2.19.0 |
| S12 | SC64 `fw/project/lcmxo2/sc64.ldf` | Device target declaration, line 2; pinned upstream commit a1e7996. |
| S13 | SC64 `fw/project/lcmxo2/sc64.lpf` | 100-MHz clock constraint line 217; SDRAM I/O delays lines 259–261. |
| S14 | SC64 `fw/rtl/top.sv` | PLL instantiation lines 85–90; SD DMA/controller and memory bus instances lines 188–261. |
| S15 | SC64 `fw/rtl/vendor/lcmxo2/pll.sv` | CLKOP/CLKOS connections lines 12–30; ODDRXE SDRAM clock output. |
| S16 | Generated SC64 `fw/rtl/vendor/lcmxo2/generated/pll_lattice_generated.v` | Tool configuration comment line 3 and frequency attributes lines 80–93: 50-to-100 MHz, 270-degree phase. |
| S17 | SC64 `fw/rtl/memory/memory_arbiter.sv` | SDRAM/flash gating lines 40–47; independent BRAM arbitration/priority lines 154–185. |
| S18 | SC64 `fw/rtl/n64/n64_pi.sv` | PI-active reset/set and target selection lines 161–165, 190–279; BRAM address path. |
| S19 | SC64 `fw/rtl/n64/n64_pi_fifo.sv` | Four 16-bit words per PI FIFO, lines 16–25. |
| S20 | SC64 `fw/rtl/memory/memory_sdram.sv` | Active bank/row selector `address[25:11]`, lines 84–85, 117; 2-KiB row comparison/transfer logic around 250. |
| S21 | SC64 `fw/rtl/memory/memory_bram.sv` | Data buffer lines 50–61; EEPROM 67–110; DD 117–134; FlashRAM 140–150. |
| S22 | SC64 `fw/rtl/mcu/mcu_top.sv` | MCU-side 512×16 buffer lines 260–306. |
| S23 | SC64 `fw/rtl/n64/n64_cic.sv` | N64 CIC/SI clocks synchronized into `clk` lines 15–36; CIC 512×32 RAM lines 150–163. |
| S24 | Generated SC64 `fw/rtl/vendor/lcmxo2/generated/fifo_8kb_lattice_generated.v` | FIFO IP depth/width tool declaration line 3; data width parameters lines 44–45. |
| S25 | SC64 `fw/rtl/vendor/lcmxo2/fifo_8kb.sv` | FIFO wrapper instantiation lines 1–23. |
| S26 | SC64 `fw/rtl/usb/usb_ft1248.sv` | USB FIFO interface/consumers; module connections in `top.sv` lines 153–181. |
| S27 | SC64 `fw/rtl/sd/sd_dat.sv` | RX FIFO high-water clock stop and full-FIFO error lines 258–290. |
| S28 | SC64 `sw/controller/src/cfg.c` | `CMD_ID_SD_READ` target validation and synchronous dispatch lines 705–722. |
| S29 | SC64 `sw/controller/src/sd.c` | `sd_read_sectors` CMD18/sync/CMD12 lines 565–599; adjacent-sector grouping lines 603–629. |
| S30 | SC64 `sw/controller/src/update.c` | Backup chunks lines 194–230; update ordering lines 309–339. |
| S31 | SC64 `sw/controller/src/lcmxo2.c` | UFM/config erase lines 219–224; page program and read-back verification lines 293–336. |
| S32 | SC64 `fw/project/lcmxo2/build.sh` | Diamond build, TWR frequency parsing, timing error exit lines 9–29. |
| S33 | SC64 `.github/workflows/build.yml` | Diamond license secret lines 34–36; build/artifact workflow lines 39–45. |
| S34 | SC64 `docs/01_memory_map.md` | Buffer and EEPROM/64DD/FlashRAM map rows 24–60; 0x1FFE0000 example lines 76–77. |
| S35 | SC64 `docs/06_build_guide.md` | Initial programming and dedicated Tag-Connect warning lines 72–119. |
| S36 | Local upstream-first record `SC64_SDIO_HISTORY.md` | Branch divergence line 7; separate SD-to-memory and N64 PI paths lines 25–34; no physical result. |
| S37 | Tensor64 `docs/research_notes/2026-10-17_sd_measured_v1.md` | PI/SD issue order and 0%-overlap result lines 63–80; H=8 profiles Table A lines 91–104. Physical captures remain in private asset store. |
| S38 | Tensor64 `docs/research_notes/2026-10-14_trained_G3_PI_PWD5_physical_v1.md` | PWD=5/PWD=7 rates lines 7–11; physical telemetry and calculation lines 23–34. |
| S39 | Tensor64 `docs/research_notes/2026-10-14_n64_concurrent_bus_capabilities_v1.md` | Legacy 90-tick/1.9-µs start estimate and transfer model lines 32–50; estimate only, not fresh PWD=5 evidence. |
| S40 | Tensor64 `docs/research_notes/2026-10-21_x5v6_physical_results_v1.md` | X5 token wall periods lines 28–32, 61–66; 18.749-ms full-profile delta lines 92–96. |
| S41 | SC64 `fw/rtl/memory/memory_dma.sv` | SD RX FIFO-to-memory DMA controller state and transfer lines 179–255. |
| S42 | SC64 `fw/rtl/sd/sd_clk.sv` | Clock divider pauses while `clock_stop` is set, lines 13–19. |
| S43 | Tensor64 `docs/research_notes/2026-10-19_codesign_lead_cursor.md` | Approx. 45-MiB idle candidate capacity, lines 218–220 and 298–301; analytic planning, not hardware inventory. |
| S44 | Official SC64 pull request #75, “[SC64][FW] Verilator tests + many bugfixes in the FPGA code” | Merged 2024-07-21; files endpoint shows 24 changed paths, including `memory_dma.sv`, `memory_sdram.sv`, `sd_dat.sv`, and fixed-stimulus benches. https://github.com/Polprzewodnikowy/SummerCart64/pull/75 |
| S45 | Official SC64 pull request #19, “[SC64][FW][HW][SW] New version based on LCMXO2 FPGA” | Merged 2022-11-10; files endpoint shows the LCMXO2 project and a broad migration diff. https://github.com/Polprzewodnikowy/SummerCart64/pull/19 |
| S46 | SC64 `fw/rtl/n64/n64_si.sv` | External `n64_si_clk` edge detection and sampling on internal `clk`, lines 8–29. |
| S47 | SC64 `fw/rtl/mcu/mcu_spi.sv` | External `mcu_clk` synchronization/edge detection on internal `clk`, lines 10–31. |
| S48 | Tensor64 `docs/research_notes/2026-10-21_sd_pi_overlap_physical_results_v1.md` | MEASURED-PHYS on SC64A9NQ69 under `sc64_session`; C0/C1/C3 200 trials, each C2 length 200, C4 50 pairs, C5 100, C6 20; strict verification PASS; 5.41–5.44 ms/token saved, no meaningful weight-PI slowdown, SD-to-cart-SDRAM overlap absent. Raw captures remain private. |

SC64 source rows S12–S35, S41–S42, and S46–S47 refer to the local pinned snapshot at `/Volumes/NVM/n64-research/n64-reference/flashcarts/sc64/source/`; private source bytes are not copied into this repository. The measured H=8 cost is an access-pattern comparison, not proof of model-quality compatibility. The Oct. 17 zero-overlap result applies to its launch-PI-then-blocking-libcart order; the Oct. 21 raw BRAM-targeted probe demonstrated overlap for the pre-submit order [S37, S48].
