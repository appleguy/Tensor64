# Argon Engram Handoff & Architecture Notes (2026-10-17)

## 1. What Is Done
- **`031ee13` (Engram Capacity v1.0 + Sweep JSON):** Initial synthesis of Engram v2/v3 capacity envelope across Cartridge SDRAM (64 MB) and MicroSD (up to 512 MB), with initial candidate jobs `L240`–`L248`.
- **`eef580e` (Engram Capacity v1.1 + Coordinator Fixes):**
  - Addressed all 7 coordinator spot-check items in `docs/research_notes/2026-10-16_engram_capacity_recommendation_v1.md` and `experiments/t64_quality/engram_v3_sweep_jobs_v1.json`.
  - Resized `L244` (2x128 INT4, 98,304 rows/head) and `L245` (8x32 INT4, 163,840 rows/head) to exact 67,112,448 table parameters, fitting comfortably into Cartridge SDRAM at 34.60 MB and 37.75 MB respectively.
  - Relabeled 5.260 ms/sector contended SD and the resulting $H=32/37/101$ caps as `ANALYTIC / UNMEASURED`.
  - Relabeled the 12.00 MiB base ROM residency assumption as `ANALYTIC` (vs measured 8,467,468 B `MEASURED-PHYS`).
  - Corrected SD p99 latency to 0.838 ms (from 0.850 ms).
  - Separated quality deltas per run: `L200` alone is +0.0450 / +0.0733 vs L30; `L210b` is +0.0384 / +0.0583.
  - Resized `L247` (2.80B tokens, ~4.29 h) and `L248` (2.50B tokens, ~4.59 h) to $\le 5.0\text{ h}$ resumable segments based on measured WRX80 throughput (163.8k–185.8k tok/s).
  - Explicitly matched `qat_start_frac=0.75` for `L240`–`L246` (matched to `L220`) and `0.85` for `L247`–`L248` (matched to `L231`).

## 2. What Is Open
- **Physical MicroSD Benchmarking:** True physical console measurements of uncontended MicroSD sector read latency/bandwidth and contended SD reads concurrent with streamed-FFN cartridge PI DMA on N64 (`SC64A9NQ69`).
- **Hardware SD Overhead:** Exact ms/token penalty when fetching $H=32, 37, 101$ INT4 table rows ($34\text{ B}$ each) from MicroSD per token.
- **RSP Microcode Audit:** Read-only audit of promoted SOL5 library GEMV/INT4 paths (`rsp_gemv_i4*.S`, `rsp_scaled_i4.S`, `rsp_attention_kv.S`).
- **Owner Assignment:** Per `2026-10-17_flash_sd_measure_and_rsp_audit_handoff_v1.md`, physical SD measurement and RSP audit are handed over to Gemini Flash 3.8 (pane `wD:p3`).

## 3. Untested Architectural Insights & Measurement Designs
- **Why `cart_card_rd_cart` Fails:** In `libcart` on SummerCart64, attempting to read sectors directly to Cartridge SDRAM (`cart_card_rd_cart`) triggers FPGA write-protect status error `0x4000`. All MicroSD streaming must use `cart_card_rd_dram(rdram_buf, lba, count)` into uncached 8-byte aligned RDRAM.
- **Mechanism of SD/PI Contention (`ANALYTIC`):**
  - `sc_card_rd_dram` performs PI Domain 1 MMIO writes/reads to `0x1FFF0000` (SC64 command/status registers) and `0x1FFE0000` (FPGA 8 KiB sector buffer).
  - The underlying `io_read()` / `io_write()` routines spin on `PI_STATUS & 3` (`PI_STATUS_IO_BUSY | PI_STATUS_DMA_BUSY`).
  - Consequently, if a background 64 KiB PI DMA ($\sim 4.46\text{ ms}$ at `PWD=5`) is running, initiating an SD read stalls the CPU immediately on the first MMIO cycle until the PI DMA finishes.
  - *Recommendation for Flash:* Time SD read issuance both (a) during an active 16 KiB / 64 KiB Cartridge PI DMA, and (b) between PI DMA transfers, to isolate CPU wait stall vs PI bus serialization.
- **INT4 Cartridge SDRAM Fetches:** For $H=8$ heads with 34 B INT4 rows ($272\text{ B}$ total), uncoalesced $8 \times 34\text{ B}$ transfers have significant 90-tick PI setup overhead ($\sim 17.5\ \mu\text{s}$ total, `ANALYTIC`), whereas a coalesced $272\text{ B}$ DMA takes only $\sim 19.5\ \mu\text{s}$ total at `PWD=5`.

## 4. Engram v3 Sweep Evaluation Priorities
- **Priority 1 (Control & Quality Anchor):** Run `L240` (8x64 INT8, 33.5M params) and `L241` (8x64 INT4, 16.8M params) first to establish the INT8 vs INT4 quality cliff at identical table geometry.
- **Priority 2 (Param-Matched Cartridge Sizing):** Compare `L244` (2x128 INT4, 34.60 MB) and `L245` (8x32 INT4, 37.75 MB) against `L240`. Both have exactly 67.1M table parameters; testing whether 2 wide heads outperform 8 narrow heads guides N64 hardware scheduling.
- **Priority 3 (Base Scaling):** Run `L247` and `L248` on the 3.5B token base to evaluate whether Engram gains scale or saturate with longer token horizons.
