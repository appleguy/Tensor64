# Probe ROM 2 v4 physical results vs frozen predictions

**Evidence class:** MEASURED-PHYS for the capture and derived timings below. **Lane:** C — Co-design & Validation. **Simulator changes:** none in this task.

## Capture identity and method

The strict verifier accepted all **74 cases / 370 records**, including **185 validated PI-overlap records**. Every record has `valid=1`; the physical session receipt records a successful run and AUX reboot on exit. The captured ROM SHA-256 is `464c18572f07a09ab198f9a3523db992d6fe18247e64524b1b6a1204cdbbc0be`; telemetry SHA-256 is `24ec66fb654e47e006fa4fffd235b6674fef80595c6181cc5370229a3d3696a5`. The cart identified as SC64v2, serial `SC64A9NQ69`. The receipt does not identify the N64 board/region or provide an external calibration of CP0 Count; rate conversions below use the frozen nominal **46.875 MHz Count** and are not externally calibrated seconds.

Raw captured data remain in the ignored private capture path `benchmarks/n64/results/physical-sc64/probe-rom2-v4-20261019/` (`telemetry.txt`, `capture/telemetry.sav`, `run_receipt.json`, `strict.json`). The analysis script is [`codesign/tools/analyze_probe_rom2_v1.py`](../../codesign/tools/analyze_probe_rom2_v1.py); its full per-case JSON, including median/p10/p90 ticks, derived rates, frozen-interval checks, pair deltas, PI intervals and all fit residuals, is stored in the ignored private path `codesign/results/probe-rom2-analysis-20261019.json`.

The script uses unsigned-32-bit `work_end - work_start` deltas, so CP0 Count wrap is handled. p10/p90 use inclusive linear interpolation on each five-sample case. Rates use decimal MB/s or MMAC/s as named in the manifest: bytes for SP DMA; `working_set_bytes × read_passes` for cache reads; `rows × columns` MACs for GEMV. A case is inside the frozen interval when its median work ticks fall within its manifest `predicted_count_ticks_interval`. Every PI-overlap rate uses the requested `pi_end - issue` boundary and the manifest's 1,048,576-byte PI transfer.

The manifest says its predictions were frozen before the ROM build/run. These are therefore held-out tests of the prior predictions, not fit inputs. The analyzer refuses incomplete cases, duplicate samples, invalid CRC records, missing validated overlap, or result/PI CRCs that differ from the frozen manifest.

## Frozen-interval score

| Family | Cases inside interval | Main observation |
|---|---:|---|
| SP DMA | **0/32** | Every median was faster than the lower-time boundary implied by the frozen rate interval. |
| CPU GEMV | **0/32** | All measured scalar C cases were slower than the frozen interval. |
| CPU cache reads | **10/10** | The ranges were broad; the warm 4 KiB case landed near the slow edge. |

The table reports interval membership by **case median**, not by whether any one of five samples touched the interval.

## SP DMA: effective `rsp_load_data` call cost

The timed window is `work_start` immediately before `rsp_load_data()` through `work_end` immediately after it returns (`benchmarks/n64/probe_rom2/main.c:407–412`). The manifest's predicted intervals are in Count ticks and the predicted median rates are from the approved probe plan [`docs/research_notes/2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md`, §5](2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md).

| Bytes | Solo median ticks across mod16 0/8 | PI PWD=5 median ticks across mod16 0/8 | Solo / PI effective MB/s | Frozen median prediction | Frozen interval result |
|---:|---:|---:|---:|---:|---|
| 32 | 131.5 | 138 | 11.4 / 10.9 | 1.3 MB/s | out, both cases |
| 64 | 138 | 138 | 21.7 / 21.7 | 2.5 MB/s | out, both cases |
| 128 | 138 | 138 | 43.5 / 43.5 | 5.2 MB/s | out, both cases |
| 256 | 153 | 164.5 | 78.4 / 73.3 | 10.4 MB/s | out, both cases |
| 512 | 182 | 182 | 131.9 / 131.9 | 19.6 MB/s | out, both cases |
| 1,024 | 249 | 241 | 193.1 / 199.2 | 37 MB/s | out, both cases |
| 2,048 | 353.5 | 357.5 | 271.6 / 268.5 | 65 MB/s | out, both cases |
| 4,096 | 589.5 | 587 | 325.7 / 327.1 | 72 MB/s | out, both cases |

The entries aggregate the two alignment-specific case medians; the JSON preserves each alignment's exact median/p10/p90. At 4 KiB the per-case solo medians were **583 and 596 ticks**, or about **329 and 322 MB/s**, versus a frozen median-time equivalent of about **2,667 ticks** at 72 MB/s. The 32-byte calls complete in roughly **125–138 ticks**, yielding about **10.9–12.0 MB/s**. This shape points to a fixed software/API cost for short transfers and a much smaller marginal cost per byte than the frozen rate prior.

An ordinary least-squares fit to the 16 alignment-specific case medians per condition gives:

| Condition | Fitted API-call ticks | R² | RMSE | Largest absolute residual |
|---|---|---:|---:|---:|
| Solo | `126.83 + 0.11273 × bytes` | 0.9983 | 6.09 ticks | 16.74 ticks (1,024 B, mod16 0) |
| PI PWD=5 | `129.63 + 0.11139 × bytes` | 0.9985 | 5.77 ticks | 17.85 ticks (256 B, mod16 8) |

Residuals are observed median minus fitted median. The solo residuals at 32 B were +7.6/−5.4 ticks (mod16 0/8), at 1,024 B +16.7/−3.3, and at 4,096 B −5.6/+7.4. Under PI they were +4.8/+4.8 at 32 B, −5.1/+17.9 at 256 B, and −0.9/+3.1 at 4,096 B. All 32 SP case medians miss the frozen tick interval; the table above and the JSON preserve both conditions and all residual rows.

### What this says about the SP-DMA cost term

This is an effective blocking-API interval, **not** the interval during which the SP DMA engine is known to be busy. The pinned libdragon preview implementation of `rsp_load_data` checks 8-byte alignment, disables interrupts, waits for prior SP DMA, writes the DRAM/DMEM/length registers, waits for completion, then reenables interrupts (`preview@39d0d6096130836a65710da6730290701d060272`, `src/rsp.c::rsp_load_data`, lines 92–109). The ROM brackets that full call. Short transfers can finish before most of the software wait path is spent polling.

The existing U09 `SP_DMA_ACTIVATION_TO_DMEM` model in `eval_outputs/u09-calibration-package.json#/models/SP_DMA_ACTIVATION_TO_DMEM` is a `sp_dma_transfer` piecewise surface over 32–2,048 B. For mod16 0 it predicts 1,252.5 ticks at 32 B and 1,462 ticks at 2,048 B; for mod16 8 it predicts 1,172.5 and 1,401.5 ticks. Those points come from the earlier RSPQ path: `benchmarks/n64/bench.c` brackets `rspq_block_run()` and `rspq_wait()` and records lower/upper timing bounds (`bench.c:2461–2471`, `2071–2102`). That boundary includes RSPQ task submission/drain, while this ROM calls blocking `rsp_load_data` directly. The earlier sweep was also capped at 2,048 B; U09 explicitly forbids extrapolating its transfer surface beyond its measured range.

If a future candidate uses this direct blocking API, the evidence supports a separate provisional call-cost surface near `127 ticks + 0.113 ticks/byte` for the tested inputs and 32–4,096 B domain. It would reduce the directly observed 32–2,048 B cost by roughly **75–89%** relative to the closest U09 activation-to-DMEM points, and add measured points through 4 KiB. Do not apply that reduction to the existing RSPQ event until the two work boundaries are compared on the same ROM. The frozen ROM2 prior itself missed all 32 SP cases, and its 4 KiB prediction was about **4.5× slower** than the measured API-call interval.

## CPU cache reads

Cache rate counts the full working-set bytes for each timed pass. The warm 4 KiB case repeats the 4 KiB set 64 times; cold streaming cases touch one word per 16-byte line. Rates are effective kernel rates, not RDRAM pin bandwidth.

| Workload | Solo median ticks [p10, p90] | Solo MB/s | PI PWD=5 median ticks / MB/s | Frozen interval result |
|---|---:|---:|---:|---|
| 4 KiB warm, 64 passes | 295,230 [295,217, 295,237] | 41.62 | 295,297 / 41.61 | inside; near slow edge |
| 8 KiB cold | 11,103 [11,085, 11,244] | 34.59 | 11,289 / 34.02 | inside |
| 16 KiB cold | 22,080 [22,060, 22,138] | 34.78 | 22,311 / 34.42 | inside |
| 32 KiB cold | 44,037 [44,023, 44,144] | 34.88 | 44,505 / 34.51 | inside |
| 64 KiB cold | 87,946 [87,918, 88,011] | 34.93 | 88,797 / 34.60 | inside |

All 10 measured cache medians are within their wide intervals. The warm 4 KiB throughput is less than half the 90 MB/s frozen median but just inside its 40–180 MB/s range. Cold 8–64 KiB reads are stable around 34.6–34.9 MB/s, above the 20 MB/s frozen median and inside the 8–55 MB/s range.

## CPU GEMV and the C implementation check

`gemv_fast` is a scalar C row/column loop with 32-bit accumulation; the timed window excludes the separate int64 oracle. The compiled ROM disassembly (`t64_probe_rom2.elf`, `mips64-elf-objdump -d --disassemble=gemv_fast`) shows scalar `mult`/`mflo`, loads, loop/accumulator work, and an additional nibble extraction/sign branch for INT4. This is a slow, unvectorized C implementation. Its timing is **not** a physical CPU ceiling or an optimized VR4300 GEMV rate.

| Weight × activation | Rows × 512 | Solo median ticks [p10, p90] | Solo MMAC/s | Frozen interval result |
|---|---:|---:|---:|---|
| INT8 × INT8 | 64 × 512 | 352,374 [352,248, 352,429] | 4.36 | out |
| INT8 × INT8 | 128 × 512 | 704,734 [704,509, 704,791] | 4.36 | out |
| INT8 × INT16 | 64 × 512 | 356,934 [356,857, 356,958] | 4.30 | out |
| INT8 × INT16 | 128 × 512 | 713,774 [713,690, 713,874] | 4.30 | out |
| INT4 × INT8 | 64 × 512 | 423,919 [423,765, 423,958] | 3.62 | out |
| INT4 × INT8 | 128 × 512 | 847,711 [847,621, 847,711] | 3.62 | out |
| INT4 × INT16 | 64 × 512 | 425,039 [424,919, 425,048] | 3.61 | out |
| INT4 × INT16 | 128 × 512 | 849,906 [849,839, 849,998] | 3.61 | out |

The 64×512 INT8×INT8 case takes **10.75 CP0 Count ticks/MAC**, or about **21.5 PClock cycles/MAC** using the documented Count-to-PClock ratio. INT4 takes about 12.9 Count ticks/MAC for these loops. The full five-sample distributions and all 32 predicted-interval failures are in the JSON. Warm-replay versus cold-weight medians differ by less than **0.35%** across the matched cases; even the warm replay cannot retain these 16–64 KiB matrices in the 8 KiB D-cache.

PI concurrency raises CPU GEMV median durations by **0.43%** across the 16 paired workloads (p10–p90 of pair-level deltas: **+0.40% to +0.59%**, full range +0.24% to +0.61%). No pair shares the PI destination; the PI progress flag was validated both before and after the work.

### What this says about CPU GEMV and contention terms

The candidate analytical screen uses an 11 MMAC/s CPU midpoint for router GEMV and top-k comparisons (`codesign/tools/capacity_candidates_v1.py:881–883`, 1298). Its frozen GEMV rates are 13 [8, 20] MMAC/s for INT8 and 9 [5, 15] for INT4 (`.../2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md`, §3). This specific scalar C kernel achieves about **4.3 MMAC/s INT8** and **3.6 MMAC/s INT4**. If a candidate reuses this exact implementation, an 11 MMAC/s assumption would make its GEMV time about **2.5× too short for INT8** and **3.1× too short for INT4**. Model it as a measured implementation-specific CPU kernel, not a generic VR4300 rate. This capture does not measure top-k; its comparator term should not be changed from these GEMV results. The RSP kernel rates in `codesign/tools/recalibrated_simulator_v2.py:48–52` are separate evidence and should not be changed.

The current U09 scheduler package (`eval_outputs/u09-calibration-package.json#/contention_evidence/scheduler_pair_models/pairs/cpu|pi_dma`) still labels `cpu|pi_dma` **unmeasured** and falls back to conservative serialization. Current scheduler code applies measured slowdown multipliers only to overlapping nodes (`codesign/tensor64_codesign/scheduler.py:300–317, 509–535`). This physical ROM2 workload supports a near-unity, concurrent profile for the tested CPU/GEMV and PI pairing: CPU GEMV ×1.0043 at the median, with measured cache-read multipliers around ×1.0105. The separately accepted U08b estimate in `eval_outputs/u08b-cpu-pi-contention-policy.json` is CPU ×1.00004 / PI ×1.00244; it should be included when the U09 package is next refreshed, with ROM2 retained as additional workload-specific evidence rather than averaged into a single universal multiplier.

## PI timing during the overlap windows

For the 185 validated overlap rows, the requested `pi_end - issue` duration has median **9,240,048 ticks** (p10–p90: **9,239,901–9,242,585**) for a 1 MiB PI transfer. Using nominal CP0 Count, the derived effective issue-to-observed-completion rate is **5.32 decimal MB/s**. This is not a direct PI bus-active duration: `issue` is sampled just before writing `PI_WR_LEN_REG` to trigger the transfer, and `pi_end` is sampled after polling idle and acknowledging status (`benchmarks/n64/probe_rom2/main.c::pi_raw_start`, `pi_raw_wait`, `run_case`).

This effective rate is far below the accepted PWD=5 physical result of **14.763 MB/s** from the 2026-10-14 trained-G3 run (4,227,072 B in 13,421,690 Count ticks; same SC64 serial). The difference is too large to explain by the few register writes/status checks alone. Preserve it as an unresolved ROM2 PI-window/profile/path discrepancy; do not replace the existing PI bandwidth term with 5.32 MB/s from this one interval. A matched isolated 1 MiB PI case would be needed to decide whether the transfer shape/source or the capture boundary explains the difference.

## Model decision and held-out status

| Existing term | Evidence delta | Suggested parameter handling |
|---|---|---|
| U09 `SP_DMA_ACTIVATION_TO_DMEM` / `SP_DMA_WEIGHT_TO_DMEM` | Direct `rsp_load_data` medians are 75–89% below the closest 32–2,048 B U09 points; direct-call fit is 126.8–129.6 ticks plus 0.111–0.113 ticks/B. | Keep the RSPQ `sp_dma_transfer` surface intact. Add a separate direct blocking-API boundary if a candidate runtime uses `rsp_load_data`; add measured points through 4 KiB. Do not use this window as bare DMA occupancy or extrapolate the old surface to 4 KiB. |
| CPU GEMV | This C loop is 4.3 MMAC/s INT8 / 3.6 INT4, below the 11 MMAC/s scenario midpoint. | For this implementation only, lower the GEMV rate to the measured format-specific rates (about 61% and 67% below 11), making its GEMV time 2.5× and 3.1× longer. Keep top-k and optimized CPU-kernel assumptions separate. |
| `cpu|pi_dma` contention | CPU GEMV +0.43% median; cold/warm cache stream +1.05% median. | Refresh the stale unmeasured/serialize package from accepted U08b evidence; attach ROM2 as per-kernel evidence supporting concurrent slowdown near unity. |
| `pi_dma|sp_dma` contention | ROM2 SP API calls show 0% median pair delta, with a −6.95% to +15.03% range across small per-case pairs. | Do not replace U08's separate ×1.0427 SP estimate from this API-bound probe; no stable directional slowdown appears in ROM2. |
| PWD=5 PI rate | ROM2 effective 1 MiB issue-to-polled-completion rate is 5.32 MB/s, unlike the 14.763 MB/s accepted large-transfer result. | Preserve both observations and resolve the boundary/profile/path discrepancy before changing the PI service coefficient. |

These are held-out results: no observation was added to U09 and no simulator code or calibration artifact was changed. The frozen priors were engineering ranges rather than posterior confidence intervals. This one SC64 setup, one PI timing profile, one direct API, and no external Count calibration cannot establish population-wide transfer rates. The ROM tested CPU+PI and SP-DMA+PI separately; it did not test CPU+SP-DMA+PI together or isolate RDRAM pin bandwidth.

## Source and simulator locators

| Locator | Evidence and limit |
|---|---|
| `benchmarks/n64/results/physical-sc64/probe-rom2-v4-20261019/run_receipt.json`, `strict.json`, and `telemetry.txt`; ROM SHA-256 above, telemetry SHA-256 above | MEASURED-PHYS. Verifier accepted 370 records / 185 PI overlaps. Receipt identifies SC64v2 `SC64A9NQ69`; console board/region and external Count calibration remain absent. |
| `benchmarks/n64/probe_rom2/main.c:407–412, 523–576` | Source-derived timing boundaries for direct `rsp_load_data`, PI issue/trigger/poll, and overlap validation; the raw rows themselves are physical observations. |
| libdragon preview `39d0d6096130836a65710da6730290701d060272`, `src/rsp.c::rsp_load_data:92–109`; corpus source record `libdragon` | Pinned source-derived API alignment and blocking-wait behavior. The archived source has mixed/non-text assets in ignored private storage; it is not copied here. |
| SGI/Nintendo *RSP Programmer's Guide*, cover Version 1.1 / internal page footer Revision 1.0, printed pp. 96–97; corpus record `sgi-n64-rsp-programmers-guide-v1.1-1996` | Primary documentation for SP-DMA alignment/API guidance and setup discussion. Rights are unclear/private; documentation does not establish physical throughput. |
| MIPS *R4300 Specification*, preliminary Rev. 2.2, printed p. 39; `n64-reference/manuals/mips/R4300_SPECIFICATION_SOURCE_NOTES.md` | Primary-source note for Count incrementing at half PClock. This ratio converts ticks to cycles; it does not predict this compiled loop's throughput. |
| `eval_outputs/u09-calibration-package.json`; `codesign/tensor64_codesign/calibration.py:39–70, 321–453`; `codesign/tensor64_codesign/scheduler.py:292–317, 509–535` | Current simulator event/work-boundary contract, monotone empirical transfer surface, and pairwise slowdown application. Package revision `t64:calibration_revision:v1:113660772c09725d52632dee`; its `cpu|pi_dma` pair is unmeasured. |
| `codesign/tools/capacity_candidates_v1.py:881–883, 1151, 1298, 1371`; `codesign/tools/recalibrated_simulator_v2.py:48–52` | Existing CPU scenario assumptions and separate measured RSP pipeline rates. The CPU scenario terms are not universal hardware calibration. |
| `docs/research_notes/2026-10-14_trained_G3_PI_PWD5_physical_v1.md` | Prior MEASURED-PHYS PWD=5 comparison and its 14.763 MB/s transfer calculation; retained as separate evidence, not averaged with this ROM2 window. |

No private source bytes or physical capture payloads were added to Git.
