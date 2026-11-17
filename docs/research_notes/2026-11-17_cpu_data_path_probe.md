# CPU data path in and out of the VR4300: probe ROM and CPU-role prices (b-5fbif.9, 2026-11-17)

**Status: the ROM is built and verified in Ares (EMU). No console cell is filled.** This build lane may not take the SC64 lock, so every console MB/s cell below reads **PENDING** until the T64 Console lane runs the ROM. The run commands are in the "Console run" section. The CPU-role ranking uses MEASURED-PHYS anchors where a console capture exists and the Ares run where none does. Every rate is labelled. Re-run `price_cpu_roles.py --phys` on the console analysis to replace the EMU rates.

Owner question (transcript `f3ae33ac-…jsonl:36127`): can the CPU help with cache-only operations or bulk DMA instead of byte-level writes? First measure the fastest ways data gets into and out of the VR4300, then reconsider CPU roles.

## Artifacts

- Source: `benchmarks/n64/cpu_data_path_probe/`. It contains `main.c` (rows and driver), `rsp_dma_loop.S` (SP DMA load generator), `Makefile`, `append_payload.py` (2 MiB deterministic cart payload at cart `0x10200000`), `run_ares.py`, `run_physical.py` (console lane only), `analyze_log.py`, `price_cpu_roles.py` and `test_analyze_log.py` (3 tests pass). Commits `2ed156ce`, `1bc958b5`, `84504c0a`.
- ROM: build `1bc958b5`, 4 MiB, sha256 `d3e2d4c709c522b822c75368246e7de935f7dabb147e8af4b8e41b33f5cc4719`. Build outputs are not in git.
- Ares run (EMU): `/Volumes/NVM/Tensor64-Private/results/20261117-cpu-data-path-probe-ares-1bc958b5/` holds the log, `ares_analysis.{json,md}`, ROM, ELF and `cpu_role_prices.{json,md}`. Ares 0.148.0 ran CPU-only with Vulkan ICDs disabled and no GPU. It finished in 10 s wall time with **448/448 samples and all data checks passing** (`T64CPU,DONE,ok=1,fail=0,conflict_bad=0`). The largest rep spread was 1.6%. PI stayed busy through every +PI window, the SP loop advanced through every +SP window, and the PI DMA payload checked correct.

## What the ROM measures

Each row runs 7 reps under each of 4 conditions:
- **solo**
- **+PI**: a 512 KiB cart-to-RDRAM DMA at DOM1 (5,4,15,0), issued before each rep. The ROM checks that the DMA is still busy at the end of the window.
- **+SP**: `rsp_dma_loop` queues 2 KiB RDRAM-to-DMEM DMAs back to back over a 64 KiB ring. It issues the next DMA as soon as DMA_FULL clears, and a counter shows it advancing in the window.
- **+PI+SP**: both at once. This is the untested triple contention.

Timing uses CP0 Count with interrupts masked. Cache maintenance, DMA issue and validation all happen outside the timed window. Read rows check a checksum. Write rows read RDRAM back uncached. The HWBI rows read RDRAM **without** flushing first, so a writeback that did nothing would fail. Debug output uses the (5,5,15,1) control timing and only runs while PI is idle. The ROM also logs the DMA-side rate in each window: SP DMA count × 2 KiB, and the PI_DRAM_ADDR delta (Ares does not advance this register mid-DMA). Cart reads under PI DMA share the PI bus, which is a real conflict, so that block runs last and reports mismatches without failing the run.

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

## Results (decimal MB/s, median of 7)

All 60 console cells (15 data rows × 4 conditions) and the DMA-side rates are **PENDING**. The EMU columns are Ares and are **not** timing evidence. The "anchor" column lists the closest existing console number for a comparable path.

| row | console solo / +PI / +SP / +PI+SP | Ares EMU solo | Ares EMU +PI+SP | existing MEASURED-PHYS anchor |
|---|---|---:|---:|---|
| ld_warm | PENDING | 196.27 | 196.02 | ROM2 warm 4 KiB pass 41.62 MB/s (different C loop, not comparable) |
| ld_cold | PENDING | 30.85 | 30.74 | none for all-bytes streams |
| ld_line | PENDING | 33.61 | 33.48 | **34.6–34.9 MB/s solo; 34.0–34.6 under PI PWD5 (+1.05%)**, ROM2 cold 8–64 KiB |
| sd_alloc | PENDING | 18.49 | 18.45 | none |
| cde_sd | PENDING | 34.77 | 34.63 | none |
| hwbi_8k | PENDING | 34.84 | 34.90 | none (writeback-wrapper tick probes exist, no MB/s row) |
| cde_sd_wb | PENDING | 28.19 | 28.10 | none |
| copy_cde | PENDING | 16.55 | 16.52 | read-modify-write: 12.2 MB/s affine epilogue, 7 MB/s activation convert |
| unc_ld | PENDING | 142.57 | 141.93 | none; ANALYTIC 15–30 ticks per uncached access |
| unc_lw | PENDING | 53.53 | 53.44 | none; same ANALYTIC estimate gives ~6–12 MB/s |
| unc_sd | PENDING | 176.11 | 174.19 | none |
| unc_sw | PENDING | 88.14 | 87.91 | none |
| dmem_lw | PENDING | 13.86 | 13.85 | none |
| dmem_sw | PENDING | 67.89 | 67.89 | none |
| cart_lw | PENDING | 1.35 | 1.35 | none (PI DMA: 19.468 MB/s plus 1.237 µs intercept) |

Anchor sources: ROM2 is `2026-10-19_probe_rom2_physical_results_v1.md` (raw `/Volumes/NVM/Tensor64-Private/working/physical-sc64/probe-rom2-v4-20261019/telemetry.txt`). The 12.2 and 7 MB/s figures come from `2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md` lines 22–23. The PI fit is from `2026-11-10_pi_timing_v2_physical_results.md`. Pairwise contention that has been measured on the console:
- PI is 1.48% slower under CPU uncached read-modify-write.
- PI is 3.69% slower under back-to-back SP DMA.
- The U08 PI+SP multiplier is ×1.0427.
- CPU work is about 1% slower under PI (ROM2).

**CPU+PI+SP together has never been measured; this ROM is the first test.**

### What the Ares run does and does not show

- **Functional proof.** All 16 rows run and all their checks pass under every condition. This includes CDE stores that never read the line, HWBI that actually reaches RDRAM, the RSP loop running beside CPU traffic, and the restart/stop handshake.
- **Ares models almost no contention.** Every +PI+SP cell is within 1.1% of solo. Ares reports SP DMA at ~495 MB/s in the window and never advances PI_DRAM_ADDR mid-DMA, so all DMA-side and contention numbers must come from the console.
- **The uncached RDRAM rates are implausible.** Ares puts unc_ld at 4.2× and unc_lw at 1.6× the cached line-fill rate. On the console, an uncached access gets no burst amortisation (ANALYTIC: 15–30 ticks each, `2026-10-19_rdram_9th_bit_and_tuning_research_v1.md` line 45). Do not use the EMU uncached numbers for anything.
- **Cart reads during a PI DMA return correct data in Ares.** Real hardware may stall, return the bus latch, or corrupt the in-flight DMA. Treat this as a console question.
- Ares orders the cache paths **CDE ≈ HWBI ≈ line fill (~35) > CDE+HWBI write-out (28) > write-allocate SD (18.5) > copy (16.6)**. Its ld_line (33.6) sits 3% below the console anchor (34.7). The CDE result over write-allocate (1.9×) is plausible because write-allocate costs a fill plus a writeback per line, but it still needs the console.

## CPU roles ranked, with a Tick price each

Baseline: Tick, PleIAs/Monad, ctx 64, W4 g32 with RSP unpack, **3486 ms/token**. That is 1636 ms of PI weights (FLOOR, 31.85 MB) plus 1850 ms of attention (SIM-TICK), from `codesign/event_sim/results/tick_quant_format_per_token_v1.json`. Monad geometry gives 64 layers, 4 heads × 64 dimensions, and 2.10 M attention MAC, 16,384 softmax scores and 2 MiB of INT8 KV per token. Tick has no CPU-role knob. Each price is an ANALYTIC adjustment to the Tick baseline built from the labelled path rates. The generator is `price_cpu_roles.py` and its full output, with the basis for each row, is `cpu_role_prices.md` in the results directory. Rows are ranked by the conservative (high) end of each price; negative means faster.

| rank | CPU role | CPU ms/token | Tick price (ms/token) | inputs and labels |
|---:|---|---:|---:|---|
| 1 | Attention Q·K and P·V over INT8 KV on the CPU | 222–549 | **−572 to −246** | KV read 61 ms at 34.7 MB/s × 1.0105 PI contention (MEASURED-PHYS). Compute is 2.10 M MAC at 13 MMAC/s (ANALYTIC) to 4.3 MMAC/s (MEASURED-PHYS scalar C GEMV). Compared with Tick's INT8-KV dots+reduce of 794 ms (SIM-TICK, extrapolated from a slow Falcon implementation) |
| 2 | Activation vectors written into DMEM by CPU SW instead of 512 B SP DMAs | 2.9 | −7.1 | 192 KiB/token. CPU SW at 67.9 MB/s (EMU, **pending**) vs SP DMA at 19.6 MB/s for 512 B (MEASURED-PHYS rev4). Results stay on SP DMA out, because CPU DMEM reads are slow (13.9 MB/s EMU) |
| 3 | Softmax (16,384 scores) on the CPU | 49–52 | −46 to 0 | Compute = Tick softmax 46.3 ms (SIM-TICK). Data path 1–5 ms: scores read via SP DMA plus cached read (1.9 ms) beat CPU LW from DMEM (4.7 ms, EMU). The price is −46 ms only if softmax hides under the PI stream |
| 4 | KV append: quantize the new K,V row to INT8 and store with CDE (32 KiB) | 10 | +10.3 | Conversion at 7 MB/s (MEASURED-PHYS) plus CDE store 0.9 ms (EMU). This work is required anyway |
| 5 | Apply W4 g32 group scales on the CPU (RSP emits per-group sums) | 495 | +0 to +599 | 1.77 M groups. Saves only the 50 ms RSP epilogue, which is already hidden under PI (RSP 519 < PI 1636 ms). Adds 105 ms of SP DMA out. **No gain** |
| 6 | LUT / codebook dequant W4 → Q15 in RDRAM | 6591 | **+4955** | Read W4 918 ms (MEASURED-PHYS rate), CDE write of 113 MB Q15 3257 ms (EMU), LUT at 4 cycles/weight 2416 ms (ANALYTIC). Better than Tick's +10.3 s figure at 12.2 MB/s, still 2.4× slower per token |
| 7 | Entropy-decode a compressed weight stream to cut PI bytes | 1650–7690 | −67 to **+6054** | Assumes 20% fewer cart bytes (UNMEASURED) and 10 cycles/symbol (ANALYTIC). **Data movement alone (1650 ms: read compressed, CDE-write W4) already exceeds the reduced 1309 ms PI time.** The best split, about 20% of the stream on an otherwise idle CPU, saves at most 67 ms |
| — | CPU LW straight from cart space instead of PI DMA | n/a | n/a | 1.35 MB/s (EMU) vs PI DMA at 19.47 MB/s plus a 1.24 µs intercept. Direct reads win only below ~2 bytes. Not a role |

**Answer to the owner's question.**
- **Writes:** yes, the CPU can avoid byte-level read-modify-write.
  - CACHE Create Dirty Exclusive (CDE) writes a whole 16 B line without reading it first. In Ares that is about 1.9× faster than a normal cached store (console pending).
  - CACHE Hit Writeback Invalidate (HWBI) pushes those lines out to RDRAM in bulk on demand.
- **Speed limit:** the CPU has no DMA engine of its own. Its "bulk" path is 16-byte cache-line traffic at about 35 MB/s each way; the line-fill rate is console-measured.
  - That is 1.8× the PI rate but only about half of SP DMA (65.6 MB/s).
  - So any CPU role that touches every weight byte costs at least 0.9 s per token just to bring the W4 bytes in.
  - That rules out entropy decoding and dequant for the weight stream.
- **What the CPU is worth:**
  - The worthwhile roles are ones whose bytes scale with KV and activations, not weights: attention over INT8 KV, softmax and KV append. These take tens to hundreds of ms per token.
  - The CPU sits mostly idle while the PI-bound weight stream runs, so this work can overlap it.
  - The biggest open lever is rank 1. Its price depends on the console CPU MAC rate, plus the triple-contention multiplier this ROM measures.
  - The RSP alternative for attention is not priced here.

## Console run (T64 Console lane; this lane must not take the lock)

```
cd benchmarks/n64/cpu_data_path_probe
make                                  # cpu_data_path_probe.z64, 4 MiB incl. payload
python3 test_analyze_log.py           # 3 tests
OUT=/Volumes/NVM/Tensor64-Private/results/$(date -u +%Y%m%dT%H%M%SZ)-cpu-data-path-probe-phys
python3 run_physical.py --rom cpu_data_path_probe.z64 --output "$OUT"   # sc64_session, 2 uploads
python3 price_cpu_roles.py --phys "$OUT/analysis-0.json" --json "$OUT/cpu_role_prices.json" > "$OUT/cpu_role_prices.md"
```

- `run_physical.py` takes the lock with `sc64_session(wait_timeout=3600, hold_timeout=1200, teardown_reboot=True)` and uploads twice. For each repeat it keeps the raw `guest-N.log` and writes `analysis-N.{json,md}`. It fails unless each repeat gives 448 `T64CPU,S` samples and `T64CPU,DONE,ok=1`.
- `conflict_bad` > 0 in the cart-under-PI block is a finding, not a failure.
- Expected console time is about 30 s per repeat, about 6 s of it waiting on 16 × 7 × 2 = 224 PI DMAs of ~27 ms, plus a 2 s status init and USB log output (ANALYTIC).
- A rebuild at a newer commit changes the ROM hash; record the new hash. The ROM source has not changed since `2ed156ce`.
- Fill the 60 PENDING cells, plus the PI and SP window rates, from `analysis-0.md` and `analysis-1.md`. Replace the EMU labels in the role table with the `--phys` output.

Pre-run predictions (ANALYTIC, frozen here so the console run is held-out):
- ld_line solo: 34.7 MB/s ± 3%.
- ld_cold: 28–35 MB/s.
- cde_sd at least 1.4× sd_alloc.
- hwbi_8k: 30–60 MB/s.
- unc_lw: 5–15 MB/s, far below Ares.
- dmem_lw below 20 MB/s.
- cart_lw: 1–5 MB/s.
- Triple contention slows the CPU by 1–6% on cached streams. SP window rate drops by ≤ 10% relative to idle+SP.

## Limits

- The SP load is RDRAM→DMEM reads at 2 KiB only. The PI load is cart→RDRAM at fast timing only.
- The 320×64 status band scans out during every run (about 2.5 MB/s of VI reads, as in production probes).
- Loops are `volatile` C, not hand-scheduled assembly, so ld_warm is loop-bound and not the D-cache peak.
- Role prices rest on SIM-TICK attention terms and ANALYTIC compute rates (cycles/symbol, cycles/group, LUT cycles, MAC rate). Only the data-path terms are measured or emulated.
- The 20% entropy-coding gain is an assumption. Its sign conclusion holds for any gain, because data movement alone already exceeds the full PI time.

## Follow-up work
- Console lane: run the probe ROM on the SC64 and fill all 60 console cells (15 rows × solo, +PI, +SP, +PI+SP), median of 7.
- Console lane: measure the DMA-side rates (PI and SP DMA throughput alone and under CPU load); Ares models almost no contention.
- Console lane: settle what a cart read during an in-flight PI DMA returns (stall, bus latch or corruption).
- Console lane: confirm the uncached RDRAM rates; the Ares figures look implausible against the ANALYTIC 15-30 tick estimate.
- Recompute the Tick price per CPU role in "CPU roles ranked" from console cells once filled, and re-rank.
- Re-ask whether entropy decoding on the CPU pays for itself once the console copy and cart-read rows exist.
