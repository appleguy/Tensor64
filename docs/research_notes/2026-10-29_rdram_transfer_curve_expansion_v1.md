# RDRAM transfer-size and SP service curves, 2026-10-28

## Outcome

The first exploratory transfer-curve build was **PHYS diagnostic/failed**. The corrected build completed all 323 cases and passed strict verification as **MEASURED-PHYS**. Both runs used the shared SC64 lock; the failed raw capture is preserved. No RDRAM timing fields were written. The successful run used the 8 MiB Expansion Pak, VI off, and boot PI DOM1 `64/18/7/3`.

## First attempt: preserved failure

- Candidate source commit `0e17bc012d55`; 323-case ROM SHA-256 `6857544f0e52a3f2f5bf571df8248c601ceb97643cc433d578a47b6557bb4b9e`.
- Private capture: `/Volumes/NVM/Tensor64-Private/working/rdram_probe_v1/captures/20261029-transfer-curves-v1/`.
- ROM upload and readback succeeded, but the physical guest emitted `CRASH: CPU Exception: type=2, code=3 (Write to invalid memory address)` and no `T64RDGEO,DONE`; there is no strict report and no accepted benchmark data. The host metadata incorrectly says `physical_run_performed=false` despite `uploaded=true`, ROM readback, and captured guest crash output. Classification follows the raw device record: physical diagnostic/failed.
- Raw USB SHA-256 `852f9a65f012181edb3226b4a43306d94b8edfd43e2e6b7cbb3f4ae50bdf6e24`; ROM readback matched the candidate SHA-256 above.
- Root cause found in the address plan: the old selector-3 store window `[0x7c0000, 0x800000)` included the runtime stack frame at `0x7ffb70`. The guest did not log a case name at crash, so the exact instruction/case is not independently attributed; the address-range overlap is confirmed. The corrected ROM moves all store windows clear of the low heap and high stack guard and checks their bounds before measurements.

## Corrected run provenance and integrity

- Candidate source commit: `9efa781a53bf7f150398df0d206497a241532180`.
- Build ID `9efa781a5-ea6689504048`; ROM SHA-256 `298d8e7f0a17fd43fe842c9f104e80e184682aa2eef36b265cc019e3dabaeb41`; 557,056 bytes; 323 cases, seven repetitions each.
- Console: SC64 `SC64A9NQ69`, identified as SCv2, with 8 MiB Expansion Pak.
- Physical start/end: 2026-10-29 02:53:42–02:53:55 UTC; terminal run about 12.4 seconds. The shared lock was used. ROM readback matched exactly.
- Strict verifier: `passed=true`, `T64RDGEO,DONE,status=passed,cases=323,crc32=ff5d0e4d`. PI summary: 63 checks, zero failures; boot DOM1 restored to `64/18/7/3`.
- Raw USB SHA-256 `edc5e69154ba0f204e829cfd4fcfe5e9632cdb2ab674cf97d44c4721a3b6e5ab`; guest payload SHA-256 `ee71d55048ac783ecdb3e6ee2eb37134c9202f5873d96ccc54b0a9af20a187de`; strict JSON SHA-256 `e8c02490ec93516580a97296a1c6af5247b230a3d86599dd594754f0599e9a43`; run metadata SHA-256 `c62052741916d4ea431123810ffc1e2ba2d94521c89f711b88d09e14fd6adf75`.
- Private artifacts: `/Volumes/NVM/Tensor64-Private/working/rdram_probe_v1/build_20261029_transfer_curves_v2_safe/` and `/Volumes/NVM/Tensor64-Private/working/rdram_probe_v1/captures/20261029-transfer-curves-v2-safe/`.
- The runner metadata again labels teardown “AUX reboot.” After the session, `scripts/sc64_console_reset.py` acquired the lock, verified SCv2 responsiveness, and successfully uploaded the pinned idle ROM (`parked console on 019da4e5`). The stock/park state is verified after this run.

## CPU sequential transfer-size curves

Each value below is the median raw Count ticks across the four selector-specific case medians; throughput ranges show each selector's median converted at the nominal 46.875 MHz Count rate. Conversions are not independently calibrated. The seven-repetition p10–p90 is available in the strict JSON; seven samples do not support a robust tail claim. The same-iteration-count loop control wraps inside a 4 KiB cached buffer. Its overhead subtraction is an estimate of loop/instruction/cache-hit cost, not a perfectly matched memory kernel.

| Path | Span | Median raw ticks | Nominal MB/s range across selectors |
|---|---:|---:|---:|
| 32-bit uncached load | 1 KiB | 4,926 | 9.738–9.782 |
| 32-bit uncached load | 4 KiB | 19,340 | 9.919–9.934 |
| 32-bit uncached load | 16 KiB | 77,029 | 9.969–9.970 |
| 32-bit uncached load | 64 KiB | 307,743 | 9.982–9.983 |
| 32-bit uncached load | 256 KiB | 1,230,644 | 9.985–9.985 |
| 64-bit uncached load | 1 KiB | 2,616 | 18.321–18.363 |
| 64-bit uncached load | 4 KiB | 10,114 | 18.972–19.008 |
| 64-bit uncached load | 16 KiB | 40,128 | 19.122–19.142 |
| 64-bit uncached load | 64 KiB | 160,248 | 19.169–19.173 |
| 64-bit uncached load | 256 KiB | 640,654 | 19.180–19.181 |
| 32-bit uncached store | 1 KiB | 2,438 | 19.656–19.810 |
| 32-bit uncached store | 4 KiB | 8,866 | 21.651–21.700 |
| 32-bit uncached store | 16 KiB | 34,570 | 22.210–22.226 |
| 32-bit uncached store | 64 KiB | 137,386 | 22.357–22.361 |
| 32-bit uncached store | 256 KiB | 548,742 | 22.392–22.394 |

Throughput rose between 1 and 16 KiB and approached a stable per-byte rate at larger spans in all selectors. At 256 KiB, selector-to-selector spread was below 0.01% for each path in these medians. This is evidence that the small-window penalty is mostly fixed loop/transaction overhead under this kernel, not a selector-specific sustained-throughput difference. That mechanism remains an interpretation; the overhead arm is approximate.

The store kernel reads back its final address as an in-run guard, but this build does not CRC-check every word in the written span. Treat the store-throughput curve as exploratory timing evidence, not full-span store-integrity proof. The safe-window and stack-guard checks passed, and the run completed without a crash.

## Sustained SP-DMA curves

Each row gives the median total Count ticks across four selectors and nominal throughput range across their seven-repetition medians. The transfer size is per DMA block; repetitions increase total bytes.

| Block | Repetitions | Total bytes | Median raw ticks | Nominal MB/s range |
|---:|---:|---:|---:|---:|
| 1 KiB | 16 | 16 KiB | 2,526 | 302.72–304.52 |
| 1 KiB | 64 | 64 KiB | 10,056 | 304.58–305.89 |
| 1 KiB | 256 | 256 KiB | 40,147 | 306.00–306.08 |
| 4 KiB | 16 | 64 KiB | 8,210 | 374.18–375.92 |
| 4 KiB | 64 | 256 KiB | 32,722 | 375.50–375.61 |
| 4 KiB | 256 | 1 MiB | 130,782 | 375.83–375.84 |

Longer streams increase measured throughput by about 0.7% for 1 KiB blocks and 0.4% for 4 KiB blocks from 16 to 256 repetitions, consistent with amortized startup/loop cost. Selector spread is small at long durations. These are directional RDRAM→SP-DMEM results; they do not measure DMEM→RDRAM or RSP compute overlap.

## Limits and next experiments

This is one console, boot timing, VI-off state, benchmark build, and seven repetitions. There is no temperature sweep or independent Count calibration. Loads and stores were sequential and aligned to the selected base; they do not answer alignment/row-boundary effects. Store integrity was not checked over the entire span. PI sizes remain 256 KiB; SP transfer sizes remain 1/4 KiB blocks. The earlier 152-case row geometry and PI/SP comparison remain separate evidence.

Next, add matched transfer-start offsets around cache-line, `0x800`, 2 KiB row, 1 MiB bank, and 2 MiB selector boundaries. Then extend PI DMA lengths and placement while preserving per-transfer CRC and boot-timing restoration, and compare both SP directions under CPU-cache-resident and RSP-compute overlap. Keep VI-on as a paired control when it tests scanout interference. Continue the timing frontier only with one-field changes, paired controls, full integrity evidence, and bounded stock restoration. No training or data scan occurred; the leakage/disjointness hold remains in force, and diffusion remains parked.
