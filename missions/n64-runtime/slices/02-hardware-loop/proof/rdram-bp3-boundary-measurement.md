# B-P2/B-P3 physical RDRAM geometry evidence

Date: 2026-10-29 (UTC)

## Purpose

Follow the no-gain Pak timing result with workload evidence on the physical console. The first B-P2 geometry matrix showed that paired uncached-read latency depends strongly on the address-separation bit pattern. The B-P3 follow-up densely sampled the transition near 1 KiB and 2 KiB. Both probes were read-only with respect to RDRAM timing registers. The ROMs use scratch memory only where their PI/SP check paths require it.

## B-P2 full geometry matrix

- Build ID: `dec8fb978-80f2e30328cc`
- ROM SHA-256: `d4466ae11709c3b17731a210e41e988171606614c91ccaac145f29dd9b99fd49`
- Cases: 152 × 7 repetitions
- Strict guest replay: pass; PI checked 63 / failed 0; reference CRC `70e2afc5`; DOM1 restored to `64/18/7/3`.
- Raw USB capture: `/Volumes/NVM/Tensor64-Private/working/rdram_probe_v1/captures/20261029-owner-expansion-geometry-v2/usb_raw.bin`, SHA-256 `8914cc2ea94bde7c7317f7e71843a27118bb802f8410d778b2833956af4e95b4`.
- The runner crashed after `DONE` while JSON-serializing a bytes value, so the source `run_meta.json` is retained with its failed status. The exact raw payload was independently replayed successfully; its session UUID binding and exact ROM readback passed. `physical_reconciliation.json` records that offline reconciliation. Session teardown output reported the pinned stock park ROM; a later check found the shared lock available, no reservations and no runner/deployer process.

The B-P2 matrix showed a step between 1 KiB and 2 KiB pair separation. For placements d0–d3, 8-byte pairs measured about 17.30 ticks/access, while 2 KiB–512 KiB pairs measured about 21.09. A 1 MiB XOR pair returned to about 17.31. PI 256 KiB paths were approximately 14.75–14.79 MB/s. These values are measured console counts; they are not model token throughput.

## B-P3 dense transition sweep

The 232-case probe adds 20 read-only pair offsets on each of four selectors, for 80 total, interleaved with the original matrix. It samples around the 1,024-byte and 2,048-byte boundaries while retaining both exact boundary controls.

- Commit: `ede5f5ce`
- Build ID: `ede5f5ce2-d02b9b26bdd7`
- ROM SHA-256: `7f3556317d4c1a667f416370ab1227b66c74492dfde4f76c750a025ce9c457db`
- Cases: 232 × 7 repetitions
- Capture: `/Volumes/NVM/Tensor64-Private/working/rdram_probe_v1/captures/20261029-owner-expansion-edge-v1`
- Raw USB SHA-256: `15d0f1a4d9a5b9b1bdbb4a0cedadb1b7d4302794264a0c26298d9ba433710705`; payload SHA-256 `5459f17eb007be30059463f53634dc740c53628bdfdeb3b22cc722d1bb108011`.
- Runner status: `captured`; strict verification passed; PI checked 63 / failed 0; PI reference CRC `61608498`; DOM1 restored to `64/18/7/3`; ROM upload readback matched exactly; stock park teardown completed. Post-run lock check: available, no reservations and no runner/deployer process.

| Pair offset | Median ticks/access across d0–d3 |
| ---: | ---: |
| 768 B | 17.309 |
| 1,008 B | 17.311 |
| 1,024 B | 17.308 |
| 1,040 B | 17.311 |
| 1,984 B | 17.311 |
| 2,016 B | 17.310 |
| 2,040 B | 17.305 |
| 2,044 B | 17.311 |
| **2,048 B** | **21.094** |
| 2,052 B | 21.093 |
| 2,064 B | 21.093 |
| 2,112 B | 21.096 |
| 3,072 B | 21.093 |

At each tested offset, selector-to-selector spread is at most about 0.02 ticks/access, while the jump at 2,048 bytes is about 3.8 ticks/access. The geometry capture's row-register records show a corresponding address-bit transition around the 2 KiB position. This makes row/address mapping a strong hypothesis for the discontinuity, but the probe does not isolate the physical cause or prove a faster application schedule.

## Next discriminator

Use fixed base addresses and separate single-address stride from two-address paired reads; include matched 2 KiB controls with 2,044/2,048/2,052 offsets, then vary one higher address bit while keeping the lower row offset fixed. Interleave cases and retain raw CP0 counts. This should distinguish an address decode/row transition from a benchmark-loop or selector effect before any RAS timing-register write experiment. Continue using the shared SC64 lock and stock-park teardown. Stop only an arm that reports data-integrity, PI CRC, recovery, identity or restoration failure.

## Implementation and checks

- Physical runner commits: `53762440` (strict geometry receipt/raw-capture path) and `bba5b94d` (post-capture bool serialization fix).
- B-P3 commit: `ede5f5ce`.
- Checks: `python3 benchmarks/n64/rdram_stock_timing_probe/test_physical_runner_preflight.py` (18 passed); `python3 benchmarks/n64/rdram_geometry_probe/test_verify_capture.py` (9 passed); Python compilation and generated case count (232) passed.
- Public mechanism references: [Nintendo 64 Programming Manual](https://n64squid.com/Nintendo%20Ultra64%20Programming%20Manual%2BAddendums.pdf) for shared CPU/RSP DMA and cache rules; [Bannister community discussion](https://forums.bannister.org/ubbthreads.php?Number=88962&ubb=showflat) for the device-dependent RI Config initialization warning. These are mechanism/safety context, not evidence for a Tensor64 performance gain.
