# SC64 profiler arm under in-flight PI DMA (standalone console probe)

Probe: `benchmarks/n64/sc64_profiler_probe` mode `armload` (5), combined image 9ca3d066, bitstream per b-7bk.14, DOM1 timing 5/4/15/0, one 64 KiB cart->RDRAM DMA per case started with raw PI registers. Capture: `/Volumes/NVM/Tensor64-Private/working/profiler-armload-20261112` (guest_usb.log, sha256.txt). No flash.

| case | action | profiler status before | status read 8x mid-DMA | status after DMA |
|---|---|---|---|---|
| 0 | arm write (undrained 32-bit store to 0xBFFF0100) issued while DMA busy | 0000 | 0000 (PI busy) | **0000, arm lost** |
| 1 | no arm (control) | 0000 | 0000 | 0000 |
| 2 | arm at PI idle, then DMA | **0002 (armed)** | 0002 on all 8 reads | 0002 |

Findings:
1. A profiler arm write issued while a PI DMA is in flight is silently dropped (status stays 0000). This is exactly the in-decoder failure: `t64prof_arm()` returned 0 -> `state=3`. The standalone mode-3 probe works because it arms at a PI-idle point.
2. Arming at a PI-idle point then running the DMA keeps the armed bit through the transfer, and status reads mid-DMA returned the right value (single-word reads, 8 samples).
3. Not tested here: record-count / record-word reads mid-DMA. The decoder's `records=122..546` (state=2) looks like bus data from an in-flight cart-space read, not a record count; treat all profiler reads (status after stop, count, record words) as valid only at PI idle until a probe says otherwise.

Fix rule for item 40: arm only when PI_STATUS busy bits are clear and no ring DMA is queued (spin until idle, then arm; verify bit 1, skip the sample if it fails); keep the armed bit across the unit; stop and read count/records only at a PI-idle point, clamp records to 4, and discard the sample if count>4. A PI-bound decoder has few idle gaps, so place arm/stop at ring-pass boundaries and accept that the armed unit's first PI issue is delayed by the idle wait (measure it with an unarmed-vs-armed token pair).
