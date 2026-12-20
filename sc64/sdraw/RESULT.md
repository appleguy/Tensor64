# SC64 raw-partition read test (2026-12-20 ~3:35 PM PST)
Card re-inserted after repartition. `sdtest.c` modified: reads use raw base LBA 238,284,288 (no FatFs lookup), random over 5 GiB (RAW_SPAN=5<<21 sectors). Run: `~/T64-build/i16-sc64-sdraw/run-1` (log: run-1-guest_usb.log). Idle ROM restored after (run-5).

| test | mean | p50 | p99 | err |
|---|---|---|---|---|
| raw 512 B | 740.6 us | 793.5 | 817.1 | 0 |
| raw 4 KiB (8 sectors) | 911.6 | 953.9 | 1114 | 0 |
| cmd18 16 sectors | 1095 | 1129 | 1289 | 0 |
| 16 x single | 8125 | 8575 | 8962 | 0 |
| serial 8 random reads (n-gram pattern) | 5919 us / 8 (read mean 739.7, p50 793.5) | | 6456 | 0 |
| PI only | 51.1 MB/s | | | |
| PI + continuous SD | 36.7 MB/s | | | 0 |
| overlap batches (192) | PI 50.85 MB/s, read 810 us | | | 0 |

Findings: raw region over 5 GiB works with zero errors; latency is the same as the FAT-file path (p50 793 us vs 794 us before), so FatFs adds nothing measurable and the card region/offset does not matter. Mean (740) < p50 (793) means a minority of reads complete faster (mean/p50 gap suggests a fast mode, ~10-15% of reads ~ 400-500 us?) - not investigated; distribution not saved. SD traffic during streaming drops PI by 28% (36.7 vs 51.1 MB/s) when SD runs continuously; the overlap run (batched between PI segments) costs 0.5% PI throughput.
Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat
