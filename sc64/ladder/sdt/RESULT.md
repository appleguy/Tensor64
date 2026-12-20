# SD random-read timing on a real 512 MiB file (ML request 12:30 PM, task 2)
ROM-only. `sdt.c`; raw `run-2-raw.txt`. Card: exFAT, 128 KiB clusters (csize 256 sectors). Test file `t64_sdtest_512m.bin` (512 MiB) created by f_lseek-extension (fast, 31.6 ms; unwritten contents; delete with f_unlink if unwanted), left on the card for reuse. 8 random aligned offsets over the file, each variant on the same offsets. All values us.

| variant | 512 B seek / read | 4096 B seek / read |
|---|---|---|
| A f_lseek + f_read, 512-aligned buf | 2431 / 861 | 2063 / 1487 |
| B same, unaligned buf (+1) | 1845 / 873 | 2150 / 1660 |
| C direct disk_read at sector from f_lseek | 1844 / 848 | 2152 / 1487 |
| D cached cluster map (contiguous), no FAT walk | 0 / 856 | 0 / 1514 |

- 8 reads, cached map (D): 512 B = 6.85 ms (planner 6.345 ms), 4 KiB = 12.1 ms. Content of C and D matched FatFs reads (0 mismatches).
- Per-read cost is ~850 us fixed command latency + ~80-90 us per extra 512 B sector (~5.6 MB/s).
- The 28.5 ms for 8x4096 B is FatFs f_lseek walking the exFAT cluster chain (~2 ms per far seek, 8 x 2.1 = 16.5 ms) plus 8 x 1.5 ms reads = 28.4 ms (variant A). Alignment is not the cause (unaligned is ~170 us slower per 4 KiB). stdio fopen/fseek/fread was worse: 45.7 ms, worst call 6.7 ms.
- The earlier 671 us for one 4096 B read came from the 5,388 B font file (one sector range, short read), not representative.
- Recommendation: cache the file's start sector (file is contiguous) and call disk_read directly: removes the 1.8-2.4 ms seek per lookup.

Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat
