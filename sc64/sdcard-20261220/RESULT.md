# SD card repartition + reader benchmark (Dec 20 2026, ~3:30 PM PST)

Card: 128.2 GB (250,347,520 x 512 B), believed Samsung PRO Endurance 128 GB (owner; unverified: USB reader exposes no CID). Studio USB reader "SD/MMC CRW".

## Repartition (owner-approved: shrink main, raw ~5 GiB+)
- Before (fdisk-before-20261220.txt): MBR, one exFAT partition start 2048, 250,345,472 sectors, 3.0 GB used.
- Backup: rsync of /Volumes/SC64 to `sdcard-20261220/backup-fat/` (2.8 GB; diff clean except macOS ._ files).
- After (fdisk-after-20261220.txt): partition 1 exFAT "SC64" start 2048, 238,281,256 sectors (122.0 GB); restored from backup, diff clean.
- **Raw region (no partition entry, unallocated): start LBA 238,284,288 (byte offset 122,001,555,456, 1 MiB aligned), length 12,063,232 sectors = 5.75 GiB, to end of card.** Contents not yet written (holds whatever was on the card before: not zeroed). SC64 raw read: `'I'` sector = 238284288 + row_sector, `'s'` count=1; no FatFs.
- t64_sdtest_512m.bin is now at a new LBA; sdtest/skel ROMs relocate it via FatFs at init (unchanged).

## Reader benchmark (macOS, USB reader, raw /dev/rdisk7, QD1, pread, 3000 samples; NOT SC64 timing)
| test | mean us | p50 | p99 | max |
|---|---|---|---|---|
| rand 512 B, first 1 GiB | 332.1 | 330.3 | 378.6 | 803.9 |
| rand 512 B, first 5 GiB | 324.4 | 322.8 | 363.9 | 639.1 |
| rand 512 B, whole card | 341.6 | 340.8 | 423.4 | 1080 |
| rand 4 KiB, first 5 GiB | 385.8 | 382.7 | 508.7 | 1634 |
| rand 64 KiB, first 5 GiB | 1097.5 | 1082.9 | 1680 | 2050 |
| sequential 1 MiB reads | 94.3 MB/s | | | |
| rand 512 B, new raw region | 308.1 | 317.0 | 376.6 | 1560 |
| rand 4 KiB, new raw region | 341.5 | 357.2 | 612.1 | 2166 |

Reading: the card + USB reader returns a random 512 B in ~0.31-0.34 ms (reader/USB overhead included, so card time <= that), with no span penalty (1 GiB vs whole card +10 us). Through SC64 the same kind of read is 796 us mean. So >=0.45 ms of the console's per-read time is the SC64 path (MCU command/CMD18+CMD12, 50 MHz default mode, 4-bit), not the card; a faster card cannot remove that. UHS-I reader, so card mode differs from the console's default/high-speed mode; confirm by an SC64 run on the new raw region after the card is back in the console.
Research lane (card comparison): ses_d6a49c62affeoE8XwiGjQoH5EA, expected sdcard-20261220/research/RESULT.md.

Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat
