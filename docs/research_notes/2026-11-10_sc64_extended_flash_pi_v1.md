# SC64 extended flash PI probe

## Pre-write safety and upload

Firmware backup and SHA-256: `/Volumes/NVM/Tensor64-Private/working/sc64_fpga_profiler_v1/backup/pi-flash-firmware-backup.bin` and `.sha256`.
Official deployer command (inside `sc64_session`):

```sh
/Volumes/NVM/AI_Coding_Projects/Tensor64/dist/summercart64_payload/host-tools/sc64deployer -p ftdi://s:0x0403:0x6014:SC64A9NQ69 upload --reboot --save-type sram --no-shadow /Volumes/NVM/Tensor64-Private/working/sc64_extended_flash_probe/probe.z64
```

Source: `sw/deployer/src/sc64/mod.rs`, `rom_upload` logic and `flash_program`/`flash_erase`: with `--no-shadow`, all first 64 MiB go to SDRAM; the next 1 MiB alone goes to internal flash `0x04000000..0x040fffff`. The loop erases the required erase blocks then writes once. No shadow write occurs. SC64 `docs/01_memory_map.md` places protected bootloader at `0x04e00000..0x04fdffff`, outside this range; the 14 MiB extended mapping ends before it. The pinned controller source `sw/controller/src/flash.h` reports 128 KiB per erase command; `flash.c` implements each with two 64 KiB chip erases. Thus the source-derived count for a successful 1 MiB upload is 8 erase commands / 16 physical 64 KiB erases, plus one 1 MiB program command (`MEMORY_CHUNK_LENGTH` is 1 MiB). The deployer did not log the device-reported geometry or individual erase commands; these counts are source-derived, not individually observed.


## Physical result

N64 + Expansion Pak and SC64A9NQ69, firmware v2.20.2, CP0 Count nominal 46.875 MHz. USB debug attached; SD initialized/idle; no VI measurement claim. Three runs: fast baseline, a slower diagnostic, and a slow size/latency/timing sweep. Raw logs, deployer logs, ROMs, flash readback and pre/post info are retained in `/Volumes/NVM/Tensor64-Private/working/sc64_extended_flash_probe/`. Fast ROM SHA-256 `e592c7cb6eedf5cbfc0abfceb379247927ff8834322a36ab1dd1e132edc004d7`, final slow ROM `abe03ef3ce4dcd4004caf3f0294d49ec2b8fc3196b0d93593b2710d2f1caa359`. `main_fast.c`, `main_middle.c`, and `main.c` are the respective guest sources. The 1 MiB flash readback via deployer `dump 0x04000000 0x100000` matched the written pattern byte-for-byte. One flash programming upload was made; the later 9 MiB ROM uploads used `--no-shadow` and cannot reach flash via the deployer upload path. Original option 14 was disabled; it was verified disabled after parking. Final idle ROM was digest-pinned `019da4e5`.

Each cell gives the two per-DMA rates in decimal MB/s; every DMA is individually CRC-32 checked. At the requested (5,4,15,0), SDRAM data was correct, but the very first flash 4 KiB read failed, so the fast sweep stopped immediately; flash rates cannot be called usable throughput. At the slower (5,40,15,3), both regions passed both repeats at all sizes.

| bytes | SDRAM fast MB/s | flash fast | SDRAM slow MB/s | flash slow MB/s | expected CRC-32 |
|---:|---:|---:|---:|---:|---|
| 4096 | 19.238, 19.300 | 19.370 (bad CRC; stopped) | 2.749, 2.750 | 2.749, 2.749 | `a4dbf991` |
| 16384 | 19.446, 19.439 | not read | 2.752, 2.752 | 2.752, 2.752 | `1ec6d625` |
| 65536 | 19.467, 19.467 | not read | 2.752, 2.752 | 2.752, 2.752 | `1bcac1e0` |
| 262144 | 19.466, 19.468 | not read | 2.752, 2.752 | 2.752, 2.752 | `c5a8ed69` |
| 1048576 | 19.468, 19.468 | not read | 2.752, 2.752 | 2.752, 2.752 | `c4723b78` |

The fast flash 4 KiB CRC was `a77b5160`, not `a4dbf991`. Another diagnostic (5,10,15,3) failed at the first flash 4 KiB: `688cfd53`. Slow sweep (5,40,15,3) passed all flash and SDRAM size reads. Its faster flash-only sweep held LAT=5, PGS=15, RLS=3, stepped PWD from 39 down with two 64 KiB reads each: PWD 39 through 28 matched CRC; PWD 28 achieved 3.740, 3.740 MB/s. First error was PWD 27, first read CRC `71571668` vs `1bcac1e0`, and the sweep stopped. This is a small sample, not a safe timing margin or a voltage/temperature qualification. Final FIFO flags included read-wait/read-failure, but flags are sticky and cannot be assigned to a particular read.

At (5,40,15,3), the **complete 4 KiB DMA**, not an isolated first-word latency, after an idle gap of at least 100 ms took flash 1489.8 and 1489.4 µs, SDRAM 1490.0 and 1489.8 µs. After a 512 KiB address jump the target DMA took flash 1489.2 and 1489.3 µs, SDRAM 1489.8 and 1490.0 µs; source jump read CRC `1fbfda83` passed in all cases. CRC computation, cache maintenance and register restoration occur between the two transfers; no USB log is emitted between them. These observations do not resolve first-word or flash-cache latency, nor do they establish the requested latency at the corrupt fast timing.

## Interpretation

The frozen `pi_timing_v2_predictions.json` projected approximately 19.46 MB/s at 64 KiB based on SDRAM; the fast SDRAM control reproduces that prediction, but **it does not transfer to flash correctness**. Flash is not usable at that timing on this console. At 2.752 MB/s proven over the slow sweep, or 3.740 MB/s in two 64 KiB checks at PWD 28, flash may be useful for infrequent or small cold tables if its cost and integrity checks are acceptable; the full-token impact and repeated random lookup latency remain unmeasured. It is unattractive for bulk streamed weights compared with the 19.467 MB/s SDRAM control, and a larger model cannot be judged viable on these measurements alone. No claim of robust production-safe timing follows from two repeats.
