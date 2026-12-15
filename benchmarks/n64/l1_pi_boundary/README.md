# Raw PI reads across page boundaries

Use this N64 diagnostic to distinguish a bad **first** DMA from the planned reconstruction in the decoder. It reads an address-dependent fixture embedded in the ROM. It does not read an SD card, change the installed FPGA image or repair the destination. The physical boot uses the E3fix firmware. Both rows refer to PI timings on that same firmware.

| Condition | Latency | Pulse width | Page size | Release |
|---|---:|---:|---:|---:|
| Control | 5 | 5 | 15 | 1 |
| Fast | 5 | 3 | 15 | 0 |

## Reproduce the host and emulator checks

From this directory, point N64_INST at the project SDK. Run in a clean build directory for a different SDK. The generated 4 MiB ROM contains a 512 KiB primary region starting at cart address 0x10200000 and a far sector group starting at 0x10300000.

```sh
python3 -B selftest.py --sanitize
export PATH="$N64_INST/bin:$PATH"
make all
python3 -B ../aggressive_core_probe/run_ares.py boundary.z64 functional.log --protocol pib --timeout 130
python3 -B score_boundary.py functional.log boundary.z64 > emu.json
python3 -c 'import json; a=json.load(open("emu.json")); assert a["complete"] and a["raw_clean"] and a["transfers"] == 376'
```

Run the emulator command on the configured Ares host. The emulator checks functionality. Only a physical console measures the PI. The host self-test also injects deliberate corruption, protocol faults and truncated captures. Its C mock runs the same DMA sequencing and comparison code as the guest.

## Read the measurements

Each of 16 groups issues an 8 KiB within-page control and 15 tests at the three interior 128 KiB boundaries. Each test starts 0, 8, 24, 4096 or 8184 bytes before its boundary. Half the groups first read 64 KiB at a fixed remote address before each of the 15 tests. No debug log or validation separates the two accesses. A previous read controls the immediate history without guaranteeing a cold start. Each stratum follows A B B A order twice.

The 256 trials result in 376 DMA operations covering 9,961,472 transferred bytes. The number of **distinct** sampled addresses is much smaller. Ticks span the DMA register issue and the observed wait, including software overhead. They exclude CRC, validation, transmission of logs and the conditioning transfer when measuring the following read. The convention here uses 46,875 ticks per millisecond. Do not infer a sustained decoder rate from these isolated bursts.

For a physical log use the exact ROM readback and pass the receipt's session UUID as the third argument to `score_boundary.py`. The score requires a matching session, ROM hash, CRC reconstructed from the immutable fixture and every raw difference, PI restoration, canaries, order and final counts. The first flag after the version in `PIB,DONE` denotes a complete measurement. The next flag reports whether all bytes agreed. A complete dirty capture is evidence of a fault. Inspect both flags. The first and second halfwords of the page head are counted separately. A word with two mismatched halves counts as one dirty word. More than 32 dirty words in one transfer stops the test.

## First observation on December 15, 2026

The original E3fix run used ROM `be94b42f0c3e3d5400285e2e8a512f9cc2aa3723653c0cd8b4220a174df428e5` in session `c4b68ada-d7d0-4eb9-82b4-18e321cb7725`. Both profiles returned zero mismatches. Each profile had 96 crossing transfers in 24 programmed conditions. Median crossing ticks were 26,201.5 for control and 16,932 for fast. Keep decoder guards. One boot cannot resolve rare faults or qualify another firmware. Evidence and the one-shot console procedure are in the Tensor64 integration workspace under `integrated-20261214/review/probe`.
