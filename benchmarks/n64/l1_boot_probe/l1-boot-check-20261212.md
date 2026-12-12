# L1 physical cartridge and RDRAM test

## Decision

Use the split cart mapping in `codesign.event_sim.l1_sc64` for the V3 C13 image. Keep the existing PI model at **22.86 decimal MB/s**. One warm SC64 console on E3fix, factory RI, no SD access. No flash update. The large case works with the same RDRAM destinations and PI byte counts as the model. The PI-only burst takes 599.316–599.369 ms with no RSP work. This is a service cost. Its exposed contribution depends on the schedule. Adding a full 599 ms to compute or subtracting that amount from wall time would both misprice overlap.

## Reproducible layout

Half-open ranges below are file offsets. Add 0x10000000 on PI. The 2 MiB program reserve was a capacity allowance. At that offset the first USB write would start **17,920 bytes into expert 28 of core.4.gate**. The gate is used later even though it is absent from the cold DMA list. The paired matrices at the actual split are in core.4.up.

| Bytes | Contents |
|---|---|
| 0–1,310,720 | executable and zero pad, executable 327,680 B |
| 1,310,720–58,708,480 | capsule starts at byte 0, through up[4] |
| 58,708,480–58,720,256 | unused 11,776 B |
| 58,720,256–59,768,832 | logger and UI reserve |
| 59,768,832–66,940,360 | resume at logical 57,397,760 with up[5], end includes 8,120 B guard |
| 66,940,360–66,945,024 | 16 KiB file pad |
| 66,945,024–66,977,792 | 32 KiB free |
| 66,977,792–67,108,864 | SRAM window |

The [debug transport](https://github.com/DragonMinded/libdragon/blob/trunk/src/usb.c) reads and writes cartridge memory. The installed libdragon archive independently disassembles to base 0x13800000. Its default address does **not** enforce our 1 MiB bound. Keep all USB packets within the reserve, including any incoming commands. The [SC64 deployer](https://github.com/Polprzewodnikowy/SummerCart64/blob/main/sw/deployer/src/sc64/mod.rs) has additional save and shadow modes. Only the tested no-shadow SRAM setting is covered here.

The program allocated a single heap extent and proved it covered [0xB0000,0x73E1C0) before touching it. Transient banks at 0x230000 and 0x424800 alternate. The check includes the whole range down to gaps, KV and scratch sentinels with CRC32. Data outside the range, continuous runtime KV updates, guard evaluation and a full decoder stack still require integration. The 3,056 B planning margin is distinct from the open address space above this range. Reallocation failed in the first emulator test, so allocate once. The linked probe uses 246,020 B across text, data and BSS.

## PHYS evidence

Both warm boots checked 33 cold transfers carrying 5,258,184 bytes (229.129 and 229.147 ms sum of DMA service). The 894-command sweep covered every remaining byte once, including all 435 routed projections. For each of three positions in a single real 5B C13 context, a 219-command full replay with a CRC for every transfer preceded a separate burst. The burst checks the final whole-RAM CRC and status, so only the preceding checked sweep can speak to overwritten intermediate bytes. Timing includes issue gaps within the burst and excludes CRC and USB. No model outputs or saturation claims.

| Position | First boot ms | Second boot ms |
|---|---:|---:|
| 0 | 599.3171 | 599.3159 |
| 63 | 599.3446 | 599.3688 |
| 127 | 599.3627 | 599.3192 |

Runtime panels come from 96-tile banks with complete row groups. The index stores 72-tile parts, so first verify adjacency. Recutting the stem gate/up removes two commands. The 24 fixed and 195 expert commands move **13,737,984 B** per token. MACs, guard computation, SD and concurrent SP arbitration are outside this ROM. Build BTC ran under Ares with the same SHA and 1,584 checked commands. Ares is used for function only.

Workspace root for receipts is `codesign/l1-20261211/console`. Build, source hashes, functional log and original code are under `l1-boot-20261212/l1-panel-boot-btc-20261212`. ROM SHA-256 `e04f5c71d68903a9c6e6fedd53a16d8f27c3383d5fa79ce3ef8d8b0db3c6c04b`. Transfer manifest `l1-boot-20261212/l1-boot-5b-20261212/manifest.json` binds capsule `34402894f810e61e5c3011e120e00c18e6c2b2e841a2952faa3f4990d4c00485`, sealed parent, index, C13 patch and full routes. Generate with `generate.py CO_DIR 5b CAPSULE OUT`, stage the generated files and `l1_sc64.py` next to the probe, build and run `join.py program.z64 l1_boot_probe.z64` as recorded in `l1-compile-boot-20261212.py`. Never upload the bare program. The shared physical runner keeps the firmware identity, hold checks and previous demo recovery.

## Caution/loop/delay findings

`l1-panel-full-bt1-20261212` retains a failed runner status. It assumed only 512 B of logger writes. The 160×32 screen uses 10,240 B. Independent replay used every RGB5551 pixel and each subsequent log overwrite to recover all changed bytes. `l1-panel-full-bt2-20261212` passes with this exact check enabled in the runner. Both have `l1-boot-independent-20261212.json` and hashes for the restored demo. Reproduce with `python3 -B l1-boot-20261212/l1-audit-boot-20261212.py bt1` or `bt2`. Keep the first failure. A masked whole-megabyte readback would miss corruption.
