# SD tail probe upstream-first check v1

**Checked:** 2026-10-19. **Scope:** the task-required ROM logging, SD read API, PI DMA API, and compact histogram/top-32 record format.

## Capability gap

The existing SD probe records percentile summaries and a sparse sample, but this experiment needs every read duration represented in a histogram, exact top-32 records with raw Count endpoints and LBA, and separate per-token SD, PI, and total distributions. The task explicitly requires a ROM, host parser, and host test while forbidding a physical run in this build task.

## Primary-source check

- The official [DragonMinded/libdragon repository](https://github.com/DragonMinded/libdragon) is archived and read-only (observed 2026-10-19). The locally preserved official preview source is pinned to `39d0d6096130836a65710da6730290701d060272` (API capture 2026-10-05), with an Unlicense root notice and third-party notices retained per member. Relevant upstream source: [`include/debug.h`](https://github.com/DragonMinded/libdragon/blob/39d0d6096130836a65710da6730290701d060272/include/debug.h) documents `debug_init_usblog()` and `debugf()` via stderr; [`src/libcart/cart.h`](https://github.com/DragonMinded/libdragon/blob/39d0d6096130836a65710da6730290701d060272/src/libcart/cart.h) exposes separate `cart_card_rd_dram` and `cart_card_wr_dram` entry points; [`src/dma.c`](https://github.com/DragonMinded/libdragon/blob/39d0d6096130836a65710da6730290701d060272/src/dma.c) implements asynchronous PI reads and waits. These are API/source facts, not physical timing claims.
- The repo's existing `benchmarks/n64/sd_engram_probe.c` already uses `debugf`, `cart_card_init`, `cart_card_rd_dram`, `dma_read_async`, and `dma_wait`. The project build uses the installed native libdragon toolchain specified by the task; compiling the new ROM is the integration check against that installation.
- `docs/research_notes/2026-10-17_sd_measured_v1.md` records the physical baseline: 64 KiB PI DMA p50 4,467 us (reported rounded streaming baseline 14 MB/s), single random 512 B SD p50 793 us, and measured serialization. These are prior physical observations, not predictions from this probe.

## Decision and rejected approaches

Reuse the supported libdragon USB logger (`debug_init_usblog` then `debugf`), `sc64_sd_engram.c` for measured C1 SD-to-cart-SDRAM reads, `sd_probe_geometry.h` for range validation, and `sd_probe_stats.h` for nearest-rank calculation. Keep `cart_card_rd_dram` for geometry/re-read preflight and a one-sector equivalence check against the staged C1 path. Keep the existing `META` / `T64BENCH` line convention and define a task-local schema v1 for histogram buckets and exact top records; pair it with a host parser and test as requested. No new library, service, wrapper, or persistent transport is needed.

The prior physical 793 us baseline used `cart_card_rd_dram`; it is a separate path from the measured C1 driver and is retained only as frozen context for the later physical comparison. It is not treated as a calibrated prediction for the new driver path.

The existing T64HW02 path stores a bounded SRAM payload. It is not selected for this run because the multi-case histogram plus top-32 output can exceed that payload; streaming the compact nonempty buckets and top samples over USB avoids truncation and leaves the log available as a raw host file. Card writes, format commands, and erase commands are excluded from the ROM path.

The schema is task-local and removable with the probe. No new protocol service or generic capture framework is being introduced. The build does not claim physical behavior; the HIL runner is a separate operator step under `sc64_session`.
