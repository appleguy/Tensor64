#ifndef TENSOR64_SD_ENGRAM_PROBE_H
#define TENSOR64_SD_ENGRAM_PROBE_H

#include <stdbool.h>

/**
 * Run the Tensor64 physical MicroSD card random access latency benchmark:
 * 1. Initialize cart and SD interface via libcart (SummerCart64).
 * 2. Benchmark random 1-sector (512 B), 2-sector (1024 B), 4-sector (2048 B), and 8-sector (4096 B) reads to RDRAM.
 * 3. Benchmark random 1-sector (512 B) and 2-sector reads directly to Cartridge SDRAM.
 * 4. Benchmark sequential 1-sector reads to RDRAM (controller seek vs stream comparison).
 * 5. Benchmark simulated Top-2 Engram dual retrieval (back-to-back independent slot fetches).
 * 6. Record exact CP0 timer ticks, min/avg/median/p90/p99/max latency, and throughput into SRAM telemetry.
 */
bool t64_sd_engram_probe_run(bool expansion_pak);

#endif /* TENSOR64_SD_ENGRAM_PROBE_H */
