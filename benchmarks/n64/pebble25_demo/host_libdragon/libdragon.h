#ifndef PEBBLE_HOST_LIBDRAGON_H
#define PEBBLE_HOST_LIBDRAGON_H

/* Minimal libdragon/macOS platform stubs so the *real* guest main.c can run on
 * the host against the real core. This exists to validate control flow, asset
 * parsing, prompt cycling and greedy decoding before a console lease is spent:
 * it produces no timing evidence of any kind.
 *
 * The three ROM assets are mapped at synthetic cartridge addresses:
 *   0x10000000 pack.t64p   0x18000000 prompts.bin   0x19000000 vocab.bin
 * dma_read_async() copies out of the matching host buffer. */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#define DFS_DEFAULT_LOCATION 0
#define DFS_ESUCCESS 0
#define TICKS_PER_SECOND 46875000u

typedef enum { DEPTH_16_BPP = 0 } depth_t;

int dfs_init(uint32_t base_fs_loc);
uint32_t dfs_rom_addr(const char *path);
int dfs_rom_size(const char *path);

void dma_read_async(void *ram, unsigned long pi, unsigned long len);
void dma_wait(void);
void data_cache_hit_invalidate(void *p, unsigned len);
void data_cache_hit_writeback(void *p, unsigned len);
void data_cache_hit_writeback_invalidate(void *p, unsigned len);

unsigned get_memory_size(void);
bool debug_init_usblog(void);
void wait_ms(unsigned ms);

uint32_t pb_host_ticks(void);
#define TICKS_READ() pb_host_ticks()
#define debugf(...) printf(__VA_ARGS__)

/* PI DOM1 timing registers: plain variables on the host. */
extern uint32_t g_pir[4];

#endif /* PEBBLE_HOST_LIBDRAGON_H */
