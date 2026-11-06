#ifndef N3_HOST_STUB_DRAGON
#define N3_HOST_STUB_DRAGON
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#define DFS_DEFAULT_LOCATION 0
#define DFS_ESUCCESS 0
uint32_t n3_host_ticks(void);
#define TICKS_READ() n3_host_ticks()
bool debug_init_usblog(void);
void debugf(const char *,...);
int get_memory_size(void);
int dfs_init(uint32_t);
uint32_t dfs_rom_addr(const char *);
int dfs_rom_size(const char *);
void data_cache_hit_writeback_invalidate(void *,size_t);
void data_cache_hit_invalidate(void *,size_t);
void dma_read_raw_async(void *,uint32_t,size_t);
void dma_wait(void);
uint32_t io_read(uint32_t);
void io_write(uint32_t,uint32_t);
void disable_interrupts(void);
void enable_interrupts(void);
#endif
