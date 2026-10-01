#ifndef TENSOR64_NATIVE_HOST_LIBDRAGON_COMPAT_H
#define TENSOR64_NATIVE_HOST_LIBDRAGON_COMPAT_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

typedef struct rspq_block_s rspq_block_t;

typedef struct {
    size_t total;
    size_t used;
} heap_stats_t;

struct mallinfo {
    size_t arena;
    size_t uordblks;
    size_t fordblks;
};

#define DFS_ESUCCESS 0
#define TICKS_READ() ((uint32_t)0)

void debugf(const char *format, ...);
void *malloc_uncached(size_t bytes);
void free_uncached(void *pointer);
void *memalign(size_t alignment, size_t bytes);
int benchmark_dfs_init(void);
int dfs_rom_size(const char *name);
int dfs_open(const char *name);
int dfs_size(uint32_t handle);
int dfs_read(void *buffer, int size, int count, uint32_t handle);
int dfs_seek(uint32_t handle, int offset, int whence);
int dfs_close(uint32_t handle);
uint32_t get_memory_size(void);
void sys_get_heap_stats(heap_stats_t *stats);
struct mallinfo mallinfo(void);

#endif
