#ifndef TENSOR64_HOST_SMOL_SHIM_H
#define TENSOR64_HOST_SMOL_SHIM_H
/* Native (non-N64) stand-ins so smol_decoder.c can be exercised in seconds:
 * file-backed "ROM", a C int4 GEMV in place of the RSP kernel. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define DFS_ESUCCESS 0
#define TICKS_READ() sd_native_ticks()
#define debugf(...) fprintf(stderr, __VA_ARGS__)

typedef struct { size_t total, used; } heap_stats_t;

static FILE *sd_native_rom;
static const char *sd_native_path(void)
{
    const char *p = getenv("T64_PACK");
    return p ? p : "model_weights.bin";
}
static uint32_t sd_native_ticks(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint32_t)(((uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec) * 46875ull / 1000000ull);
}
static void *memalign(size_t al, size_t n) { void *p; return posix_memalign(&p, al, n) ? NULL : p; }
static void *malloc_uncached(size_t n) { return memalign(16, (n + 15) & ~(size_t)15); }
static int benchmark_dfs_init(void) { return DFS_ESUCCESS; }
static int dfs_rom_size(const char *name)
{
    (void)name;
    FILE *f = fopen(sd_native_path(), "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fclose(f);
    return (int)n;
}
static int dfs_open(const char *name) { (void)name; sd_native_rom = fopen(sd_native_path(), "rb"); return sd_native_rom ? 1 : -1; }
static int dfs_seek(uint32_t h, int off, int whence) { (void)h; return fseek(sd_native_rom, off, whence); }
static int dfs_read(void *b, int sz, int n, uint32_t h) { (void)h; return (int)fread(b, sz, n, sd_native_rom); }
static uint32_t get_memory_size(void) { return 8u << 20; }
static void sys_get_heap_stats(heap_stats_t *s) { s->total = 8u << 20; s->used = 0; }

static uint32_t sd_pi_base;
static uint32_t dfs_rom_addr(const char *n) { (void)n; return 0; }
static void sd_stream_begin(void *dst, uint32_t off, uint32_t len)
{
    fseek(sd_native_rom, (long)off, SEEK_SET);
    if (fread(dst, 1, len, sd_native_rom) != len) abort();
}
static void sd_stream_wait(void) {}
static void sd_gemv_init(void) {}
static void sd_gemv_wait(void) {}
static void sd_invalidate(void *p, size_t n) { (void)p; (void)n; }
static void sd_writeback(void *p, size_t n) { (void)p; (void)n; }
/* Reference for the vectorized RSP kernel: same block layout in, same planar lo/hi out. */
static void sd_gemv_submit(const uint8_t *w, const int16_t *a, uint16_t *o, uint32_t rows)
{
    for (uint32_t blk = 0; blk < rows / 8u; ++blk)
        for (uint32_t r = 0; r < 8u; ++r) {
            int32_t acc = 0;
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint8_t *lane = w + (size_t)blk * 256u + j * 16u + r * 2u;
                uint32_t word = ((uint32_t)lane[0] << 8) | lane[1];
                for (uint32_t k = 0; k < 4u; ++k)
                    acc += (int32_t)((word >> (4u * k)) & 0xFu) * a[4u * j + k];
            }
            o[blk * 16u + r] = (uint16_t)((uint32_t)acc & 0xFFFFu);
            o[blk * 16u + 8u + r] = (uint16_t)((uint32_t)acc >> 16);
        }
}

static void sd_gemv_submit_batch2(const uint8_t *weights,
    const int16_t *act0, const int16_t *act1,
    uint16_t *out0, uint32_t rows)
{
    sd_gemv_submit(weights, act0, out0, rows);
    uint16_t *out1 = (uint16_t *)((uint8_t *)out0 + 54272u);
    sd_gemv_submit(weights, act1, out1, rows);
}
#endif
