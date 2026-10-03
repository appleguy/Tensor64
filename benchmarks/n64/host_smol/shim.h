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

static void sd_gemv_init(void) {}
static void sd_gemv_wait(void) {}
static void sd_gemv_submit(const uint8_t *w, const int16_t *a, int32_t *o, uint32_t rows)
{
    for (uint32_t r = 0; r < rows; ++r) {
        int32_t acc = 0;
        const uint8_t *row = w + (size_t)r * 32u;
        for (uint32_t i = 0; i < 32u; ++i) {
            int lo = row[i] & 0xF, hi = row[i] >> 4;
            if (lo >= 8) lo -= 16;
            if (hi >= 8) hi -= 16;
            acc += lo * a[2 * i] + hi * a[2 * i + 1];
        }
        o[r] = acc;
    }
}
#endif
