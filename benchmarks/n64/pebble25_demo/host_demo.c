/* Host platform shim: runs the real benchmarks/n64/pebble25_demo/main.c (compiled
 * with -Dmain=pebble_guest_main) against the real portable core, with the cart,
 * the DFS, the status band and the PI timer replaced by host stand-ins.
 *
 * Purpose: prove the guest's own control flow -- DFS asset parsing, prompt
 * cycling, greedy loop, end-of-run bookkeeping -- before spending console time.
 * The generated text is the same computation the ROM performs, so a match with
 * scripts/pebble_pack_ref.py is a real cross-check of the ROM's decode path.
 *
 * Evidence class: HOST. Nothing here is a timing measurement.
 *
 * Usage: host_demo <pack.t64p> <prompts.bin> <vocab.bin>
 */

/* Built with -Dmain=pebble_guest_main (that rename is for main.c, not for us). */
#undef main

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <libdragon.h>

#include "../common/t64_status.h"
#include "../crash_recovery.h"
#include "../sc64aux.h"

/* 128 MiB apart: the W6 pack alone is 19.1 MiB of cartridge space. */
#define CART_BASE 0x10000000u
#define PRMT_BASE 0x18000000u
#define VOCB_BASE 0x19000000u

uint32_t g_pir[4] = { 5u, 5u, 15u, 1u };
char *__heap_top; /* the guest lowers libdragon's heap limit; nothing to do here */

static int g_asset_index(const char *path)
{
    if (strcmp(path, "pack.t64p") == 0)
        return 0;
    if (strcmp(path, "prompts.bin") == 0)
        return 1;
    if (strcmp(path, "vocab.bin") == 0)
        return 2;
    return -1;
}

typedef struct {
    uint32_t base;
    uint8_t *data;
    size_t size;
    const char *name;
} host_asset;

static host_asset g_assets[3];

static host_asset *asset_for(uint32_t pi)
{
    /* Range test, not a page compare: the pack is 19.1 MiB, so it spans past
     * 0x11000000 and into the next page of the synthetic address map. */
    if (pi >= CART_BASE && pi < PRMT_BASE)
        return &g_assets[0];
    if (pi >= PRMT_BASE && pi < VOCB_BASE)
        return &g_assets[1];
    if (pi >= VOCB_BASE && pi < VOCB_BASE + 0x01000000u)
        return &g_assets[2];
    return NULL;
}

static void load_asset(host_asset *a, const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "host_demo: cannot open %s: %s\n", path, strerror(errno));
        exit(2);
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fprintf(stderr, "host_demo: seek failed on %s\n", path);
        exit(2);
    }
    long n = ftell(f);
    rewind(f);
    a->data = malloc((size_t)n);
    if (!a->data || fread(a->data, 1, (size_t)n, f) != (size_t)n) {
        fprintf(stderr, "host_demo: read failed on %s\n", path);
        exit(2);
    }
    fclose(f);
    a->size = (size_t)n;
    a->name = path;
}

/* ------------------------------------------------------- platform stand-ins */

int dfs_init(uint32_t base_fs_loc)
{
    (void)base_fs_loc;
    return DFS_ESUCCESS;
}

uint32_t dfs_rom_addr(const char *path)
{
    int i = g_asset_index(path);
    return i < 0 ? 0u : g_assets[i].base;
}

int dfs_rom_size(const char *path)
{
    int i = g_asset_index(path);
    return i < 0 ? -1 : (int)g_assets[i].size;
}

void dma_read_async(void *ram, unsigned long pi, unsigned long len)
{
    host_asset *a = asset_for((uint32_t)pi);
    if (!a) {
        fprintf(stderr, "host_demo: DMA outside the asset map pi=%08lx len=%lu\n",
                pi, len);
        exit(3);
    }
    uint32_t off = (uint32_t)pi - a->base;
    if (off + len > a->size) {
        fprintf(stderr, "host_demo: bad DMA pi=%08lx len=%lu\n", pi, len);
        exit(3);
    }
    memcpy(ram, a->data + off, len);
}

void dma_wait(void) {}

void data_cache_hit_invalidate(void *p, unsigned len)
{
    (void)p;
    (void)len;
}

void data_cache_hit_writeback(void *p, unsigned len)
{
    (void)p;
    (void)len;
}

void data_cache_hit_writeback_invalidate(void *p, unsigned len)
{
    (void)p;
    (void)len;
}

unsigned get_memory_size(void) { return 8u * 1024u * 1024u; }

bool debug_init_usblog(void) { return true; }

void wait_ms(unsigned ms) { (void)ms; }

void *memalign(size_t alignment, size_t size)
{
    void *p = NULL;
    if (posix_memalign(&p, alignment, size ? size : 1u) != 0)
        return NULL;
    return p;
}

uint32_t pb_host_ticks(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint32_t)((uint64_t)ts.tv_sec * 46875000ull +
                      (uint64_t)ts.tv_nsec * 46875000ull / 1000000000ull);
}

void t64_crash_recovery_install(void) {}
void sc64aux_init(sc64aux_halt_fn on_halt) { (void)on_halt; }
uint32_t sc64aux_poll(void) { return 0; }
int sc64aux_ready(void) { return 0; }

/* No status band on the host: echo the text and phase straight to stdout so a
 * run is readable in a log. */
void t64_status_init(const char *rom, const char *sha8)
{
    printf("STATUS,INIT,rom=%s,sha=%s\n", rom ? rom : "", sha8 ? sha8 : "");
    fflush(stdout);
}

static int g_done_updates;

void t64_status_update(const t64_status_data *d)
{
    if (!d)
        return;
    printf("STATUS,phase=%s,prompt=%u/%u,token=%u/%u,ms_token=%.3f,text=\"%s\"\n",
           d->phase ? d->phase : "", d->prompt, d->prompts, d->token, d->tokens,
           d->total_ticks ? (double)d->total_ticks * 1000.0 /
                                (46875000.0 * (d->measured_tokens ? d->measured_tokens : 1))
                          : 0.0,
           d->text ? d->text : "");
    fflush(stdout);
    /* The ROM idles on its result screen forever; the host harness stops here. */
    if (d->phase && strcmp(d->phase, "DONE") == 0 && ++g_done_updates >= 2)
        exit(0);
}

int pebble_guest_main(void);

int main(int argc, char **argv)
{
    if (argc != 4) {
        fprintf(stderr, "usage: %s <pack.t64p> <prompts.bin> <vocab.bin>\n", argv[0]);
        return 2;
    }
    g_assets[0].base = CART_BASE;
    g_assets[1].base = PRMT_BASE;
    g_assets[2].base = VOCB_BASE;
    load_asset(&g_assets[0], argv[1]);
    load_asset(&g_assets[1], argv[2]);
    load_asset(&g_assets[2], argv[3]);
    printf("HOST,assets=pack:%zu,prompts:%zu,vocab:%zu\n", g_assets[0].size,
           g_assets[1].size, g_assets[2].size);
    int rc = pebble_guest_main();
    printf("HOST,guest_main_returned=%d\n", rc);
    return rc;
}
