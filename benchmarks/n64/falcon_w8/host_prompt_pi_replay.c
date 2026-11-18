/* Host copy/cache shim, deliberately never links libdragon or a device backend. */
#include <inttypes.h>
#include <libdragon.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "runtime_prompt_pi.h"

enum { ASSET_BYTES = 1506868, MAX_READS = 512 };
static uint8_t asset[ASSET_BYTES];
static uint32_t base, exposed_address;
static size_t exposed_size = ASSET_BYTES;
static unsigned calls, cache_state;
static void *cache_buffer;
static uint32_t addresses[MAX_READS];
static unsigned lengths[MAX_READS];

static void check(bool ok, const char *why) {
    if (!ok) {
        fprintf(stderr, "%s\n", why);
        exit(2);
    }
}

uint32_t dfs_rom_addr(const char *name) {
    check(!strcmp(name, "model_tokenizer.bin"), "unexpected DFS address lookup");
    return exposed_address;
}

size_t dfs_rom_size(const char *name) {
    check(!strcmp(name, "model_tokenizer.bin"), "unexpected DFS size lookup");
    return exposed_size;
}

void data_cache_hit_invalidate(void *p, size_t n) {
    check(((uintptr_t)p & 63u) == 0 && n == 512, "misaligned or partial cache invalidation");
    check(cache_state == 0 || (cache_state == 2 && p == cache_buffer), "incorrect cache ordering");
    cache_buffer = p;
    cache_state = cache_state == 0 ? 1u : 0u;
}

void dma_read(void *p, uint32_t addr, size_t n) {
    check(cache_state == 1 && p == cache_buffer, "DMA missing prior cache invalidate");
    check(calls < MAX_READS && addr >= base && (addr & 1u) == 0 && n && !(n & 1u) && n <= 512 &&
          (uint64_t)addr + n <= (uint64_t)base + sizeof asset &&
          (addr & 0xffffu) + n <= 0x10000u, "unsafe adapter DMA");
    addresses[calls] = addr;
    lengths[calls++] = (unsigned)n;
    cache_state = 2;
    memcpy(p, asset + addr - base, n);
}

static void must_reject_unchanged(uint32_t *ids, unsigned count, unsigned expected_reads) {
    uint32_t before[14];
    memcpy(before, ids, sizeof before);
    calls = 0;
    fw8_prompt_pi_stats stats;
    check(!fw8_runtime_prompt1(ids, count, &stats) && !memcmp(ids, before, sizeof before),
          "invalid input was accepted or changed control IDs");
    check(calls == expected_reads && cache_state == 0, "wrong reads on rejection");
}

int main(int argc, char **argv) {
    check(argc == 3, "usage: host_prompt_pi_replay ASSET PI_BASE");
    char *tail;
    unsigned long arg = strtoul(argv[2], &tail, 16);
    check(tail != argv[2] && !*tail && arg >= 0x10000000u && arg < 0x13800000u, "invalid PI base");
    base = (uint32_t)arg;
    /* Exercise actual KSEG1 alias masking rather than passing only physical. */
    exposed_address = base | 0xa0000000u;
    FILE *fp = fopen(argv[1], "rb");
    check(fp && fread(asset, 1, sizeof asset, fp) == sizeof asset && fgetc(fp) == EOF &&
          !ferror(fp) && fclose(fp) == 0, "wrong fixture asset extent");

    uint32_t ids[14] = {709,227,2101,709,4662,860,18126,554,228,709,227,963,10259,709};
    fw8_prompt_pi_stats stats;
    check(fw8_runtime_prompt1(ids, 14, &stats) && cache_state == 0, "exact prompt replay failed");
    check(calls == stats.init_reads + stats.encode_reads, "adapter read counts disagree");
    unsigned total_calls = calls, total_bytes = 0;
    printf("%" PRIu32 " %" PRIu32 " %" PRIu32 " %" PRIu32 "\n",
           stats.init_reads, stats.init_bytes, stats.encode_reads, stats.encode_bytes);
    for (unsigned i = 0; i < calls; ++i) {
        printf("%" PRIu32 " %u\n", addresses[i], lengths[i]);
        total_bytes += lengths[i];
    }
    check(total_bytes == stats.init_bytes + stats.encode_bytes, "adapter byte counts disagree");
    for (unsigned i = 0; i < 14; ++i) printf("%s%" PRIu32, i ? " " : "", ids[i]);
    puts("");

    must_reject_unchanged(ids, 13, 0);
    exposed_address = 0;
    must_reject_unchanged(ids, 14, 0);
    exposed_address = (base | 0xa0000000u) + 1;
    must_reject_unchanged(ids, 14, 0);
    exposed_address = 0xb37ffff0u; /* member would overlap the SC64 USB aperture */
    must_reject_unchanged(ids, 14, 0);
    exposed_address = base | 0xa0000000u;
    exposed_size--;
    must_reject_unchanged(ids, 14, 0);
    exposed_size++;
    asset[0] ^= 1; /* magic mismatch after exactly one header read */
    must_reject_unchanged(ids, 14, 1);
    asset[0] ^= 1;
    ids[7]++;
    must_reject_unchanged(ids, 14, total_calls);
    ids[7]--;
    calls = 0;
    check(fw8_runtime_prompt1(ids, 14, &stats) && cache_state == 0 && calls == total_calls,
          "a rejected prompt poisoned the next initialization");
    return 0;
}
