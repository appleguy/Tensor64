/* TestFS prompt-1 qualification. No second PI user may run at this call site. */
#include <libdragon.h>
#include <string.h>
#include "runtime_prompt_pi.h"
#include "visitor_cart_reader.h"

#define CART_BASE 0x10000000u
#define CART_LIMIT 0x13fe0000u
#define USB_BEGIN 0x13800000u
#define USB_END 0x13900000u
#define ASSET_BYTES 1506868u

/* Isolate DMA from other cache lines and avoid a second stack bounce. */
static uint8_t bounce[512] __attribute__((aligned(64)));
static visitor_cart encoder;
static uint32_t calls, pi_bytes;
int fw8_text_encode(visitor_cart *, const uint8_t *, unsigned, uint32_t *, unsigned, unsigned *);

static bool in_rom(uint32_t addr, size_t n) {
    const uint64_t end = (uint64_t)addr + n;
    return addr >= CART_BASE && end <= CART_LIMIT && (addr >= USB_END || end <= USB_BEGIN);
}

static int fetch(void *opaque, uint32_t off, void *dest, size_t n) {
    const uint32_t base = *(const uint32_t *)opaque;
    uint8_t *out = dest;
    if (off > ASSET_BYTES || n > ASSET_BYTES - off) return 0;
    while (n) {
        uint32_t addr = base + off, aligned = addr & ~1u, skip = addr - aligned;
        size_t lane = 0x10000u - (aligned & 0xffffu);
        size_t take = n;
        if (take > sizeof bounce - skip) take = sizeof bounce - skip;
        if (take > lane - skip) take = lane - skip;
        size_t dma = (skip + take + 1u) & ~(size_t)1u;
        if (!take || !in_rom(aligned, dma) || aligned < base || aligned + dma > base + ASSET_BYTES)
            return 0;
        data_cache_hit_invalidate(bounce, sizeof bounce);
        dma_read(bounce, aligned, dma);
        data_cache_hit_invalidate(bounce, sizeof bounce);
        calls++;
        pi_bytes += dma;
        memcpy(out, bounce + skip, take);
        out += take;
        off += take;
        n -= take;
    }
    return 1;
}

bool fw8_runtime_prompt1(uint32_t *ids, unsigned count) {
    static const uint8_t prompt[] =
        "\n<|im_start|>user\nWhat is gravity?<|im_end|>\n<|im_start|>assistant\n";
    uint32_t fresh[14];
    unsigned obtained = 0;
    uint32_t alias = dfs_rom_addr("model_tokenizer.bin");
    uint32_t base = alias & 0x1fffffffu;
    if (count != 14 || !ids || !alias || (base & 1u) || !in_rom(base, ASSET_BYTES) ||
            dfs_rom_size("model_tokenizer.bin") != ASSET_BYTES)
        return false;
    calls = pi_bytes = 0;
    if (!visitor_cart_init(&encoder, fetch, &base, ASSET_BYTES) ||
            encoder.count != 32768 || encoder.merges != 32001 ||
            visitor_cart_base_extent(&encoder) != ASSET_BYTES)
        return false;
    const uint32_t init_calls = calls, init_bytes = pi_bytes;
    if (fw8_text_encode(&encoder, prompt, sizeof prompt - 1u, fresh, count, &obtained) != 0 ||
            obtained != count || memcmp(ids, fresh, sizeof fresh) != 0)
        return false;
    memcpy(ids, fresh, sizeof fresh);
    debugf("T64BENCH,W8_PROMPT_CART,index=1,ids=%u,base=%08lx,extent=%u,init_reads=%lu,init_bytes=%lu,encode_reads=%lu,encode_bytes=%lu\n",
           count, (unsigned long)base, ASSET_BYTES, (unsigned long)init_calls, (unsigned long)init_bytes,
           (unsigned long)(calls - init_calls), (unsigned long)(pi_bytes - init_bytes));
    return true;
}
