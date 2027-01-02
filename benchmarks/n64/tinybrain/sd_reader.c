#include "sd_reader.h"

#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include <libdragon.h>
#include <fatfs/ff.h>
#include <libcart/cart.h>

#include "sectors.h"

#ifdef TB_MODEL_CONFIG
volatile uint32_t tb_pwd0_retain_reason;
static unsigned handoff_resets;
#define V8C_MAPPED_FILE tb_sc64_pwd0_read_sectors
#include "v8_image_c.h"

static struct tb_disk disk;
static struct v8_image_c metadata_io, first_io, later_io;
static struct v8_image_c *phase_io = &metadata_io;

#ifdef TB_MODEL_SD_LIST
enum {
    TB_LIST_PHASE = 0x1fff005cu, TB_LIST_TAIL = 0x1fff0054u,
    TB_LIST_RING = 0x1fff0800u, TB_LIST_START = 0x5dd45353u,
    TB_LIST_MODE = 0x5343000eu, TB_LIST_SLOT_MASK = 63u,
    TB_LIST_LIVE = 0x80008000u, TB_LIST_SETTLED = 0x4000u
};
static uint32_t list_slot, list_rate3, active_status;
#ifdef TB_MODEL_SD_LEAN_260
static struct list_entry_shadow {
    uint32_t word[4];
    bool valid;
} list_shadow[TB_LIST_SLOT_MASK + 1];

static void tb_list_check_mode(struct v8_image_c *c, uint32_t reason)
{
    c->last_mode = v8c_peek(c, V8C_MODE);
    if (c->last_mode >> 16 != 0x5b06)
        v8c_retain(c, reason);
}
#else
static uint32_t list_refresh;
#endif
static bool decode_active, list_pi_irq, list_cart_irq;
#ifdef TB_MODEL_RSP_Q8_PIECES
#ifndef TB_MODEL_KEEP_260
static uint32_t refresh_gap_readback;
#endif
static bool refresh_gap_logged;
#endif
static uint32_t scratch_guards[2];

#ifdef TB_MODEL_KEEP_260
enum {
    TB_KEEP_BEGIN = 0x10100000u, TB_KEEP_END = 0x11a79800u,
    TB_KEEP_HEADER = 0x10000034u, TB_KEEP_MAGIC = 0x4b323630u,
    TB_KEEP_GUARD = TB_KEEP_END + 8u
};
static const struct kept_span {
    uint32_t sector, count, cart;
} kept_spans[] = {
#include "tb260-kept.h"
};
static uint32_t kept_present[(TB_KEEP_END - TB_KEEP_BEGIN) / SECTOR_BYTES / 32 + 1];
static bool kept_mapped, kept_preloaded;
static uint32_t kept_guards[2];
static unsigned kept_checked;
static const struct kept_sample {
    uint32_t cart, words[4];
} kept_samples[] = {
#ifdef TB_MODEL_ROUTER_RSP_260
    {0x10132a00u, {0x0ffe2ff4u, 0xf2f0d942u, 0xe0c5fab4u, 0xc21fd7acu}},
#else
    {0x10101000u, {0x70009bbdu, 0x2c4a4c3du, 0x864a8cbcu, 0x84c379bdu}},
#endif
    {0x104e4e00u, {0xe010e320u, 0x22d21c09u, 0xba20ffd0u, 0x2f4bd5d3u}},
    {0x10954600u, {0xb2f2cf3eu, 0x1102131eu, 0xdc0f4a31u, 0x4e17fde7u}},
};

static const struct kept_span *kept_span_at(uint32_t sector, uint32_t *count)
{
    for (unsigned i = 0; i < sizeof kept_spans / sizeof kept_spans[0]; ++i) {
        const struct kept_span *span = &kept_spans[i];
        if (sector >= span->sector && sector - span->sector < span->count)
            return span;
        if (sector < span->sector && span->sector - sector < *count)
            *count = span->sector - sector;
    }
    return NULL;
}

bool tb_sd_keeps_sector(uint32_t offset)
{
    uint32_t count = 1;
    return kept_span_at(offset / SECTOR_BYTES, &count) != NULL;
}

static bool kept_has(uint32_t sector)
{
    return (kept_present[sector / 32] >> (sector % 32)) & 1u;
}

static void kept_land(struct v8_image_c *c, uint32_t sector, uint32_t *count)
{
    c->landing_cart = V8C_CART;
    c->resident = false;
    if (!tb_list_active)
        return;
    const struct kept_span *span = kept_span_at(sector, count);
    if (!span)
        return;
    const uint32_t skip = sector - span->sector;
    c->landing_cart = span->cart + skip * SECTOR_BYTES;
    if (*count > span->count - skip)
        *count = span->count - skip;
    if (kept_preloaded) {
        c->resident = true;
        return;
    }
    const uint32_t first = (c->landing_cart - TB_KEEP_BEGIN) / SECTOR_BYTES;
    c->resident = kept_has(first);
    uint32_t i = 1;
    while (i < *count && kept_has(first + i) == c->resident)
        ++i;
    *count = i;
}

static unsigned kept_check(struct v8_image_c *c)
{
    unsigned checked = 0;
    for (unsigned i = 0; i < sizeof kept_samples / sizeof kept_samples[0]; ++i) {
        const struct kept_sample *sample = &kept_samples[i];
        if (!kept_preloaded && !kept_has((sample->cart - TB_KEEP_BEGIN) / SECTOR_BYTES))
            continue;
        for (unsigned w = 0; w < sizeof sample->words / sizeof sample->words[0]; ++w)
            if (v8c_peek(c, sample->cart + w * sizeof(uint32_t)) != sample->words[w])
                v8c_retain(c, 267);
        ++checked;
    }
    return checked;
}

static void kept_publish(uint32_t cart, uint32_t count)
{
    uint32_t first = (cart - TB_KEEP_BEGIN) / SECTOR_BYTES;
    for (uint32_t i = first; i < first + count; ++i)
        kept_present[i / 32] |= 1u << (i % 32);
}
#endif

static void tb_list_settle(struct v8_image_c *c)
{
    uint32_t start = v8c_clock();
    while ((v8c_peek(c, V8C_LIST) & (TB_LIST_LIVE | TB_LIST_SETTLED)) != TB_LIST_SETTLED)
        if (v8c_clock() - start > TICKS_FROM_MS(1500))
            v8c_retain(c, 251);
}

static void tb_list_begin(struct v8_image_c *c)
{
    uint32_t start = v8c_clock();
    v8c_poke(c, V8C_LIST, 0);
    tb_list_settle(c);
#ifdef TB_MODEL_KEEP_260
    if (!kept_mapped) {
        kept_guards[0] = v8c_peek(c, TB_KEEP_BEGIN - 4);
        kept_guards[1] = v8c_peek(c, TB_KEEP_GUARD);
        kept_preloaded = v8c_peek(c, TB_KEEP_HEADER) == TB_KEEP_MAGIC;
        if (kept_preloaded) {
            if (v8c_peek(c, TB_KEEP_END) != TB_KEEP_MAGIC ||
                v8c_peek(c, TB_KEEP_END + 4) != ~((uint32_t)TB_KEEP_MAGIC))
                v8c_retain(c, 267);
            kept_check(c);
        }
        kept_mapped = true;
    }
#endif
    scratch_guards[0] = v8c_peek(c, V8C_CART - 4);
    scratch_guards[1] = v8c_peek(c, V8C_CART + V8C_MAX * 512u);
    v8c_poke(c, TB_LIST_PHASE, 0x00005d07u);
    v8c_poke(c, V8C_MODE, TB_LIST_MODE);
    if (v8c_peek(c, V8C_MODE) >> 16 != 0x5b06)
        v8c_retain(c, 251);
#ifdef TB_MODEL_RSP_Q8_PIECES
    v8c_poke(c, TB_LIST_PHASE, 0x5c010000u);
#ifndef TB_MODEL_KEEP_260
    if (!refresh_gap_logged)
        refresh_gap_readback = v8c_peek(c, TB_LIST_PHASE);
#endif
#endif
    v8c_poke(c, V8C_LIST, TB_LIST_START);
    if ((v8c_peek(c, V8C_LIST) & ~0x00c01fc0u) != 0x80000000u)
        v8c_retain(c, 251);
    list_slot = 0;
#ifdef TB_MODEL_SD_LEAN_260
    c->select_ticks += v8c_clock() - start;
#else
    list_refresh = v8c_clock();
    c->select_ticks += list_refresh - start;
#endif
    tb_list_active = true;
}

static void tb_list_write(struct v8_image_c *c, uint32_t lba, uint32_t sectors, uint32_t cart)
{
#ifdef TB_MODEL_SD_LEAN_260
    const uint32_t entry = TB_LIST_RING + 16u * list_slot;
    const uint32_t words[] = {((sectors - 1u) << 4) | 5u, cart - 0x10000000u,
                              sectors * 512u, lba};
    struct list_entry_shadow *shadow = &list_shadow[list_slot];
    /* Ordinary writes follow a drained request. The ahead writer has at
     * most two live slots and advances release only after HEAD and PI join. */
    if (v8c_tuple() != V8C_BOOT) v8c_retain(c, 103);
    for (unsigned i = 0; i < sizeof words / sizeof words[0]; ++i) {
        if (!shadow->valid || words[i] != shadow->word[i]) {
            v8c_idle(c);
            v8c_write(entry + 4u * i, words[i]);
            shadow->word[i] = words[i];
        }
    }
    v8c_idle(c);
    shadow->valid = true;
#else
    uint32_t now = v8c_clock();
    if (now - list_refresh >= TICKS_FROM_MS(4000)) {
        if (v8c_peek(c, V8C_MODE) >> 16 != 0x5b06)
            v8c_retain(c, 259);
#ifndef TB_MODEL_RSP_Q8_PIECES
        v8c_poke(c, V8C_MODE, TB_LIST_MODE);
#endif
        if (v8c_peek(c, V8C_MODE) >> 16 != 0x5b06)
            v8c_retain(c, 259);
        list_refresh = now;
    }
    const uint32_t entry = TB_LIST_RING + 16u * list_slot;
    v8c_poke(c, entry, ((sectors - 1u) << 4) | 5u);
    v8c_poke(c, entry + 4, cart - 0x10000000u);
    v8c_poke(c, entry + 8, sectors * 512u);
    v8c_poke(c, entry + 12, lba);
#endif
    list_slot = (list_slot + 1u) & TB_LIST_SLOT_MASK;
}

static void tb_list_post(struct v8_image_c *c, uint32_t lba, uint32_t sectors, uint32_t cart)
{
    tb_list_write(c, lba, sectors, cart);
    v8c_poke(c, TB_LIST_TAIL, list_slot);
#ifdef TB_INCREMENTAL_REPLY
    extern void tb_reply_draw_during_io(void);
    tb_reply_draw_during_io();
#endif
}

static void tb_list_wait(struct v8_image_c *c)
{
    uint32_t start = v8c_clock();
    bool saw_rate3 = false;
    for (;;) {
        uint32_t raw = v8c_peek(c, V8C_LIST);
        uint32_t head = (raw >> 16) & TB_LIST_SLOT_MASK;
        if ((raw & ~0x0fff9fc0u) != (0x80000000u | list_slot) ||
            (head != list_slot && head != ((list_slot - 1u) & TB_LIST_SLOT_MASK)) ||
            v8c_clock() - start > TICKS_FROM_MS(1000))
            v8c_retain(c, 252);
        if (((raw >> 22) & 3u) == 3u) {
            saw_rate3 = true;
            active_status = raw;
        }
        if (head == list_slot && !(raw & 0x8000u))
            break;
    }
    list_rate3 += saw_rate3;
}

#ifdef TB_MODEL_SD_AHEAD_260
enum { TB_AHEAD_B = 0x13000200u, TB_AHEAD_PAGES = 2 };
static struct sd_ahead {
    const struct tb_sd_span *spans;
    unsigned count, next_span, span_scheduled;
    unsigned start_slot, posted, head, released;
    unsigned last_rate;
    uint32_t guards[2];
    struct sd_ahead_page {
        uint32_t lba, sectors, used;
    } page[TB_AHEAD_PAGES];
} ahead;
static volatile struct ahead_fault {
    uint32_t reason, raw, elapsed, head, posted, released, need, next_span, count;
    uint32_t lba, expected_lba;
} ahead_fault;

static void ahead_note(uint32_t reason, uint32_t raw, uint32_t elapsed, unsigned need)
{
    ahead_fault = (struct ahead_fault){
        .reason=reason, .raw=raw, .elapsed=elapsed, .head=ahead.head,
        .posted=ahead.posted, .released=ahead.released, .need=need,
        .next_span=ahead.next_span, .count=ahead.count,
    };
}

static uint32_t ahead_cart(unsigned index)
{
#ifdef TB_MODEL_SD_LEAN_260
    index += ahead.start_slot;
#endif
    return index % TB_AHEAD_PAGES ? TB_AHEAD_B : V8C_CART;
}

/* As in the V6 rolling follower, HEAD certifies a completed prefix.
 * Unwrap it against the last observation. BUSY may be for the other page. */
static void ahead_observe(struct v8_image_c *c, unsigned need, bool drain)
{
    uint32_t start = v8c_clock();
    if ((drain && need != ahead.posted) || need > ahead.posted) {
        ahead_note(271, 0, 0, need);
        v8c_retain(c, 271);
    }
    for (;;) {
        const uint32_t raw = v8c_peek(c, V8C_LIST);
        const unsigned slot = (raw >> 16) & TB_LIST_SLOT_MASK;
        ahead.head += (slot - ahead.start_slot - ahead.head) & TB_LIST_SLOT_MASK;
        if ((raw & ~0x0fff9fc0u) != (0x80000000u | list_slot)) {
            ahead_note(269, raw, v8c_clock() - start, need);
            v8c_retain(c, 269);
        }
        if (ahead.head > ahead.posted) {
            ahead_note(270, raw, v8c_clock() - start, need);
            v8c_retain(c, 270);
        }
        const uint32_t elapsed = v8c_clock() - start;
        if (elapsed > TICKS_FROM_MS(1000)) {
            ahead_note(272, raw, elapsed, need);
            v8c_retain(c, 272);
        }
        if (((raw >> 22) & 3u) == 3u && (raw & 0x8000u) &&
            ahead.head < ahead.posted && ahead.last_rate != ahead.head) {
            ++c->ahead_rate3;
            ahead.last_rate = ahead.head;
        }
        if (ahead.head >= need && (!drain || !(raw & 0x8000u))) break;
    }
    c->ahead_wait_ticks += v8c_clock() - start;
}

/* Publish only into free pages. The previous occupant's final PI transfer
 * has joined and restored PWD0 before released can advance. */
static void ahead_refill(struct v8_image_c *c)
{
    const unsigned before = ahead.posted;
    const uint32_t start = v8c_clock();
    while (ahead.posted - ahead.released < TB_AHEAD_PAGES && ahead.next_span < ahead.count) {
        const struct tb_sd_span *span = &ahead.spans[ahead.next_span];
        const unsigned remaining = span->bytes / SECTOR_BYTES - ahead.span_scheduled;
        const unsigned sectors = remaining < V8C_MAX ? remaining : V8C_MAX;
        const unsigned lba = disk.base + span->offset / SECTOR_BYTES + ahead.span_scheduled;
        struct sd_ahead_page *page = &ahead.page[ahead.posted % TB_AHEAD_PAGES];
        *page = (struct sd_ahead_page){lba, sectors, 0};
        tb_list_write(c, lba, sectors, ahead_cart(ahead.posted));
        ++ahead.posted;
        ++c->ahead_posts;
        ++c->calls;
        ++c->stages;
        c->sectors += sectors;
        if (sectors > c->largest_card_read)
            c->largest_card_read = sectors;
        ahead.span_scheduled += sectors;
        if (sectors == remaining) {
            ahead.span_scheduled = 0;
            ++ahead.next_span;
        }
    }
    if (ahead.posted != before) {
        v8c_poke(c, TB_LIST_TAIL, list_slot);
        c->ahead_publish_ticks += v8c_clock() - start;
    }
}

static void ahead_read(struct v8_image_c *c, uint32_t lba, uint32_t *count)
{
    if (c->epoch != sc64aux_pi_reset_count()) {
        ahead_note(274, 0, 0, ahead.released + 1);
        v8c_retain(c, 274);
    }
    const struct sd_ahead_page *page = &ahead.page[ahead.released % TB_AHEAD_PAGES];
    if (!c->rsp_only_destination || ahead.released == ahead.posted || lba != page->lba + page->used) {
        ahead_note(273, 0, 0, ahead.released + 1);
        ahead_fault.lba = lba;
        ahead_fault.expected_lba = page->lba + page->used;
        v8c_retain(c, 273);
    }
    if (*count > page->sectors - page->used)
        *count = page->sectors - page->used;
    if (ahead.head <= ahead.released)
        ahead_observe(c, ahead.released + 1, false);
    c->landing_cart = ahead_cart(ahead.released) + page->used * SECTOR_BYTES;
    c->resident = false;
    c->staged = true;
}

static void ahead_join(struct v8_image_c *c, uint32_t sectors)
{
    struct sd_ahead_page *page = &ahead.page[ahead.released % TB_AHEAD_PAGES];
    page->used += sectors;
    if (page->used == page->sectors) {
        ++ahead.released;
        ahead_refill(c);
    }
}
#endif
#endif
#endif

static int read_sectors(uint32_t lba, void *dst, uint32_t sectors);
#ifndef TB_MODEL_CONFIG
static struct tb_disk disk;
#endif
static bool mounted, ready;
static char error[128];

static int fat_error(const char *operation, FRESULT status)
{
    snprintf(error, sizeof(error), "%s failed (FatFs %d)", operation, (int)status);
    return -1;
}

static int message(const char *text)
{
    snprintf(error, sizeof(error), "%s", text);
    return -1;
}

static int map_file(FIL *file, uint32_t size, uint32_t *base)
{
    FATFS *fs = file->obj.fs;
    uint32_t start = file->obj.sclust;
    uint32_t spc = fs->csize;
    if (!spc || start < 2 || start >= fs->n_fatent)
        return message("Invalid model file allocation");

    uint32_t cluster_bytes = spc * SECTOR_BYTES;
    uint32_t clusters = (uint32_t)(((uint64_t)size + cluster_bytes - 1) / cluster_bytes);
    uint32_t sectors = (uint32_t)(((uint64_t)size + SECTOR_BYTES - 1) / SECTOR_BYTES);
    if ((uint64_t)start + clusters > fs->n_fatent)
        return message("Model file extends past the volume");

    uint64_t lba = (uint64_t)fs->database + (uint64_t)(start - 2) * spc;
    if (lba > UINT32_MAX || lba + sectors - 1 > UINT32_MAX)
        return message("Model file outside the cartridge's SD address range");

    /* FatFs NoFatChain explicitly represents a contiguous exFAT allocation.
       Otherwise confirm the whole FAT chain once. At an exact cluster end
       f_lseek leaves clust on the cluster just traversed. */
    if (!(fs->fs_type == FS_EXFAT && (file->obj.stat & 3) == 2)) {
        for (uint32_t i = 0; i < clusters; ++i) {
            FSIZE_t end = (FSIZE_t)(i + 1) * cluster_bytes;
            if (end > size)
                end = size;
            FRESULT result = f_lseek(file, end);
            if (result != FR_OK)
                return fat_error("Checking model allocation", result);
            if (f_tell(file) != end || file->clust != start + i)
                return message("Model file must be contiguous on the SD card");
        }
    }
    *base = (uint32_t)lba;
    return 0;
}

int tb_sd_open(const char *path, uint32_t expected_bytes)
{
    if (!expected_bytes)
        return message("Invalid expected model size");
    if (mounted)
        return message("Model file already opened");

    error[0] = 0;
    if (!debug_init_sdfs("sd:/", -1)) {
        if (cart_type >= 0)
            cart_exit();
        return message("Could not mount the cartridge SD filesystem");
    }
    mounted = true;
    FIL file;
    FRESULT result = f_open(&file, path, FA_READ);
    if (result != FR_OK)
        return fat_error("Opening model", result);

    int rc;
    if (f_size(&file) == expected_bytes) {
        rc = map_file(&file, expected_bytes, &disk.base);
    } else {
        snprintf(error, sizeof(error), "Wrong model size (got %llu, expected %u)",
                 (unsigned long long)f_size(&file), (unsigned)expected_bytes);
        rc = -1;
    }
    result = f_close(&file);
    if (rc != 0)
        return rc;
    if (result != FR_OK)
        return fat_error("Closing model metadata", result);
#ifdef TB_MODEL_KEEP_260
    memset(kept_present, 0, sizeof kept_present);
    kept_mapped = false;
    kept_preloaded = false;
    kept_checked = 0;
#ifdef TB_MODEL_SD_AHEAD_260
    ahead_fault = (struct ahead_fault){0};
#endif
#endif
    disk.read = read_sectors;
    disk.bytes = expected_bytes;
    disk.partial_valid = false;
    ready = true;
#ifdef TB_MODEL_CONFIG
    debugf("TB_SD_MAP,path=%s,lba=%u,sectors=%u,bytes=%u\n", path, (unsigned)disk.base,
           (unsigned)(((uint64_t)expected_bytes + SECTOR_BYTES - 1) / SECTOR_BYTES),
           (unsigned)expected_bytes);
#endif
    return 0;
}

static int read_sectors(uint32_t lba, void *dst, uint32_t sectors)
{
#ifdef TB_MODEL_CONFIG
    struct v8_image_c *controller = phase_io;
    controller->active = true;
    controller->acquired = true;
#ifdef TB_MODEL_SD_LIST
    if (tb_list_active) {
        if (controller->epoch != sc64aux_pi_reset_count())
            v8c_retain(controller, 259);
    } else
#endif
    controller->epoch = sc64aux_pi_reset_count();
    bool pi_irq = v8c_pi_enabled();
    bool cart_irq = (C0_STATUS() & C0_INTERRUPT_CART) != 0;
    set_CART_interrupt(0);
    set_PI_interrupt(0);
    /* FatFs and USB leave the PI under SDK ownership between calls. Drain
       that traffic before clearing a sticky status at the handoff. The
       shared reader still retains custody for errors during its own work. */
    uint32_t start = v8c_clock();
    uint32_t status;
    while ((status = *PI_STATUS) & 3u) {
        if (v8c_clock() - start >= TICKS_FROM_MS(250))
            v8c_retain(controller, 101);
    }
    if (status & 4u) {
#ifdef TB_MODEL_SD_LIST
        if (tb_list_active)
            v8c_retain(controller, 100);
#endif
        if (handoff_resets)
            v8c_retain(controller, 114);
        ++handoff_resets;
        *PI_STATUS = 3;
        MEMORY_BARRIER();
        v8c_idle(controller);
    }
#ifdef TB_MODEL_SD_LIST
    if (decode_active && !tb_list_active) {
        list_pi_irq = pi_irq;
        list_cart_irq = cart_irq;
        tb_list_begin(controller);
    }
#endif
    int rc = 0;
    while (sectors) {
        uint32_t count = sectors > V8C_MAX ? V8C_MAX : sectors;
#ifdef TB_MODEL_SD_AHEAD_260
        controller->staged = false;
        if (ahead.spans)
            ahead_read(controller, lba, &count);
        else
#endif
#ifdef TB_MODEL_KEEP_260
            kept_land(controller, lba - disk.base, &count);
#endif
        rc = tb_sc64_pwd0_read_sectors(controller, lba, count, dst);
        if (rc)
            break;
#ifdef TB_MODEL_SD_AHEAD_260
        if (controller->staged)
            ahead_join(controller, count);
        else
#endif
#ifdef TB_MODEL_KEEP_260
        if (controller->landing_cart != V8C_CART && !controller->resident)
            kept_publish(controller->landing_cart, count);
#endif
        dst = (uint8_t *)dst + count * SECTOR_BYTES;
        lba += count;
        sectors -= count;
    }
#ifdef TB_MODEL_SD_LIST
    if (!tb_list_active) {
#endif
    set_PI_interrupt(pi_irq);
    set_CART_interrupt(cart_irq);
#ifdef TB_MODEL_SD_LIST
    }
#endif
    if (controller->failure == 8 &&
        (controller->armed != controller->restored || (controller->last_mode >> 16) != 0x5b06))
        return message("PWD0_FAST_MODE: expected SC64 mode 0x5b06");
#else
    int rc = cart_card_rd_dram(dst, lba, sectors);
#endif
    if (rc == 0)
        return 0;
    snprintf(error, sizeof(error), "SD read failed at LBA %u (%u sectors, rc %d)",
             (unsigned)lba, (unsigned)sectors, rc);
    return -1;
}

#ifdef TB_MODEL_RSP_Q8_PIECES
int tb_sd_read_rsp_at(uint32_t offset, void *dst, size_t size)
{
    error[0] = 0;
    if (!ready || !dst || ((offset | size) % SECTOR_BYTES) || (uintptr_t)dst % CACHE_LINE ||
        offset > disk.bytes || size > disk.bytes - offset)
        return message("Invalid RSP-only model read");
    phase_io->rsp_only_destination = true;
    int rc = read_sectors(disk.base + offset / SECTOR_BYTES, dst, size / SECTOR_BYTES);
    phase_io->rsp_only_destination = false;
    return rc;
}
#endif

int tb_sd_read_at(uint32_t offset, void *dst, size_t size)
{
    error[0] = 0;
    if (!ready)
        return message("Model file not open");
    if (tb_disk_read(&disk, offset, dst, size) != 0)
        return error[0] ? -1 : message("Model read outside the file");
    return 0;
}

const char *tb_sd_error(void)
{
    return error[0] ? error : NULL;
}

void tb_sd_close(void)
{
    ready = false;
    disk.partial_valid = false;
    if (mounted) {
        debug_close_sdfs();
        cart_exit();
        mounted = false;
    }
}

#ifdef TB_MODEL_CONFIG
unsigned tb_sd_pi_handoff_resets(void)
{
    return handoff_resets;
}
#endif

#ifdef TB_MODEL_CONFIG
void tb_sd_begin_token(unsigned index)
{
    phase_io = index ? &later_io : &first_io;
#ifdef TB_MODEL_SD_LIST
    decode_active = true;
#endif
}

#ifdef TB_MODEL_SD_AHEAD_260
#ifdef TB_GATE_UP_PREFETCH
int tb_sd_ahead_try_read_rsp(uint32_t offset, void *dst, size_t size)
{
    if (!ahead.spans || ahead.released == ahead.posted)
        return 0;
    const struct sd_ahead_page *page = &ahead.page[ahead.released % TB_AHEAD_PAGES];
    const uint32_t lba = disk.base + offset / SECTOR_BYTES;
    if (lba != page->lba + page->used || size > (page->sectors - page->used) * SECTOR_BYTES)
        return 0;
    const uint32_t raw = v8c_peek(phase_io, V8C_LIST);
    const unsigned slot = (raw >> 16) & TB_LIST_SLOT_MASK;
    const unsigned head = ahead.head + ((slot - ahead.start_slot - ahead.head) & TB_LIST_SLOT_MASK);
    if (head <= ahead.released)
        return 0;
    return tb_sd_read_rsp_at(offset, dst, size) ? -1 : 1;
}
#endif

void tb_sd_ahead_begin(const struct tb_sd_span *spans, unsigned count)
{
    if (ahead.spans || !tb_list_active || !spans || !count) v8c_retain(phase_io, 268);
#ifdef TB_MODEL_SD_LEAN_260
    tb_list_check_mode(phase_io, 259);
#endif
    for (unsigned i = 0; i < count; ++i) {
        const struct tb_sd_span *span = &spans[i];
        if (!span->bytes || (span->offset | span->bytes) % SECTOR_BYTES ||
            span->offset > disk.bytes || span->bytes > disk.bytes - span->offset)
            v8c_retain(phase_io, 268);
    }
    ahead = (struct sd_ahead){.spans=spans, .count=count, .start_slot=list_slot, .last_rate=UINT32_MAX};
    ahead.guards[0] = v8c_peek(phase_io, TB_AHEAD_B - 4);
    ahead.guards[1] = v8c_peek(phase_io, TB_AHEAD_B + V8C_MAX * SECTOR_BYTES);
    ahead_refill(phase_io);
}

void tb_sd_ahead_end(bool complete)
{
    if (!ahead.spans || (complete && (ahead.released != ahead.posted || ahead.next_span != ahead.count)))
        v8c_retain(phase_io, 268);
    ahead_observe(phase_io, ahead.posted, true);
    if (ahead.guards[0] != v8c_peek(phase_io, TB_AHEAD_B - 4) ||
        ahead.guards[1] != v8c_peek(phase_io, TB_AHEAD_B + V8C_MAX * SECTOR_BYTES)
#ifdef TB_MODEL_SD_LEAN_260
        || scratch_guards[0] != v8c_peek(phase_io, V8C_CART - 4)
        || scratch_guards[1] != v8c_peek(phase_io, V8C_CART + V8C_MAX * SECTOR_BYTES)
#endif
        )
        v8c_retain(phase_io, 268);
    phase_io->staged = false;
    ahead.spans = NULL;
}
#endif

#ifdef TB_MODEL_SD_LIST
void tb_sd_end_token(void)
{
    decode_active = false;
    if (!tb_list_active)
        return;
    struct v8_image_c *c = phase_io;
    uint32_t start = v8c_clock();
    tb_list_wait(c);
#ifdef TB_MODEL_SD_LEAN_260
    tb_list_check_mode(c, 257);
#endif
    v8c_poke(c, V8C_LIST, 0);
    tb_list_settle(c);
    v8c_poke(c, V8C_MODE, 0x53430000u);
    if (v8c_peek(c, V8C_MODE) >> 16 != 0x5b00 ||
        sc64aux_pi_reset_count() != c->epoch ||
        v8c_peek(c, V8C_CART - 4) != scratch_guards[0] ||
        v8c_peek(c, V8C_CART + V8C_MAX * 512u) != scratch_guards[1])
        v8c_retain(c, 257);
#ifdef TB_MODEL_KEEP_260
    if (v8c_peek(c, TB_KEEP_BEGIN - 4) != kept_guards[0] ||
        v8c_peek(c, TB_KEEP_GUARD) != kept_guards[1])
        v8c_retain(c, 257);
    kept_checked = kept_check(c);
#endif
    tb_list_active = false;
    c->select_ticks += v8c_clock() - start;
    set_PI_interrupt(list_pi_irq);
    set_CART_interrupt(list_cart_irq);
#ifdef TB_MODEL_RSP_Q8_PIECES
    if (!refresh_gap_logged) {
#ifdef TB_MODEL_KEEP_260
        debugf("TB_REFRESH_GAP,requested=5c01\n");
#else
        debugf("TB_REFRESH_GAP,requested=5c01,readback=%08" PRIx32 "\n", refresh_gap_readback);
#endif
        refresh_gap_logged = true;
    }
#endif
}
#endif

static void log_io(const char *phase, const struct v8_image_c *io)
{
    debugf("TB_SD_IO,phase=%s,reads=%" PRIu32 ",sectors=%" PRIu32
           ",select=%" PRIu64 ",sd=%" PRIu64 ",pi=%" PRIu64
           ",arm=%" PRIu64 ",cache=%" PRIu64 ",join=%" PRIu64
           ",restore=%" PRIu64 "\n", phase, io->calls, io->sectors,
           io->select_ticks, io->sd_ticks, io->pi_ticks, io->arm_ticks,
           io->cache_ticks, io->join_ticks, io->restore_ticks);
}

void tb_sd_log_io(void)
{
#ifdef TB_MODEL_SD_LIST
    debugf("TB_SD_CLOCK,list_rate=%" PRIu32 ",list_status=%08" PRIx32
           ",rate3_reads=%" PRIu32 "\n", (active_status >> 22) & 3u,
           active_status, list_rate3);
#endif
#ifdef TB_MODEL_KEEP_260
    debugf("TB_KEPT,preloaded=%u,first=%" PRIu32 ",later=%" PRIu32
           ",samples=%u,first_max=%" PRIu32 ",later_max=%" PRIu32 "\n",
           kept_preloaded, first_io.resident_sectors, later_io.resident_sectors, kept_checked,
           first_io.largest_card_read, later_io.largest_card_read);
#endif
#ifdef TB_MODEL_SD_AHEAD_260
    if (ahead_fault.reason)
        debugf("TB_AHEAD_FAULT,reason=%" PRIu32 ",raw=%08" PRIx32 ",wait=%" PRIu32
               ",head=%" PRIu32 ",posted=%" PRIu32 ",released=%" PRIu32 ",need=%" PRIu32
               ",span=%" PRIu32 ",count=%" PRIu32 ",lba=%" PRIu32 ",expected=%" PRIu32 "\n",
               ahead_fault.reason, ahead_fault.raw, ahead_fault.elapsed, ahead_fault.head,
               ahead_fault.posted, ahead_fault.released, ahead_fault.need, ahead_fault.next_span,
               ahead_fault.count, ahead_fault.lba, ahead_fault.expected_lba);
    const struct v8_image_c *phases[] = {&first_io, &later_io};
    for (unsigned i = 0; i < sizeof phases / sizeof phases[0]; ++i) {
        const struct v8_image_c *c = phases[i];
        debugf("TB_AHEAD,phase=%s,posts=%" PRIu32 ",fragments=%" PRIu32
               ",observed_rate3=%" PRIu32 ",first_idle=%" PRIu32
               ",wait=%" PRIu64 ",publish=%" PRIu64 "\n",
               i ? "later" : "first", c->ahead_posts, c->ahead_fragments,
               c->ahead_rate3, c->ahead_first_idle, c->ahead_wait_ticks, c->ahead_publish_ticks);
        if (c->failure)
            debugf("TB_AHEAD_ERROR,code=%" PRIu32 ",cart=%08" PRIx32 ",sectors=%" PRIu32
                   ",pi_start=%08" PRIx32 ",pi_done=%08" PRIx32 ",pwd0=%08" PRIx32
                   ",mode=%08" PRIx32 ",armed=%" PRIu32 ",restored=%" PRIu32
                   ",resets=%" PRIu32 "\n",
                   c->failure, c->fail_cart, c->fail_sectors, c->first_pi, c->fail_pi_done,
                   c->fail_pwd0, c->last_mode, c->armed, c->restored,
                   sc64aux_pi_reset_count() - c->epoch);
    }
#endif
    log_io("metadata", &metadata_io);
    log_io("first", &first_io);
    log_io("later", &later_io);
}
#endif
